"""Finite elements on voxels: checked against what a bar and a beam are known to do."""

from __future__ import annotations

import numpy as np
import pytest

from mandiplan.geometry import voxel_fea as vf


def _box(size, step):
    half = 0.5 * np.asarray(size, dtype=float)
    centre = half * np.array([1.0, 0.0, 0.0])  # from x = 0, about y = z = 0

    def field(points):
        return np.max(np.abs(points - centre) - half, axis=1)

    return vf.voxelize(field, centre - half - step, centre + half + step, step)


def _end(faces, axis_sign, x_value, step):
    centres, normals, _ = faces
    return (normals[:, 0] == axis_sign) & (np.abs(centres[:, 0] - x_value) < 0.5 * step)


def _mean_at(result, x, z=None, component=0):
    """The mean of one stress component over the voxels at ``x`` (and ``z``)."""
    c = result.centres
    step = result.solid.step
    near = np.abs(c[:, 0] - x) < 0.5 * step
    if z is not None:
        near &= np.abs(c[:, 2] - z) < 0.5 * step
    return float(result.stress[near, component].mean())


def test_a_bar_pulled_at_its_end_carries_force_over_area():
    step, length, side, force = 0.5, 12.0, 4.0, 400.0
    solid = _box((length, side, side), step)
    faces = vf.exposed_faces(solid)
    fixed = np.zeros(((solid.shape[0] + 1) * (solid.shape[1] + 1) * (solid.shape[2] + 1), 3), dtype=bool)
    fixed[vf.surface_nodes(solid, faces, _end(faces, -1.0, 0.0, step)), 0] = True
    # One node held in y and z as well, so that the bar cannot drift.
    corner = np.flatnonzero(vf.surface_nodes(solid, faces, _end(faces, -1.0, 0.0, step)))
    fixed[corner[len(corner) // 2]] = True
    loads = vf.surface_load(solid, faces, _end(faces, 1.0, length, step), [force, 0.0, 0.0])
    result = vf.solve(solid, 2000.0, 0.35, fixed, loads)
    assert result.converged
    assert _mean_at(result, 0.5 * length + 0.25) == pytest.approx(force / side**2, rel=0.02)
    # Its stretch is F L / (E A).
    tip = result.used_points[:, 0] > length - 1e-6
    assert float(result.displacement[tip, 0].mean()) == pytest.approx(force * length / (2000.0 * side**2), rel=0.05)


def test_a_cantilever_bends_as_beam_theory_says():
    step, length, side, force = 0.5, 24.0, 4.0, 20.0
    solid = _box((length, side, side), step)
    faces = vf.exposed_faces(solid)
    fixed = vf.surface_nodes(solid, faces, _end(faces, -1.0, 0.0, step))
    loads = vf.surface_load(solid, faces, _end(faces, 1.0, length, step), [0.0, 0.0, -force])
    result = vf.solve(solid, 2000.0, 0.3, fixed, loads)
    assert result.converged
    inertia = side**4 / 12.0
    for x in (8.25, 12.25, 16.25):
        z = 0.5 * side - 0.5 * step  # the outermost voxels' centres
        expected = force * (length - x) * z / inertia  # tension on top under a downward tip load
        assert _mean_at(result, x, z) == pytest.approx(expected, rel=0.06)
        assert _mean_at(result, x, -z) == pytest.approx(-expected, rel=0.06)
    # Read at the surface, the stress is the beam's own there; the neighbourhood mean reads
    # it a voxel deep.
    points, principal = result.surface_principal()
    for x in (8.25, 12.25, 16.25):
        top = (np.abs(points[:, 0] - x) < 0.5 * step) & (points[:, 2] > 0.5 * side - 0.01)
        surface = force * (length - x) * (0.5 * side) / inertia
        assert float(principal[top, 2].mean()) == pytest.approx(surface, rel=0.04)
    middle = np.abs(result.centres[:, 0] - 12.25) < 0.5 * step
    deep = force * (length - 12.25) * (0.5 * side - step) / inertia
    assert float(result.smoothed(result.principal[:, 2])[middle].max()) == pytest.approx(deep, rel=0.06)


def test_the_stress_at_a_hole_in_a_pulled_plate_is_heywoods():
    """A round hole in a strip under tension: the peak at its edge is Kt times the stress
    on the net section, Kt = 2 + (1 - d/W)^3 (Heywood; Peterson's Stress Concentration
    Factors, chart 4.1)."""
    step, length, width, thick, diameter, force = 0.33, 40.0, 20.0, 2.0, 6.0, 280.0
    centre = np.array([0.5 * length, 0.0, 0.0])

    def field(points):
        box = np.max(np.abs(points - centre) - np.array([0.5 * length, 0.5 * width, 0.5 * thick]), axis=1)
        return np.maximum(box, 0.5 * diameter - np.hypot(points[:, 0] - centre[0], points[:, 1]))

    lo, hi = centre - [0.5 * length + step, 0.5 * width + step, 0.5 * thick + step], centre + [
        0.5 * length + step, 0.5 * width + step, 0.5 * thick + step]
    solid = vf.voxelize(field, lo, hi, step)
    faces = vf.exposed_faces(solid)
    held = vf.surface_nodes(solid, faces, _end(faces, -1.0, 0.0, step))
    fixed = np.zeros((len(held), 3), dtype=bool)
    fixed[held, 0] = True
    fixed[np.flatnonzero(held)[len(np.flatnonzero(held)) // 2]] = True
    loads = vf.surface_load(solid, faces, _end(faces, 1.0, length, step), [force, 0.0, 0.0])
    result = vf.solve(solid, 2000.0, 0.3, fixed, loads)
    net = force / ((width - diameter) * thick)
    kt = 2.0 + (1.0 - diameter / width) ** 3
    points, principal = result.surface_principal()
    rim = np.hypot(points[:, 0] - centre[0], points[:, 1]) < 0.5 * diameter + step
    assert float(principal[rim, 2].max()) == pytest.approx(kt * net, rel=0.12)


def test_a_part_held_nowhere_is_refused():
    solid = _box((4.0, 2.0, 2.0), 0.5)
    lattice = (solid.shape[0] + 1) * (solid.shape[1] + 1) * (solid.shape[2] + 1)
    with pytest.raises(ValueError, match="not held"):
        vf.solve(solid, 2000.0, 0.3, np.zeros(lattice, dtype=bool), np.zeros((lattice, 3)))
