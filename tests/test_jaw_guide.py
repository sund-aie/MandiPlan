"""The guide for the jaw's own cuts, followed through its use on a phantom jaw.

The phantom is an elliptical bar bent round an arc, a lower jaw's size: 26 mm
high, 11 mm thick, 40 mm arch radius. The plate's holes run along its outer
face 7 mm over the lower border, every 7 mm, as a bent plate's would.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from make_phantom import PhantomSpec, make_phantom

from mandiplan.geometry import cpr
from mandiplan.geometry.fibula_guide import (
    BASE_MM,
    DRILL_BONE_MM,
    GAP_MM,
    PREVIEW_GRID_MM,
    SCREW_HOLE_MM,
    distance_to_bone,
    guide_field_on,
)
from mandiplan.geometry.jaw_guide import (
    PLATE_CLEAR_MM,
    SCREW_BONE_MM,
    PlateHoles,
    _plate_distance,
    check_jaw_guide,
    defect_fit,
    plan_jaw_guide,
    planning_box,
)
from mandiplan.geometry.reconstruction import RigidTransform
from mandiplan.geometry.resection import CutPlane, bound_resection
from mandiplan.geometry.spline import ArchCurve

BLADE_CUT, BLADE_BODY, SLOT = 0.6, 0.4, 1.0
PLATE_WIDTH = 6.0


@pytest.fixture(scope="module")
def jaw():
    spec = PhantomSpec(radius_mm=40.0, half_span_deg=80.0, semi_axis_bl_mm=5.5, semi_axis_si_mm=13.0,
                       spacing=(0.4, 0.4, 0.4), noise_sigma=0.0)
    volume = make_phantom(spec)
    frames = cpr.build_frames(ArchCurve(spec.centre_line(15, extend_deg=12.0)), 0.5)
    s0 = spec.radius_mm * np.radians(12.0)  # where the bone starts on the arch curve

    def planes_at(*cuts):
        planes = []
        for s, sign in cuts:
            i = frames.index_of(s0 + s)
            planes.append(CutPlane(frames.points[i], sign * frames.tangents[i]))
        bound_resection(frames, planes)
        return planes

    a, b = spec.semi_axis_bl_mm, spec.semi_axis_si_mm
    z = -b + 7.0
    x = a * np.sqrt(1.0 - (z / b) ** 2)
    centres, axes = [], []
    for s in np.arange(5.0, spec.arc_length_mm - 5.0, 7.0):
        theta = np.radians(spec.theta_start_deg) + s / spec.radius_mm
        radial = np.array([np.cos(theta), np.sin(theta), 0.0])
        normal = np.array([x / a**2, z / b**2])
        normal /= np.linalg.norm(normal)
        out = normal[0] * radial + np.array([0.0, 0.0, normal[1]])
        centres.append((spec.radius_mm + x) * radial + np.array([0.0, 0.0, z]) + 1.25 * out)
        axes.append(out)
    holes = PlateHoles(np.array(centres), np.array(axes), 1.5, None, width_mm=PLATE_WIDTH)
    two = planes_at((40.0, 1.0), (70.0, -1.0))
    lo, hi = planning_box(two, frames)
    bone = distance_to_bone(volume, spec.half_max_value, lo, hi, PREVIEW_GRID_MM)
    return SimpleNamespace(spec=spec, volume=volume, frames=frames, planes_at=planes_at, holes=holes,
                           two=two, bone=bone)


def _made(jaw, planes, join="bar", holes="plate", screws=2):
    plan = plan_jaw_guide(planes, jaw.frames, jaw.bone, BLADE_CUT, BLADE_BODY, SLOT,
                          jaw.holes if holes == "plate" else holes, join=join, screws_per_end=screws)
    checked = []
    for part in plan.parts:
        lo, hi = part.bounds()
        grid = distance_to_bone(jaw.volume, jaw.spec.half_max_value, lo - 2.0, hi + 2.0, PREVIEW_GRID_MM)
        part.see(grid)
        solid = guide_field_on(part, grid)
        checked.append((part, grid, solid, check_jaw_guide(part, grid, solid)))
    return plan, checked


@pytest.fixture(scope="module")
def bar(jaw):
    return _made(jaw, jaw.two, "bar")


def test_the_joined_guide_seats_lifts_off_and_guides_both_cuts(bar):
    plan, checked = bar
    assert len(plan.parts) == 1
    part, _, _, check = checked[0]
    assert check.ok, check.lines()
    assert check.bone_clear_mm >= GAP_MM - 0.05
    assert check.lift_off_mm <= 0.05
    assert check.blade_clear_mm > 0.0
    assert check.uncut_share == 0.0
    assert check.kerf_into_kept_mm <= 0.0
    assert check.seat_area_mm2 > 500.0
    assert [lean.number for lean in check.leans] == [1, 2]
    for lean in check.leans:
        assert lean.lean_deg < 2.0
        assert lean.into_kept_mm == pytest.approx(0.5 * (BLADE_CUT - BLADE_BODY), abs=0.02)
    assert len(part.labels) == 2


def _local(cut, n, y, t):
    return (cut.point + np.outer(np.atleast_1d(n), cut.normal) + np.outer(np.atleast_1d(y), cut.up)
            + np.outer(np.atleast_1d(t), cut.out))


def test_each_slot_has_its_kept_wall_on_the_cut(bar, jaw):
    plan, checked = bar
    part = checked[0][0]
    for cut in part.cuts:
        t = cut.outer + GAP_MM + BASE_MM + 4.0  # in the tower, clear of the bone
        across = np.array([-0.3, 0.05, 0.5 * SLOT, SLOT - 0.05, SLOT + 0.3])
        points = _local(cut, across, np.zeros_like(across), np.full_like(across, t))
        field = part.field(points, jaw.bone.sample(points))
        assert field[0] < 0.0 and field[-1] < 0.0, "a wall each side"
        assert np.all(field[1:4] > 0.0), "the slot open between them"


def test_each_slot_runs_the_jaw_height_and_is_open_above(bar, jaw):
    plan, checked = bar
    part = checked[0][0]
    for cut in part.cuts:
        y = np.arange(cut.low + 0.1, cut.high + 8.0, 0.25)
        points = _local(cut, np.full_like(y, 0.5 * SLOT), y, np.full_like(y, cut.outer + 2.0))
        assert np.all(part.field(points, jaw.bone.sample(points)) > 0.0)
        floor = _local(cut, 0.5 * SLOT, cut.low - 1.0, cut.outer + GAP_MM + BASE_MM + 2.0)
        assert part.field(floor, jaw.bone.sample(floor))[0] < 0.0, "closed under the lower border"
        assert cut.low < -jaw.spec.semi_axis_si_mm and cut.high > jaw.spec.semi_axis_si_mm


def test_the_kerf_is_taken_from_the_bone_removed(bar, jaw):
    """Every bit of bone in a slot is on the removed side of both cuts."""
    plan, checked = bar
    part, grid, _, _ = checked[0]
    inside = grid.values.ravel() < 0.0
    from mandiplan.geometry.fibula_guide import _grid_points_where

    bone = _grid_points_where(grid, inside)
    for cut in part.cuts:
        near = np.abs(part.coords.at(bone)[0] - cut.s) < 15.0
        in_slot = bone[near][cut.slot(bone[near]) < 0.0]
        assert len(in_slot) > 100
        assert np.all(cut.kept_depth(in_slot) <= 0.0)


def test_screws_hold_each_kept_end_off_the_plate(bar, jaw):
    plan, checked = bar
    part, _, _, check = checked[0]
    assert sorted(screw.cut for screw in part.screws) == [1, 1, 2, 2]
    keep_off = 0.5 * PLATE_WIDTH + 0.5 * SCREW_HOLE_MM + PLATE_CLEAR_MM
    for screw in part.screws:
        assert _plate_distance(screw.point, jaw.holes.centres)[0] >= keep_off - 1e-6
    assert check.screw_margin_mm >= SCREW_BONE_MM
    for cut in part.cuts:
        mine = [s for s in part.screws if s.cut == cut.number]
        assert np.linalg.norm(mine[0].point - mine[1].point) >= 8.0 - 1e-6


def test_the_plate_holes_in_the_kept_ends_are_drilled_and_the_grafts_left(bar, jaw):
    plan, checked = bar
    part, _, _, check = checked[0]
    assert check.drills == 6 and check.drill_clear_mm > 0.0 and check.sleeve_whole >= 0.9
    assert check.drill_margin_mm >= DRILL_BONE_MM
    lo, hi = sorted(cut.s for cut in plan.cuts)
    along = part.profile.along(np.array([d.point for d in part.drills]))
    assert np.all((along < lo) | (along > hi)), "none over the bone taken out"
    for drill in part.drills:
        cut = next(c for c in plan.cuts if c.number == drill.piece)
        assert cut.side * (part.profile.along(drill.point[None, :])[0] - cut.s) < 0.0, "in its own kept end"
    # Too near cut 1 to drill before the cut; the far ones are drilled through the plate.
    assert [hole for hole, _ in plan.refused_drills] == [6]
    assert plan.later_drills


@pytest.mark.parametrize("join, pieces", [("seated", 1), ("apart", 2)])
def test_the_other_ways_of_holding_the_cuts(jaw, join, pieces):
    plan, checked = _made(jaw, jaw.two, join)
    assert len(plan.parts) == pieces
    for part, _, _, check in checked:
        assert check.ok, (part.name, check.lines())
    if join == "apart":
        assert {part.cuts[0].number for part in plan.parts} == {1, 2}
        assert all("Weijs 2025" in " ".join(check.lines()) for *_, check in checked)


def test_a_single_cut_has_a_guide_of_its_own(jaw):
    plan, checked = _made(jaw, jaw.planes_at((50.0, 1.0)))
    assert len(plan.parts) == 1 and len(plan.cuts) == 1
    part, _, _, check = checked[0]
    assert check.ok, check.lines()
    assert defect_fit(plan.cuts) is None


def test_without_the_plate_it_still_cuts_and_holds(jaw):
    plan, checked = _made(jaw, jaw.two, holes=None)
    part, _, _, check = checked[0]
    assert check.ok and check.drills == 0 and check.screws == 4


def test_the_gap_the_cuts_leave_against_the_fibulas_pieces(bar):
    plan, _ = bar
    one, two = plan.cuts
    fit = defect_fit(plan.cuts)
    assert fit.straight_mm == pytest.approx(np.linalg.norm(two.point - one.point))

    def piece(start, end, shift=0.0, tilt=0.0):
        normal_end = two.normal + tilt * one.up
        return SimpleNamespace(
            length_mm=float(np.linalg.norm(end - start)),
            distal_face=SimpleNamespace(point=start + shift * one.normal, normal=-one.normal),
            proximal_face=SimpleNamespace(point=end, normal=normal_end / np.linalg.norm(normal_end)),
            to_jaw=RigidTransform.identity(),
        )

    middle = 0.5 * (one.point + two.point)
    good = SimpleNamespace(pieces=[piece(one.point, middle), piece(middle, two.point)], joints=[one.point, two.point])
    fit = defect_fit(plan.cuts, good)
    assert fit.fits and max(fit.end_offsets_mm) < 1e-6 and max(fit.end_angles_deg) < 1e-6
    assert "lie end to end from cut to cut" in " ".join(fit.lines())
    off = SimpleNamespace(pieces=[piece(one.point, middle), piece(middle, two.point, tilt=0.1)],
                          joints=[one.point + 2.0 * one.normal, two.point])
    fit = defect_fit(plan.cuts, off)
    assert not fit.fits and fit.end_offsets_mm[0] == pytest.approx(2.0)
    assert fit.end_angles_deg[1] == pytest.approx(np.degrees(np.arctan(0.1)), abs=0.05)
    assert "Plan the graft again" in " ".join(fit.lines())


def test_it_refuses_what_it_cannot_make(jaw):
    with pytest.raises(ValueError):
        plan_jaw_guide(jaw.two, jaw.frames, jaw.bone, 0.6, 0.4, 0.5)  # a slot narrower than the cut
    with pytest.raises(ValueError):
        plan_jaw_guide(jaw.two, jaw.frames, jaw.bone, 0.6, 0.4, 1.0, join="glued")
    with pytest.raises(ValueError):
        plan_jaw_guide(jaw.planes_at((40.0, -1.0), (70.0, 1.0)), jaw.frames, jaw.bone, 0.6, 0.4, 1.0)


def _block(ridge: bool):
    """Bone filling x < 0, with or without a ridge 2 mm high and 2 mm wide running
    up its face; a guide standing 0.3 mm off it, 3 mm thick, 20 mm by 16 mm."""
    from mandiplan.geometry.fibula_guide import Grid

    step = 0.25
    origin = np.array([-6.0, -16.0, -12.0])
    nx, ny, nz = 49, 129, 97
    z, y, x = np.meshgrid(origin[2] + step * np.arange(nz), origin[1] + step * np.arange(ny),
                          origin[0] + step * np.arange(nx), indexing="ij")
    d = x.copy()
    if ridge:
        qx, qy = x - 2.0, np.abs(y) - 1.0
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        d = np.minimum(d, outside + np.minimum(np.maximum(qx, qy), 0.0))
    bone = Grid(origin, step, d.astype(np.float32))
    solid = np.maximum.reduce((GAP_MM - d, d - (GAP_MM + 3.0), np.abs(y) - 10.0, np.abs(z) - 8.0))
    return bone, solid


def _cut(normal):
    return SimpleNamespace(point=np.zeros(3), normal=np.asarray(normal, float), up=np.array([0.0, 0.0, 1.0]),
                           out=np.array([1.0, 0.0, 0.0]), low=-8.0, high=8.0, inner=-5.0, outer=0.0)


def _held(cut_normal):
    return SimpleNamespace(gap_mm=GAP_MM, origin=np.zeros(3), lift=np.array([1.0, 0.0, 0.0]),
                           axis=np.array([0.0, 0.0, 1.0]), across=np.array([0.0, 1.0, 0.0]),
                           cuts=[_cut(cut_normal)])


def test_pressed_on_a_flat_face_a_guide_slides_and_a_ridge_holds_it():
    from mandiplan.geometry.jaw_guide import PLAY_CAP_MM, PLAY_MM, seat_play

    bone, solid = _block(ridge=False)
    flat = seat_play(_held([0.0, 1.0, 0.0]), bone, solid)
    assert flat.mm >= PLAY_CAP_MM - 1e-6 and flat.kind.startswith("sliding")
    bone, solid = _block(ridge=True)
    across = seat_play(_held([0.0, 1.0, 0.0]), bone, solid)
    # Its 0.3 mm gaps either side of the ridge, and the turn they allow carried to
    # the cut face's far corner, 5 mm in the bone.
    assert 0.3 <= across.mm <= 2.0 * PLAY_MM, across
    # A cut whose normal runs along the ridge is carried up it freely.
    along = seat_play(_held([0.0, 0.0, 1.0]), bone, solid)
    assert along.mm >= PLAY_CAP_MM - 1e-6


def test_on_an_even_jaw_the_guide_says_it_cannot_find_its_place(bar):
    """The phantom is the same all along its arch: nothing holds the guide there."""
    from mandiplan.geometry.jaw_guide import PLAY_CAP_MM

    check = bar[1][0][3]
    assert check.play.mm >= PLAY_CAP_MM - 1e-6 and check.play.kind == "sliding along the arch"
    assert any("too even to hold it" in line for line in check.lines())
