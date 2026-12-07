"""The mandible as a set of printable parts, joined by plug and socket, ready to print.

All inputs are patient millimetres. The jaw is split along the arch and not along a
straight axis, so each part is a run of jaw that lies well on a bed. What the
surgeon chooses stays whole in one part, the **main part**, with no cut near it:
what is planned (the resection and the bone either side the plate is fixed to, or
the plate's whole run), the front of the jaw, one side, or nothing in particular.

**Split for the quickest print.** On a resin printer every layer takes about as long,
whatever is in it, so a build takes as long as its tallest part is high. A part as big
as the printer holds often only fits standing up, and prints for hours; cut into a
few more parts, each lies low, and the lot prints in a fraction of the time. So
several heights are tried for the tallest part, the jaw is split for each so that
every part lies that low, the parts are laid out on as few builds as hold them, and
the split that prints soonest is taken, a joint being worth some minutes not to have.
Or, if asked, the fewest parts. No supports are added: the printer's own software
adds them.

A cut is flat and two parts join face to face. One part runs on past its face as a
long plug, the jaw's own section drawn in by a wall of bone; the other has the socket
that plug fills. That is far more bone across the joint than any peg could be, and
pressing on the assembled jaw bends the plug as a whole. It has only the one way in,
and cannot turn. The plug goes on the part further from the main part, so a broken
one costs a small reprint.

An isosurface of real bone is hollow: thin cortex round a darker marrow, so
there is nothing for a plug or a socket to stand in. The parts are therefore built
from the jaw as a solid, filled on a grid and contoured again, and every vertex of
the result is then moved back onto the scan's own surface. The outside of the part
is the scan's surface, to within the grid's facets, and its inside is solid, or, if
asked, a wall round an open lattice or round nothing, with drain holes on the
underside for the resin to run out; the joints stay solid.

Each part is laid as low as it goes. The main part is laid with the outer face at
its middle turned up, so the printer's supports go on its inner face and the face the
plate lies on prints clean. Nothing is written unless the whole kit checks.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .exporting import write_surface_stl
from .render.bending_guide_mesh import thinned

#: Build volumes, mm, as published for each machine. "Custom" is always there
#: too; check your own machine's usable volume.
PRINTERS = {
    "Asiga MAX": (119.0, 67.0, 75.0),
    "Asiga MAX X35": (67.2, 37.8, 75.0),
    "Asiga PRO 4K45": (122.0, 69.0, 200.0),
    "Asiga PRO 4K65": (176.5, 99.0, 200.0),
    "Asiga PRO 4K80": (217.0, 122.0, 200.0),
    "Asiga ULTRA 32": (121.0, 68.0, 145.0),
    "Asiga ULTRA 50": (192.0, 108.0, 145.0),
    "Original Prusa MINI+": (180.0, 180.0, 180.0),
    "Original Prusa MK4S": (250.0, 210.0, 220.0),
    "Bambu Lab A1 mini": (180.0, 180.0, 180.0),
    "Bambu Lab P1S / X1 Carbon": (256.0, 256.0, 256.0),
    "Creality Ender-3 V3": (220.0, 220.0, 250.0),
    "Formlabs Form 3+": (145.0, 145.0, 185.0),
    "Formlabs Form 4": (200.0, 125.0, 210.0),
    "ELEGOO Mars 4 Ultra": (153.36, 77.76, 165.0),
    "ELEGOO Saturn 4 Ultra 12K": (218.88, 122.88, 220.0),
    "ELEGOO Saturn 4 Ultra 16K": (211.68, 118.37, 220.0),
}
#: Kept clear round the bed's edge, mm.
BED_MARGIN = 2.0
#: How far a seam keeps from the protected stretch, along the jaw, mm.
PROTECT_MM = 6.0
#: Grid the solid is built on, mm, and the smoothing of its surface, voxels. The
#: part's outside is then put back on the scan's surface, so this sets the facets.
GRID_MM = 0.3
SMOOTH_VOXELS = 1.1
#: Pores in the cortex up to about twice this are closed to find the ring round
#: the marrow, voxels; and what lies this far below that ring goes solid, mm.
MARROW_PORE_VOXELS = 3
MARROW_DEPTH_MM = 0.6
#: Within this of a cut the flat face decides which part bone goes to, mm; beyond
#: it, on the far side of the arch that the same plane also crosses, only the
#: position along the jaw does.
SEAM_NEAR_MM = 40.0
#: What is kept whole in the main part, as the surgeon may choose it.
KEEP_WHOLE = {
    "auto": "What is planned: the resection and the plate",
    "front": "The front of the jaw",
    "left": "The patient's left side",
    "right": "The patient's right side",
    "none": "Nothing in particular",
}
#: The front of the jaw: this far either way along it from the midline, mm, about
#: canine to canine.
FRONT_HALF_MM = 25.0
#: What a part is filled with.
FILLS = {
    "solid": "Solid",
    "honeycomb": "Honeycomb: an open lattice inside a wall",
    "hollow": "Hollow: a wall alone",
}
#: The wall of a honeycombed or hollow part, mm; the lattice's cell and how much of it
#: is strut (the gyroid above this level); the solid kept past the floor of a socket,
#: and behind the face a plug stands on, for its root; the drain holes, across, mm; and
#: a pocket too small to drain is left solid, mm3.
SHELL_MM = 2.5
LATTICE_PERIOD_MM = 6.0
LATTICE_LEVEL = 0.8
JOINT_SOLID_MM = 3.0
PLUG_ROOT_SOLID_MM = 10.0
DRAIN_HOLE_MM = 3.0
MIN_CAVITY_MM3 = 40.0
#: Splitting for the quickest print. What the printer's software is taken to raise each
#: build by for its supports, mm; minutes per mm of height, roughly (a DLP printer at
#: 50 micron layers; its own software gives the real time); and what a joint is worth
#: not to have, in minutes of printing.
SUPPORT_ALLOWANCE_MM = 5.0
MINUTES_PER_MM = 2.5
JOINT_COST_MIN = 10.0
#: The heights tried for the tallest part, mm, beside the printer's own.
HEIGHT_BUDGETS_MM = (60.0, 50.0, 42.0, 36.0, 30.0, 26.0, 22.0, 18.0, 15.0)
#: A pose up to this much higher than the lowest is taken if it is better laid, mm.
POSE_SLACK_MM = 1.5
#: Planning reads the jaw off a sample of points inside it: the part's surface stands
#: a little proud of them, so the room planned for is this much less each way, mm.
PLAN_MARGIN_MM = 1.0
#: The main part's outer face is turned up at least this much: within 40 degrees.
MAIN_FACE_UP_COS = float(np.cos(np.radians(40.0)))
#: Pieces shorter than this along the jaw are not worth having, mm.
MIN_PIECE_MM = 14.0
MAX_PIECES = 10
#: Loose bits under this are dropped from a piece, mm3.
MIN_FRAGMENT_MM3 = 5.0
#: The joint: the jaw's own section carried on from one part as a long plug, into a
#: socket in the next. How long a plug is tried, longest first, and how much bone is
#: left round the socket, thickest first, mm.
PLUG_LENGTHS_MM = (16.0, 12.0, 9.0)
PLUG_WALLS_MM = (2.0, 1.5)
#: A longer plug is taken if it keeps this share of the strength of the strongest, and
#: a thicker wall if it keeps this share of the strength of a thinner one.
PLUG_STRENGTH_SHARE = 0.85
THICK_WALL_SHARE = 0.85
#: How far a joint's axis may lean from the chord of the jaw, to find the strongest
#: straight run through the bone: the tangents tried, each way.
AXIS_LEAN_TANGENTS = tuple(float(np.tan(np.radians(a))) for a in (0.0, -7.0, 7.0, -14.0, 14.0))
#: How much the plug's sides lean in, mm per mm: enough to find its way in and no more
#: than to stay long and full.
PLUG_TAPER = float(np.tan(np.radians(2.0)))
#: The chamfer round its tip, how much deeper the socket is than the plug is long, the
#: chamfer round the socket's mouth, and the bone left past its floor, mm.
PLUG_TIP_CHAMFER_MM = 0.6
SOCKET_EXTRA_DEPTH_MM = 0.6
SOCKET_MOUTH_CHAMFER_MM = 0.4
SOCKET_FLOOR_MM = 2.0
#: The least a plug may be, at its base, across its narrowest and in area, mm, mm2.
MIN_PLUG_HALF_WIDTH_MM = 1.5
MIN_PLUG_AREA_MM2 = 20.0
#: A place to split is preferred over the first that fits if it is this much stronger.
#: How finely the jaw is searched for one, mm.
PREFER_STRONGER_SHARE = 1.3
STRONGER_SEARCH_STEP_MM = 4.0
#: How far a plug reaches past the end of a part, along the jaw, at most, mm.
JOINT_REACH_MM = max(PLUG_LENGTHS_MM) + 1.0
#: The fit test print: clearances tried, how long its plugs stand, and how thick its
#: bases and the floors of its sockets are, mm.
FIT_TEST_CLEARANCES_MM = (0.1, 0.15, 0.2)
FIT_TEST_PLUG_MM = 6.0
FIT_TEST_BASE_MM = 2.5
FIT_TEST_GRID_MM = 0.15
#: On a printer too small for the whole working side, the resection and this much
#: bone either side of it, along the jaw, stay in one part, mm.
RESECTION_FIXATION_MM = 25.0
#: A vertex this close to the scan's surface is put on it, mm; further off it is
#: where the solid was filled, and stays. And it is left alone this close to a
#: cut, to keep the face flat, mm.
SNAP_REACH_MM = 0.6
SNAP_CUT_CLEAR_MM = 1.0


@dataclass
class _Route:
    """The jaw's run: stations along it, and its arc position at each."""

    points: np.ndarray
    s: np.ndarray

    def along(self, points: np.ndarray) -> np.ndarray:
        out = np.empty(len(points), dtype=np.float32)
        chunk = max(1, 2_000_000 // max(len(self.points), 1))
        for i in range(0, len(points), chunk):
            part = points[i : i + chunk]
            d2 = ((part[:, None, :] - self.points[None, :, :]) ** 2).sum(axis=2)
            out[i : i + chunk] = self.s[np.argmin(d2, axis=1)]
        return out

    def at(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.s, self.points[:, c]) for c in range(3)])

    def tangent(self, s: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(self.s, s), 1, len(self.s) - 2))
        t = self.points[i + 1] - self.points[i - 1]
        return t / np.linalg.norm(t)

    def outward(self, s: float, centre: np.ndarray) -> np.ndarray:
        """Away from the middle of the arch, across the jaw."""
        i = int(np.clip(np.searchsorted(self.s, s), 0, len(self.s) - 1))
        t = self.tangent(s)
        out = self.points[i] - centre
        out = out - (out @ t) * t
        n = np.linalg.norm(out)
        return out / n if n > 1e-6 else np.array([0.0, 0.0, 1.0])


@dataclass
class _Seam:
    """A flat cut across the jaw at arc position ``s``, one part running on as a plug.

    The plug has the jaw's own section at the cut, drawn in by the wall of bone left
    round it, so it is as big as this jaw allows there. The parts meet on the flat
    face, the plug standing in its socket with ``clearance`` all round: the faces take
    what presses them together, the plug what bends the joint, and its shape stops it
    turning or going in any way but one.
    """

    s: float
    centre: np.ndarray
    along: np.ndarray  # along the jaw, towards higher s: square to the face
    height: np.ndarray  # the long way of the jaw's section
    across: np.ndarray  # the short way
    clearance: float
    #: How far inside the socket's mouth, in the plane of the cut, on a raster starting
    #: at ``(v0, w0)`` along ``height`` and ``across``; negative outside it, mm.
    mouth: np.ndarray
    v0: float
    w0: float
    raster: float
    length: float  # how long the plug stands
    wall: float  # the least bone left round the socket
    plug_on_lower: bool = True  # the part at lower s carries the plug
    area_mm2: float = 0.0  # of the plug's section at its base
    #: The joint's strength: of whichever is weaker, plug or wall, for the worse way of
    #: bending it across the jaw.
    section_modulus_mm3: float = 0.0
    whole_section_modulus_mm3: float = 0.0  # of the jaw there, whole, for the same

    def inside_mouth(self, v: np.ndarray, w: np.ndarray) -> np.ndarray:
        """``mouth`` at these places, read between the raster's points."""
        at_v, at_w = (v - self.v0) / self.raster, (w - self.w0) / self.raster
        rows, cols = self.mouth.shape
        i = np.clip(np.floor(at_v).astype(int), 0, rows - 2)
        j = np.clip(np.floor(at_w).astype(int), 0, cols - 2)
        a, b = at_v - i, at_w - j
        out = (
            (1.0 - a) * (1.0 - b) * self.mouth[i, j]
            + a * (1.0 - b) * self.mouth[i + 1, j]
            + (1.0 - a) * b * self.mouth[i, j + 1]
            + a * b * self.mouth[i + 1, j + 1]
        )
        off = (at_v < 0.0) | (at_v > rows - 1) | (at_w < 0.0) | (at_w > cols - 1)
        out[off] = float(self.mouth.min())
        return out

    def _fields(self, points: np.ndarray):
        """``(t, plug, socket)``: distance past the face towards the socket's part,
        and the two solids, each negative inside."""
        rel = points - self.centre
        n = rel @ self.along
        t = n if self.plug_on_lower else -n
        plug = np.full(len(t), np.inf, dtype=float)
        socket = np.full(len(t), np.inf, dtype=float)
        deep = self.length + SOCKET_EXTRA_DEPTH_MM
        near = (t > -1.5) & (t < deep + 1.5)
        if near.any():
            here = t[near]
            room = self.inside_mouth(rel[near] @ self.height, rel[near] @ self.across)
            lean = PLUG_TAPER * np.maximum(here, 0.0)
            tip = np.maximum(here - (self.length - PLUG_TIP_CHAMFER_MM), 0.0)
            plug[near] = np.maximum.reduce((self.clearance + lean + tip - room, here - self.length, -here - 1.0))
            opening = np.maximum(SOCKET_MOUTH_CHAMFER_MM - here, 0.0)
            socket[near] = np.maximum.reduce((lean - opening - room, here - deep, -here - 1.0))
        return t, plug, socket

    def lower_field(self, points: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Negative in the part before the cut."""
        t, plug, socket = self._fields(points)
        field = np.minimum(t, plug) if self.plug_on_lower else np.maximum(-t, -socket)
        far = np.linalg.norm(points - self.centre, axis=1) > SEAM_NEAR_MM
        field[far] = np.where(s[far] < self.s, -6.0, 6.0)
        return field.astype(np.float32)

    def upper_field(self, points: np.ndarray, s: np.ndarray) -> np.ndarray:
        """Negative in the part after the cut."""
        t, plug, socket = self._fields(points)
        field = np.maximum(-t, -socket) if self.plug_on_lower else np.minimum(t, plug)
        far = np.linalg.norm(points - self.centre, axis=1) > SEAM_NEAR_MM
        field[far] = np.where(s[far] > self.s, -6.0, 6.0)
        return field.astype(np.float32)

    def in_joint(self, points: np.ndarray, margin: float) -> np.ndarray:
        """Which points are on the joint's mating surfaces, to within ``margin``."""
        rel = points - self.centre
        n = rel @ self.along
        t = n if self.plug_on_lower else -n
        near = np.linalg.norm(rel, axis=1) < SEAM_NEAR_MM
        face = near & (np.abs(t) < margin)
        through = (t > -margin) & (t < self.length + SOCKET_EXTRA_DEPTH_MM + margin)
        room = self.inside_mouth(rel @ self.height, rel @ self.across)
        return face | (near & through & (room > -min(margin, 0.5 * self.wall)))

    def report(self) -> dict:
        return {
            "arc_position_mm": float(self.s),
            "centre_mm": self.centre.tolist(),
            "cut_normal": self.along.tolist(),
            "plug_length_mm": float(self.length),
            "plug_section_mm2": round(float(self.area_mm2), 1),
            "joint_section_modulus_mm3": round(float(self.section_modulus_mm3), 1),
            "whole_jaw_section_modulus_mm3": round(float(self.whole_section_modulus_mm3), 1),
            "wall_round_socket_mm": float(self.wall),
            "clearance_mm": float(self.clearance),
            "plug_on": "lower-numbered part" if self.plug_on_lower else "higher-numbered part",
        }


def _route_of(frames, mesh_points: np.ndarray) -> _Route:
    if frames is not None:
        stride = max(int(round(1.0 / frames.step_mm)), 1)
        return _Route(np.asarray(frames.points[::stride], dtype=float), np.asarray(frames.s[::stride], dtype=float))
    # No arch curve: the run is the object's long axis.
    centre = mesh_points.mean(axis=0)
    _, _, axes = np.linalg.svd(mesh_points[:: max(len(mesh_points) // 5000, 1)] - centre, full_matrices=False)
    axis = axes[0] * (1.0 if axes[0][np.argmax(np.abs(axes[0]))] > 0 else -1.0)
    reach = (mesh_points - centre) @ axis
    s = np.arange(0.0, float(np.ptp(reach)) + 1.0, 1.0)
    return _Route(centre + (float(reach.min()) + s)[:, None] * axis, s)


def _solid_grid(surface, step: float):
    """The jaw filled solid on a grid: ``(mask, origin)``, mask indexed (z, y, x)."""
    import SimpleITK as sitk

    bounds = np.array(surface.GetBounds()).reshape(3, 2)
    pad = MARROW_PORE_VOXELS + 4
    origin = bounds[:, 0] - pad * step
    size = np.ceil((bounds[:, 1] - bounds[:, 0]) / step).astype(int) + 2 * pad + 1
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(surface)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(step, step, step)
    stencil.SetOutputWholeExtent(0, int(size[0]) - 1, 0, int(size[1]) - 1, 0, int(size[2]) - 1)
    to_image = vtk.vtkImageStencilToImage()
    to_image.SetInputConnection(stencil.GetOutputPort())
    to_image.SetInsideValue(1)
    to_image.SetOutsideValue(0)
    to_image.SetOutputScalarTypeToUnsignedChar()
    to_image.Update()
    mask = vtk_to_numpy(to_image.GetOutput().GetPointData().GetScalars())
    mask = mask.reshape(int(size[2]), int(size[1]), int(size[0])).astype(np.uint8)
    solid = sitk.GetArrayFromImage(sitk.BinaryFillhole(sitk.GetImageFromArray(mask))) > 0

    # Marrow runs the length of the jaw and opens to the outside somewhere, so it
    # is no closed hole in three dimensions. But a section across the jaw is a ring
    # of cortex round it, once the pores in the ring are closed. So each slice is
    # filled, along all three axes: a jaw encloses nothing else in any one slice.
    # Only what lies below the surface goes solid: pores stay on the outside.
    closed = sitk.GetArrayFromImage(
        sitk.BinaryMorphologicalClosing(
            sitk.GetImageFromArray(solid.astype(np.uint8)), [MARROW_PORE_VOXELS] * 3, sitk.sitkBall
        )
    ) > 0
    filled = closed.copy()
    for axis in range(3):
        occupied = np.flatnonzero(closed.any(axis=tuple(a for a in range(3) if a != axis)))
        for index in occupied:
            where = [slice(None)] * 3
            where[axis] = int(index)
            where = tuple(where)
            section = sitk.GetImageFromArray(closed[where].astype(np.uint8))
            filled[where] |= sitk.GetArrayFromImage(sitk.BinaryFillhole(section)) > 0
    image = sitk.GetImageFromArray((~filled).astype(np.uint8))
    image.SetSpacing([step, step, step])
    depth = sitk.GetArrayFromImage(
        sitk.SignedMaurerDistanceMap(image, insideIsPositive=False, squaredDistance=False, useImageSpacing=True)
    )
    solid |= depth >= MARROW_DEPTH_MM
    return sitk.GetArrayFromImage(sitk.BinaryFillhole(sitk.GetImageFromArray(solid.astype(np.uint8)))) > 0, origin


def _coordinates(indices, origin, step) -> np.ndarray:
    return origin + np.column_stack([indices[2], indices[1], indices[0]]) * step


def _section_moduli(vv: np.ndarray, ww: np.ndarray, region: np.ndarray, raster: float) -> np.ndarray:
    """Section moduli of a region of the plane, for bending each way across it, mm3."""
    area = raster * raster
    out = []
    for values in (vv[region], ww[region]):
        off = values - values.mean()
        inertia = float((off * off).sum()) * area
        out.append(inertia / max(float(np.abs(off).max()), 1e-6))
    return np.array(out)


def _bone_right_through(grid, centre, height, across, axis, sign, depth, half, raster, t_step):
    """Where bone runs unbroken from just behind the face to ``depth`` past it:
    ``(vv, ww, mask)`` on a raster of the plane."""
    solid, origin, step = grid
    vs = np.arange(-half, half + raster, raster)
    vv, ww = np.meshgrid(vs, vs, indexing="ij")
    through = np.ones(vv.shape, dtype=bool)
    plane = centre + vv[..., None] * height + ww[..., None] * across
    for t in np.arange(-1.5, depth + 0.1, t_step):
        world = plane + (sign * t) * axis
        index = np.round((world - origin) / step).astype(int)[..., ::-1]
        inside = np.all((index >= 0) & (index < np.array(solid.shape)), axis=-1)
        here = np.zeros(vv.shape, dtype=bool)
        here[inside] = solid[index[inside][:, 0], index[inside][:, 1], index[inside][:, 2]]
        through &= here
        if not through.any():
            break
    return vv, ww, through


def _distance_inside(mask: np.ndarray, raster: float) -> np.ndarray:
    """Signed distance to the edge of ``mask``, positive inside, mm."""
    import SimpleITK as sitk

    return -sitk.GetArrayFromImage(
        sitk.SignedMaurerDistanceMap(
            sitk.GetImageFromArray(mask.astype(np.uint8)), insideIsPositive=False,
            squaredDistance=False, useImageSpacing=False,
        )
    ) * raster


def _largest_piece(mask: np.ndarray) -> np.ndarray:
    import SimpleITK as sitk

    labels = sitk.GetArrayFromImage(
        sitk.RelabelComponent(sitk.ConnectedComponent(sitk.GetImageFromArray(mask.astype(np.uint8))))
    )
    return labels == 1


def _section_axes(section: np.ndarray, axis: np.ndarray):
    """The section's centre and long and short ways, seen along ``axis``."""
    centre = section.mean(axis=0)
    flat = (section - centre) - np.outer((section - centre) @ axis, axis)
    _, _, axes = np.linalg.svd(flat[:: max(len(flat) // 4000, 1)], full_matrices=False)
    height = axes[0] - (axes[0] @ axis) * axis
    height = height / np.linalg.norm(height)
    across = np.cross(axis, height)
    extent = max(float(np.ptp(flat @ height)), float(np.ptp(flat @ across)))
    return centre, height, across, extent


def _make_seam(route, grid, solid_points, solid_s, s0: float, clearance: float, plug_on_lower: bool = True) -> _Seam | None:
    """A cut at ``s0`` with its plug and socket, or None if the bone there cannot take them.

    ``grid`` is ``(solid, origin, step)``. A jaw curves and twists, and a plug is
    straight. So its axis starts along the chord of the jaw through the plug and leans
    from there to wherever the straight run through the bone is strongest. Bone must
    run right through the socket's whole depth, and a wall of it is left round the
    socket. Of the plugs and walls tried, the joint's strength is that of whichever is
    weaker, the plug or the wall round it, for bending each way across the jaw.
    """
    import SimpleITK as sitk

    near = np.abs(solid_s - s0) < 1.5
    if near.sum() < 30:
        return None
    raster = 0.3
    sign = 1.0 if plug_on_lower else -1.0
    found = []
    for length in PLUG_LENGTHS_MM:
        chord = route.at(s0 + sign * length) - route.at(s0)
        if np.linalg.norm(chord) < 0.5 * length:
            start_axis = route.tangent(s0)
        else:
            start_axis = sign * chord / np.linalg.norm(chord)
        section = solid_points[near]
        keep = np.abs((section - section.mean(axis=0)) @ start_axis) < 2.0
        if keep.sum() < 30:
            continue
        section = section[keep]
        centre, height, across, extent = _section_axes(section, start_axis)
        half = 0.5 * extent + 6.0
        depth = length + SOCKET_EXTRA_DEPTH_MM + SOCKET_FLOOR_MM

        # A coarse look at each lean of the axis for the strongest straight run.
        best_axis, best_score = None, 0.0
        for tilt_h in AXIS_LEAN_TANGENTS:
            for tilt_a in AXIS_LEAN_TANGENTS:
                axis = start_axis + tilt_h * height + tilt_a * across
                axis = axis / np.linalg.norm(axis)
                # Square to the leaning axis, or a lean would squash the section.
                up = height - (height @ axis) * axis
                up = up / np.linalg.norm(up)
                vv, ww, through = _bone_right_through(grid, centre, up, np.cross(axis, up), axis, sign, depth, half, 0.6, 2.0)
                if not through.any():
                    continue
                core = _distance_inside(through, 0.6) >= min(PLUG_WALLS_MM)
                if core.sum() < 4:
                    continue
                score = float(_section_moduli(vv, ww, _largest_piece(core), 0.6).min())
                # Other things equal, square to the jaw.
                score /= 1.0 + 0.5 * (tilt_h * tilt_h + tilt_a * tilt_a)
                if score > best_score:
                    best_axis, best_score = axis, score
        if best_axis is None:
            continue
        keep = np.abs((section - section.mean(axis=0)) @ best_axis) < 2.0
        if keep.sum() < 30:
            continue
        centre, height, across, extent = _section_axes(section[keep], best_axis)
        half = 0.5 * extent + 6.0
        vv, ww, through = _bone_right_through(grid, centre, height, across, best_axis, sign, depth, half, raster, 1.0)
        if not through.any():
            continue
        room = _distance_inside(through, raster)
        whole = _section_moduli(vv, ww, _largest_piece(through), raster)
        options = []
        for wall in PLUG_WALLS_MM:
            core = room >= wall
            if not core.any():
                continue
            # The largest piece of it: beside it, the plane may cross another process.
            core = _largest_piece(core)
            # Off the raster's stairs. Both surfaces are levels of this one field, so
            # the gap between them is the clearance.
            mouth = sitk.GetArrayFromImage(
                sitk.SmoothingRecursiveGaussian(
                    sitk.GetImageFromArray(_distance_inside(core, raster).astype(np.float32)), 1.0
                )
            ).astype(np.float32)
            plug = mouth >= clearance
            if not plug.any():
                continue
            area = float(plug.sum()) * raster * raster
            spare = float(mouth.max()) - clearance
            if area < MIN_PLUG_AREA_MM2 or spare < MIN_PLUG_HALF_WIDTH_MM:
                continue
            if spare - PLUG_TAPER * length - PLUG_TIP_CHAMFER_MM < 0.4:
                continue  # it would run out to nothing before its tip
            ring = through & (mouth < 0.0) & (mouth >= -(wall + 1.0))
            moduli = _section_moduli(vv, ww, plug, raster)
            if ring.any():
                moduli = np.minimum(moduli, _section_moduli(vv, ww, ring, raster))
            options.append(
                _Seam(
                    float(s0), centre, best_axis, height, across, float(clearance), mouth,
                    float(vv[0, 0]), float(ww[0, 0]), raster, float(length), float(wall), bool(plug_on_lower),
                    area, float(moduli.min()), float(whole.min()),
                )
            )
        if options:
            # A thicker wall, unless it costs real strength.
            top = max(option.section_modulus_mm3 for option in options)
            found.append(next(o for o in options if o.section_modulus_mm3 >= THICK_WALL_SHARE * top))
    if not found:
        return None
    strongest = max(seam.section_modulus_mm3 for seam in found)
    return next(seam for seam in found if seam.section_modulus_mm3 >= PLUG_STRENGTH_SHARE * strongest)


@dataclass
class _Pose:
    """A way of laying a part on the bed."""

    rotation: np.ndarray  # rows: the print x, y, z axes in patient space
    height: float  # how tall the part stands, mm
    footprint: np.ndarray  # its size on the bed, x and y, mm
    order: int  # its place among the directions tried for its top, best first


def _room(bed) -> np.ndarray:
    """What a bed holds once its margins and the supports' allowance are taken off."""
    bed = np.asarray(bed, dtype=float)
    return bed - np.array([2.0 * BED_MARGIN, 2.0 * BED_MARGIN, SUPPORT_ALLOWANCE_MM])


def _poses(points: np.ndarray, room: np.ndarray, ups) -> list[_Pose]:
    """Every way of laying ``points`` that fits ``room``: a top from ``ups``, then the
    turn about it that takes the least of the bed."""
    out = []
    for order, up in enumerate(ups):
        up = np.asarray(up, dtype=float) / np.linalg.norm(up)
        height = float(np.ptp(points @ up))
        if height > room[2]:
            continue
        helper = np.array([0.0, 0.0, 1.0]) if abs(up[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        u = np.cross(helper, up)
        u = u / np.linalg.norm(u)
        v = np.cross(up, u)
        flat_u, flat_v = points @ u, points @ v
        best = None
        for yaw in np.radians(np.arange(0.0, 180.0, 10.0)):
            c, t = np.cos(yaw), np.sin(yaw)
            size = np.array([np.ptp(c * flat_u + t * flat_v), np.ptp(-t * flat_u + c * flat_v)])
            if size[0] <= room[0] and size[1] <= room[1] and (best is None or size.prod() < best[1].prod()):
                best = (np.array([c * u + t * v, -t * u + c * v, up]), size)
        if best is not None:
            out.append(_Pose(best[0], height, best[1], order))
    return out


def _lowest(poses: list[_Pose]) -> _Pose | None:
    """The lowest pose, or a better-placed one in the list's order not much higher."""
    if not poses:
        return None
    floor = min(pose.height for pose in poses)
    return min((pose for pose in poses if pose.height <= floor + POSE_SLACK_MM), key=lambda pose: pose.order)


def _pose_for(points: np.ndarray, room: np.ndarray, ups):
    """A rotation that fits ``points`` in ``room``, the lowest; None if none does."""
    pose = _lowest(_poses(points, room, ups))
    return None if pose is None else pose.rotation


def _ups(primary: np.ndarray) -> list[np.ndarray]:
    """Directions for a piece's top, best first: tilting from ``primary`` up
    towards the patient's superior, then round the other way."""
    superior = np.array([0.0, 0.0, 1.0])
    out = []
    for angle in (0.0, 20.0, 40.0, 60.0, 90.0, -20.0, -40.0, -60.0, -90.0):
        t = np.radians(angle)
        direction = np.cos(t) * primary + np.sin(t) * superior
        if np.linalg.norm(direction) > 1e-3:
            out.append(direction)
    return out


def _plan_seams(route, sample, sample_s, grid, solid_points, solid_s, room, guard, clearance, centre,
                free=False, made=None, main_at=None, face_up_only=False):
    """Where to split: arc positions, none in ``guard``, so every piece fits ``room``.

    With no ``guard`` the jaw is split anywhere, if ``free``; otherwise that is an error.
    ``made`` keeps the joints already worked out, by place, for the next call. The main
    part, round ``main_at``, has to fit with its outer face up if it can at all, and
    must, if ``face_up_only``.
    """
    lo, hi = float(route.s[0]) - 1.0, float(route.s[-1]) + 1.0
    made = {} if made is None else made

    def fits(a, b, reach=JOINT_REACH_MM, main=False):
        # A part also holds the plug reaching past its end. The main part has
        # sockets, not plugs, and ``reach`` 0.
        chosen = sample[(sample_s >= a - reach) & (sample_s <= b + reach)]
        if not len(chosen):
            return True
        return bool(_poses(chosen, room, _part_ups(route, centre, a, b, main_at if main else None)))

    if fits(lo, hi, 0.0, main=main_at is not None) or (main_at is None and fits(lo, hi, 0.0)):
        return []
    if guard is None and not free:
        raise ValueError(
            "This jaw needs splitting for this printer. Choose what to keep whole in one part: the front, a side, "
            "or nothing in particular."
        )
    face_up = guard is not None and main_at is not None and fits(*guard, reach=0.0, main=True)
    if guard is not None and not face_up and (face_up_only or not fits(*guard, reach=0.0)):
        raise ValueError("The part to keep whole does not fit this printer in one piece. Choose a larger printer.")

    middle = 0.5 * (guard[0] + guard[1]) if guard is not None else 0.5 * (lo + hi)

    def seam_at(s):
        # The plug points towards the main part: a plug breaks more easily than a
        # socket, so it goes on the part that is cheaper to print again.
        at = round(float(s) * 2.0) / 2.0
        key = (at, at < middle)
        if key not in made:
            made[key] = _make_seam(route, grid, solid_points, solid_s, at, clearance, at < middle)
        return made[key]

    def strongest_from(seam, sign, limit, rest_to):
        """The strongest place to split on the way from ``seam`` towards ``limit``,
        as long as what is left beyond it, out to ``rest_to``, still fits in one part.
        A jaw is far stronger in its body than high on its thin ramus."""
        best = seam
        at = seam.s + sign * STRONGER_SEARCH_STEP_MM
        while (limit - at) * sign >= 0.0:
            if fits(min(at, rest_to), max(at, rest_to)):
                other = seam_at(at)
                if other is not None and other.section_modulus_mm3 > PREFER_STRONGER_SHARE * best.section_modulus_mm3:
                    best = other
            at += sign * STRONGER_SEARCH_STEP_MM
        return best

    def out_to(here, end, sign, found):
        """Seams from ``here`` out to the end of the jaw, each piece fitting."""
        while (end - here) * sign > 0:
            if fits(min(here, end), max(here, end)):
                return found
            seam = None
            # The furthest place that still fits and leaves no sliver either side.
            for s in np.arange(end - sign * MIN_PIECE_MM, here + sign * (MIN_PIECE_MM - 1.0), -sign * 2.0):
                if fits(min(here, s), max(here, s)):
                    seam = seam_at(s)
                    if seam is not None:
                        break
            if seam is None:
                raise ValueError(
                    "No place on the jaw can take a joint for a part this printer can hold. "
                    "Choose a larger printer."
                )
            seam = strongest_from(seam, -sign, here + sign * MIN_PIECE_MM, end)
            found.append(seam)
            here = seam.s
            if len(found) >= MAX_PIECES:
                raise ValueError("This printer would need too many pieces. Choose a larger printer.")
        return found

    def first_seam(s, sign, limit, rest_to):
        # From the far edge of the guarded piece, back towards the guard, until
        # the bone can hold a joint.
        while (limit - s) * sign >= 0:
            seam = seam_at(s)
            if seam is not None:
                return strongest_from(seam, sign, limit, rest_to)
            s += sign * 2.0
        raise ValueError("No joint fits between the working section and the rest. Choose a larger printer.")

    if guard is None:
        return sorted(out_to(lo, hi, 1.0, []), key=lambda item: item.s)
    # The guarded part grows as far as it can each way, to leave fewer seams.
    a, b = guard
    while a - 2.0 > lo and fits(a - 2.0, b, reach=0.0, main=face_up):
        a -= 2.0
    while b + 2.0 < hi and fits(a, b + 2.0, reach=0.0, main=face_up):
        b += 2.0
    # What is left at an end too short for a part of its own goes into the main part if
    # that still lies as it should; if not, the main part gives up a part's worth.
    if lo < a < lo + MIN_PIECE_MM:
        if fits(lo, b, reach=0.0, main=face_up) or guard[0] < lo + MIN_PIECE_MM:
            a = lo
        else:
            a = lo + MIN_PIECE_MM
    if hi - MIN_PIECE_MM < b < hi:
        if fits(a, hi, reach=0.0, main=face_up) or guard[1] > hi - MIN_PIECE_MM:
            b = hi
        else:
            b = hi - MIN_PIECE_MM
    plan = []
    if a >= lo + MIN_PIECE_MM:
        seam = first_seam(a, 1.0, guard[0], lo)
        plan = out_to(seam.s, lo, -1.0, plan + [seam])
    if b <= hi - MIN_PIECE_MM:
        seam = first_seam(b, -1.0, guard[1], hi)
        plan = out_to(seam.s, hi, 1.0, plan + [seam])
    return sorted(plan, key=lambda item: item.s)


def _box_points(origin, step, box) -> np.ndarray:
    zz, yy, xx = np.meshgrid(*(np.arange(b.start, b.stop) for b in box), indexing="ij")
    return origin + np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]) * step


def _piece_mesh(smooth, along, origin, step, lower, upper, box, void=None):
    """One piece of the jaw, its surface in patient space, from its fields. ``void``,
    positive where the part is let out inside, is on the box's points."""
    zz, yy, xx = np.meshgrid(*(np.arange(b.start, b.stop) for b in box), indexing="ij")
    points = origin + np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()]) * step
    s = along[box].ravel()
    field = smooth[box].ravel() - 0.5
    if lower is not None:
        field = np.minimum(field, -lower.upper_field(points, s))
    if upper is not None:
        field = np.minimum(field, -upper.lower_field(points, s))
    if void is not None:
        field = np.minimum(field, -np.asarray(void, dtype=float).ravel())
    shape = zz.shape
    # Nothing may run out of the box: a contour there would be open.
    field = field.reshape(shape)
    field[[0, -1], :, :] = -1.0
    field[:, [0, -1], :] = -1.0
    field[:, :, [0, -1]] = -1.0
    field = field.ravel()
    image = vtk.vtkImageData()
    image.SetDimensions(shape[2], shape[1], shape[0])
    image.SetSpacing(step, step, step)
    image.SetOrigin(*(origin + np.array([box[2].start, box[1].start, box[0].start]) * step))
    image.GetPointData().SetScalars(numpy_to_vtk(field.astype(np.float32), deep=True))
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, 0.0)
    contour.ComputeNormalsOff()
    contour.Update()
    return contour.GetOutput()


def _tidy(mesh: vtk.vtkPolyData, name: str) -> vtk.vtkPolyData:
    """Drop specks, orient outward, and refuse anything that is not closed."""
    connectivity = vtk.vtkPolyDataConnectivityFilter()
    connectivity.SetInputData(mesh)
    connectivity.SetExtractionModeToAllRegions()
    connectivity.ColorRegionsOn()
    connectivity.Update()
    labelled = connectivity.GetOutput()
    if not labelled.GetNumberOfPoints():
        raise ValueError(f"{name} came out empty. Check what is kept whole and the printer.")
    regions = vtk_to_numpy(labelled.GetPointData().GetArray("RegionId"))
    points = vtk_to_numpy(labelled.GetPoints().GetData()).astype(float)
    faces = vtk_to_numpy(labelled.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    a, b, c = points[faces[:, 0]], points[faces[:, 1]], points[faces[:, 2]]
    signed = np.einsum("ij,ij->i", a - points.mean(axis=0), np.cross(b - points.mean(axis=0), c - points.mean(axis=0))) / 6.0
    face_region = regions[faces[:, 0]]
    volumes = np.bincount(face_region, weights=signed)
    flip = volumes[int(np.argmax(np.abs(volumes)))] < 0
    faces = faces[(np.abs(volumes) >= MIN_FRAGMENT_MM3)[face_region]]
    if flip:
        faces = faces[:, ::-1]
    used, inverse = np.unique(faces, return_inverse=True)
    out = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points[used], deep=True))
    out.SetPoints(vtk_points)
    connectivity_array = numpy_to_vtk(inverse.reshape(-1).astype(np.int64), deep=True, array_type=vtk.VTK_ID_TYPE)
    offsets = numpy_to_vtk(np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64), deep=True, array_type=vtk.VTK_ID_TYPE)
    cells = vtk.vtkCellArray()
    cells.SetData(offsets, connectivity_array)
    out.SetPolys(cells)
    edges = vtk.vtkFeatureEdges()
    edges.SetInputData(out)
    edges.FeatureEdgesOff()
    edges.ManifoldEdgesOff()
    edges.BoundaryEdgesOn()
    edges.NonManifoldEdgesOn()
    edges.Update()
    if edges.GetOutput().GetNumberOfCells():
        raise ValueError(f"{name} is not a closed solid. Try a different printer size or threshold.")
    return out


def _transform(mesh, rotation, shift):
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = shift
    points = vtk_to_numpy(mesh.GetPoints().GetData()).astype(float)
    moved = vtk.vtkPolyData()
    moved.ShallowCopy(mesh)
    new_points = vtk.vtkPoints()
    new_points.SetData(numpy_to_vtk(points @ rotation.T + shift, deep=True))
    moved.SetPoints(new_points)
    return moved, matrix


def _guard_span(route, keep, cut_arcs, plate_arcs, midline_x):
    """The arc spans to keep whole, the first that fits taken, and what they are."""
    x = route.points[:, 0]
    middle = len(x) // 2
    crossings = np.flatnonzero(np.sign(x[:-1] - midline_x) * np.sign(x[1:] - midline_x) <= 0)
    if len(crossings):
        # Where the run crosses the midline, between its stations, nearest its middle.
        i = int(crossings[np.argmin(np.abs(crossings - middle))])
        dx = float(x[i + 1] - x[i])
        t = 0.5 if abs(dx) < 1e-9 else float(np.clip((midline_x - x[i]) / dx, 0.0, 1.0))
        s_mid = float(route.s[i] + t * (route.s[i + 1] - route.s[i]))
    else:
        s_mid = float(route.s[middle])
    lo_end, hi_end = float(route.s[0]) - 1.0, float(route.s[-1]) + 1.0

    def clipped(a, b):
        return (max(a, lo_end), min(b, hi_end))

    cut = (float(np.min(cut_arcs)), float(np.max(cut_arcs))) if len(cut_arcs) else None
    plate = (float(np.min(plate_arcs)), float(np.max(plate_arcs))) if len(plate_arcs) else None
    if keep == "none":
        return []
    if keep == "front":
        return [clipped(s_mid - FRONT_HALF_MM, s_mid + FRONT_HALF_MM)]
    if keep == "auto":
        spans = [span for span in (cut, plate) if span is not None]
        if not spans:
            return []
        options = []
        if plate is None:
            # No plate placed yet: the bone either side of the resection it will be fixed to.
            options.append(clipped(cut[0] - RESECTION_FIXATION_MM, cut[1] + RESECTION_FIXATION_MM))
        options.append(clipped(min(a for a, _ in spans) - PROTECT_MM, max(b for _, b in spans) + PROTECT_MM))
        return options
    # A side: patient left is +x in LPS. Which end of the run that is, the run says.
    first_is_left = x[0] > x[-1]
    lower_half = (keep == "left") == first_is_left
    spans = [(lo_end, s_mid) if lower_half else (s_mid, hi_end)]
    if cut is not None:
        spans.append(cut)
    options = [clipped(min(a for a, _ in spans) - PROTECT_MM, max(b for _, b in spans) + PROTECT_MM)]
    if cut is not None:
        # All that must stay whole on a small printer: the section and its fixation.
        options.append(clipped(cut[0] - RESECTION_FIXATION_MM, cut[1] + RESECTION_FIXATION_MM))
    return options


def _snapped_to_scan(part: vtk.vtkPolyData, surface: vtk.vtkPolyData, seams, inner=None) -> vtk.vtkPolyData:
    """``part`` with its outside moved onto the scan's own surface.

    The grid rounds the surface off by a fraction of its size. Each vertex near
    the scan's surface goes back onto it along its normal. Cut faces, plugs and
    sockets are built to fit each other, and stay as they are built; so does the
    inside of a honeycombed or hollow part and its drain holes (``inner``, which says
    of points whether they are there).
    """
    for _ in range(2):
        normals = vtk.vtkPolyDataNormals()
        normals.SetInputData(part)
        normals.SplittingOff()
        normals.ConsistencyOff()
        normals.AutoOrientNormalsOff()
        normals.ComputePointNormalsOn()
        normals.ComputeCellNormalsOff()
        normals.Update()
        with_normals = normals.GetOutput()
        distance = vtk.vtkDistancePolyDataFilter()
        distance.SetInputData(0, with_normals)
        distance.SetInputData(1, surface)
        distance.SignedDistanceOn()
        distance.ComputeSecondDistanceOff()
        distance.Update()
        away = vtk_to_numpy(distance.GetOutput().GetPointData().GetArray("Distance")).astype(float)
        points = vtk_to_numpy(with_normals.GetPoints().GetData()).astype(float)
        facing = vtk_to_numpy(with_normals.GetPointData().GetNormals()).astype(float)
        move = np.abs(away) < SNAP_REACH_MM
        for seam in seams:
            move &= ~seam.in_joint(points, SNAP_CUT_CLEAR_MM)
        if inner is not None:
            move &= ~inner(points)
        moved = points.copy()
        moved[move] -= away[move][:, None] * facing[move]
        result = vtk.vtkPolyData()
        result.SetPolys(part.GetPolys())
        new_points = vtk.vtkPoints()
        new_points.SetData(numpy_to_vtk(moved, deep=True))
        result.SetPoints(new_points)
        part = result
    return part


def _contoured(field: np.ndarray, origin, step: float) -> vtk.vtkPolyData:
    """The surface of a solid given by its field on a grid, (z, y, x), negative inside."""
    image = vtk.vtkImageData()
    image.SetDimensions(field.shape[2], field.shape[1], field.shape[0])
    image.SetSpacing(step, step, step)
    image.SetOrigin(*(float(c) for c in origin))
    image.GetPointData().SetScalars(numpy_to_vtk(field.ravel().astype(np.float32), deep=True))
    contour = vtk.vtkFlyingEdges3D()
    contour.SetInputData(image)
    contour.SetValue(0, 0.0)
    contour.ComputeNormalsOff()
    contour.Update()
    piece = vtk.vtkPolyData()
    piece.DeepCopy(contour.GetOutput())
    return piece


def _fit_test(seam: _Seam, bed, clearances=FIT_TEST_CLEARANCES_MM):
    """This kit's real joint, short, at each clearance, standing on the bed: print it first.

    A pair for each clearance: a plug on a base, and a socket in a block, both of the
    jaw's own section at a joint. Holes in a small tag count which is which. Returns
    the mesh and the clearances it has: fewer, down to the middle one alone, if that
    is all the bed holds, and ``(None, ())`` if it cannot hold even one pair.
    """
    step = FIT_TEST_GRID_MM
    wall = seam.wall
    rows, cols = seam.mouth.shape
    vs = seam.v0 + np.arange(rows) * seam.raster
    ws = seam.w0 + np.arange(cols) * seam.raster
    outline = seam.mouth >= -wall
    v_on = vs[outline.any(axis=1)]
    w_on = ws[outline.any(axis=0)]
    v_low, v_high = float(v_on.min()), float(v_on.max())
    # The tag, at the end of the section along v.
    tag_w = float(ws[outline[int(np.flatnonzero(outline.any(axis=1))[-1])].nonzero()[0]].mean())
    w_low, w_high = min(float(w_on.min()), tag_w - 2.5), max(float(w_on.max()), tag_w + 2.5)
    tag_reach = 8.0
    v_top = v_high + tag_reach
    length = FIT_TEST_PLUG_MM
    deep = length + SOCKET_EXTRA_DEPTH_MM

    def grid(height):
        # Off the round numbers: no flat face may fall exactly on a grid plane.
        xs = np.arange(v_low - 1.0, v_top + 1.0, step) + 0.0137
        ys = np.arange(w_low - 1.0, w_high + 1.0, step) + 0.0137
        zs = np.arange(-0.5, height + 0.5, step) + 0.0137
        zz, yy, xx = np.meshgrid(zs, ys, xs, indexing="ij")
        return xx, yy, zz

    def tag(xx, yy, zz, count):
        centre_x = v_high + 0.5 * tag_reach - 0.5
        body = np.maximum.reduce(
            (np.abs(xx - centre_x) - (0.5 * tag_reach + 0.5), np.abs(yy - tag_w) - 2.5, -zz, zz - 1.5)
        )
        for k in range(count):
            hole = np.hypot(xx - (v_high + 1.5 + 2.0 * k), yy - tag_w) - 0.6
            body = np.maximum(body, -hole)
        return body

    def room_at(xx, yy):
        return seam.inside_mouth(xx.ravel(), yy.ravel()).reshape(xx.shape)

    def plug_piece(clearance, index):
        height = FIT_TEST_BASE_MM + length
        xx, yy, zz = grid(height)
        room = room_at(xx, yy)
        t = zz - FIT_TEST_BASE_MM
        base = np.maximum.reduce((-(room + wall), -zz, zz - FIT_TEST_BASE_MM))
        lean = PLUG_TAPER * np.maximum(t, 0.0)
        tip = np.maximum(t - (length - PLUG_TIP_CHAMFER_MM), 0.0)
        plug = np.maximum.reduce((clearance + lean + tip - room, t - length, -t - 1.0))
        return np.minimum.reduce((base, plug, tag(xx, yy, zz, index + 1))), xx, yy, zz

    def socket_piece(clearance, index):
        height = FIT_TEST_BASE_MM + deep
        xx, yy, zz = grid(height)
        room = room_at(xx, yy)
        t = height - zz
        block = np.maximum.reduce((-(room + wall), -zz, zz - height))
        lean = PLUG_TAPER * np.maximum(t, 0.0)
        opening = np.maximum(SOCKET_MOUTH_CHAMFER_MM - t, 0.0)
        socket = np.maximum.reduce((lean - opening - room, t - deep, -t - 1.0))
        solid = np.maximum(block, -socket)
        return np.minimum(solid, tag(xx, yy, zz, index + 1)), xx, yy, zz

    gap = 3.0
    size = np.array([v_top - v_low + gap, w_high - w_low + gap])
    room_xy = np.asarray(bed[:2], dtype=float) - 2.0 * BED_MARGIN + gap
    layouts = []
    for chosen in (tuple(clearances), (clearances[len(clearances) // 2],)):
        pieces = 2 * len(chosen)
        for columns in range(pieces, 0, -1):
            lines = int(np.ceil(pieces / columns))
            for swap in (False, True):
                cell = size[::-1] if swap else size
                if columns * cell[0] <= room_xy[0] and lines * cell[1] <= room_xy[1]:
                    layouts.append((chosen, columns, swap, cell))
        if layouts:
            break
    if not layouts:
        return None, ()
    chosen, columns, swap, cell = min(layouts, key=lambda item: abs(item[3][0] * item[1] - item[3][1] * np.ceil(2 * len(item[0]) / item[1])))
    meshes = vtk.vtkAppendPolyData()
    place = 0
    for clearance in chosen:
        index = list(clearances).index(clearance)
        for maker in (plug_piece, socket_piece):
            field, xx, yy, zz = maker(clearance, index)
            piece = _contoured(field, (xx[0, 0, 0], yy[0, 0, 0], zz[0, 0, 0]), step)
            points = vtk_to_numpy(piece.GetPoints().GetData()).astype(float)
            if swap:
                points = points[:, [1, 0, 2]]
            at = np.array([(place % columns) * cell[0] + BED_MARGIN, (place // columns) * cell[1] + BED_MARGIN, 0.0])
            points = points - points.min(axis=0) + at
            moved = vtk.vtkPoints()
            moved.SetData(numpy_to_vtk(points, deep=True))
            piece.SetPoints(moved)
            if swap:
                # A swap of two axes turns the solid inside out.
                turned = vtk.vtkReverseSense()
                turned.SetInputData(piece)
                turned.ReverseCellsOn()
                turned.ReverseNormalsOff()
                turned.Update()
                piece = vtk.vtkPolyData()
                piece.DeepCopy(turned.GetOutput())
            meshes.AddInputData(piece)
            place += 1
    meshes.Update()
    return thinned(_tidy(meshes.GetOutput(), "The fit test")), chosen


def _surface_change(pieces, surface, seams) -> dict:
    """How far the pieces' surface lies from the jaw's own, mm, away from the joints."""
    distance = vtk.vtkImplicitPolyDataDistance()
    distance.SetInput(surface)
    found = []
    for part, inner in pieces:
        points = vtk_to_numpy(part.GetPoints().GetData()).astype(float)
        sample = points[:: max(len(points) // 3000, 1)]
        for seam in seams:
            sample = sample[~seam.in_joint(sample, SNAP_CUT_CLEAR_MM)]
        if inner is not None:
            sample = sample[~inner(sample)]
        found.extend(abs(distance.EvaluateFunction(tuple(p))) for p in sample)
    if not found:
        return {}
    values = np.array(found)
    return {
        "median_mm": round(float(np.median(values)), 3),
        "p95_mm": round(float(np.percentile(values, 95.0)), 3),
        "max_mm": round(float(values.max()), 3),
    }


def _sampled(values: np.ndarray, origin, step: float, points: np.ndarray) -> np.ndarray:
    """``values`` on a grid (z, y, x) whose first node is at ``origin``, read at
    ``points`` between its nodes."""
    at = (np.asarray(points, dtype=float) - np.asarray(origin, dtype=float)) / step
    nz, ny, nx = values.shape
    i = np.clip(np.floor(at).astype(int), 0, np.array([nx - 2, ny - 2, nz - 2]))
    f = np.clip(at - i, 0.0, 1.0)
    out = np.zeros(len(at))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                weight = (
                    (f[:, 0] if dx else 1.0 - f[:, 0])
                    * (f[:, 1] if dy else 1.0 - f[:, 1])
                    * (f[:, 2] if dz else 1.0 - f[:, 2])
                )
                out += weight * values[i[:, 2] + dz, i[:, 1] + dy, i[:, 0] + dx]
    return out


def _cavity(points: np.ndarray, depth: np.ndarray, seams, fill: str) -> np.ndarray:
    """Where a part is let out inside: positive there, about the distance to its
    surface, mm. ``depth`` is how deep in the jaw each point is."""
    void = np.asarray(depth, dtype=float) - SHELL_MM
    if fill == "honeycomb":
        k = 2.0 * np.pi / LATTICE_PERIOD_MM
        x, y, z = (k * points[:, i] for i in range(3))
        gyroid = np.sin(x) * np.cos(y) + np.sin(y) * np.cos(z) + np.sin(z) * np.cos(x)
        void = np.minimum(void, (LATTICE_LEVEL - gyroid) / k)
    for seam in seams:
        rel = points - seam.centre
        # Solid from behind the plug's root to past the socket's floor.
        into_socket = (rel @ seam.along) * (1.0 if seam.plug_on_lower else -1.0)
        reach = seam.length + SOCKET_EXTRA_DEPTH_MM + JOINT_SOLID_MM
        outside = np.maximum(into_socket - reach, -PLUG_ROOT_SOLID_MM - into_socket)
        near = np.linalg.norm(rel, axis=1) < SEAM_NEAR_MM
        void = np.where(near, np.minimum(void, outside), void)
    return void


def _drained(void: np.ndarray, shape, points: np.ndarray, arcs: np.ndarray, up: np.ndarray, grid, step: float):
    """``void`` with each pocket too small to drain left solid, and two drain holes from
    each of the others, straight down through the wall to the bed, from its lowest
    places at either end. Returns the new void and the holes, ``(start, end)``."""
    import SimpleITK as sitk

    solid, origin, grid_step = grid
    open_ = (void > 0.0).reshape(shape)
    labels = sitk.GetArrayFromImage(sitk.ConnectedComponent(sitk.GetImageFromArray(open_.astype(np.uint8)))).ravel()
    counts = np.bincount(labels)
    small = counts * step ** 3 < MIN_CAVITY_MM3
    small[0] = False
    out = np.where(small[labels], np.minimum(void, -0.5), void)
    holes = []
    height = points @ up
    for label in np.flatnonzero(~small)[1:] if len(counts) > 1 else []:
        here = np.flatnonzero(labels == label)
        first = here[int(np.argmin(height[here]))]
        far = here[np.abs(arcs[here] - arcs[first]) > 12.0]
        starts = [first] + ([far[int(np.argmin(height[far]))]] if len(far) else [])
        for index in starts:
            start = points[index] + 0.5 * up
            # Down until out of the bone, and a little past.
            exit_ = 0.0
            for t in np.arange(0.0, 40.0, 0.3):
                at = np.round((points[index] - t * up - origin) / grid_step).astype(int)[::-1]
                if np.any(at < 0) or np.any(at >= np.array(solid.shape)) or not solid[tuple(at)]:
                    exit_ = t
                    break
            end = points[index] - (exit_ + 1.5) * up
            axis = end - start
            length = float(np.linalg.norm(axis))
            axis = axis / length
            rel = points - start
            along = np.clip(rel @ axis, 0.0, length)
            off = np.linalg.norm(rel - along[:, None] * axis, axis=1)
            out = np.maximum(out, 0.5 * DRAIN_HOLE_MM - off)
            holes.append((start, end))
    return out, holes


def _builds(poses, bed) -> list[list[tuple[int, np.ndarray, bool]]]:
    """The parts laid out on as few builds as hold them, the tallest together: for each
    build, ``(part, corner on the bed, turned a quarter)``. Rows of parts, first fit."""
    room = np.asarray(bed[:2], dtype=float) - 2.0 * BED_MARGIN
    gap = 3.0
    builds: list[dict] = []
    for index in sorted(range(len(poses)), key=lambda i: -poses[i].height):
        size = poses[index].footprint
        if np.any(size > room + 1e-6):
            # Into the margins: alone, in the middle of the bed.
            if np.any(size > np.asarray(bed[:2], dtype=float) + 1e-6):
                raise ValueError("A part does not fit this printer's bed. Choose a larger printer.")
            builds.append({"rows": [{"x": np.inf, "y": 0.0, "depth": 0.0}], "parts": [
                (index, 0.5 * (np.asarray(bed[:2], dtype=float) - size) - BED_MARGIN, False)
            ]})
            continue
        placed = False
        for build in builds + [None]:
            if build is None:
                build = {"rows": [], "parts": []}
                builds.append(build)
            for turned in (False, True):
                w, d = (size[::-1] if turned else size)
                # Along an open row (the last one deepens if the bed has room), or a
                # new row above the last.
                for row in build["rows"]:
                    deeper = row is build["rows"][-1] and row["y"] + d <= room[1] + 1e-6
                    if row["x"] + w <= room[0] + 1e-6 and (d <= row["depth"] + 1e-6 or deeper):
                        build["parts"].append((index, np.array([row["x"], row["y"]]), turned))
                        row["x"] += w + gap
                        row["depth"] = max(row["depth"], d)
                        placed = True
                        break
                if placed:
                    break
                y = sum(row["depth"] + gap for row in build["rows"])
                if w <= room[0] + 1e-6 and y + d <= room[1] + 1e-6:
                    build["rows"].append({"x": w + gap, "y": y, "depth": d})
                    build["parts"].append((index, np.array([0.0, y]), turned))
                    placed = True
                    break
            if placed:
                break
            if not build["parts"]:
                builds.remove(build)
                raise ValueError("A part does not fit this printer's bed. Choose a larger printer.")
    return [build["parts"] for build in builds]


def _print_minutes(poses, builds) -> float:
    """About how long the builds take: each as long as its tallest part, and its supports."""
    return sum(
        (max(poses[index].height for index, _, _ in build) + SUPPORT_ALLOWANCE_MM) * MINUTES_PER_MM
        for build in builds
    )


def _part_ups(route, centre, a: float, b: float, main_at=None) -> list[np.ndarray]:
    """Directions for a part's top, best first. The main part's outer face, at
    ``main_at``, stays turned up."""
    if main_at is None:
        return _ups(route.outward(0.5 * (a + b), centre))
    outward = route.outward(main_at, centre)
    return [u for u in _ups(outward) if u @ outward >= MAIN_FACE_UP_COS * np.linalg.norm(u) - 1e-9]


def _spans(route, seams) -> list[tuple[float, float]]:
    ends = [float(route.s[0]) - 1.0, *(seam.s for seam in seams), float(route.s[-1]) + 1.0]
    return list(zip(ends[:-1], ends[1:]))


def _estimate(route, sample, sample_s, seams, main_at, room, centre, bed):
    """How a split would print: ``(minutes, poses, builds)``; None if a part will not lie."""
    poses = []
    limits = [None, *seams, None]
    for i, (a, b) in enumerate(_spans(route, seams)):
        lower, upper = limits[i], limits[i + 1]
        # A part holds the plug it carries, reaching past its end.
        before = JOINT_REACH_MM if lower is not None and not lower.plug_on_lower else 0.0
        after = JOINT_REACH_MM if upper is not None and upper.plug_on_lower else 0.0
        chosen = sample[(sample_s >= a - before) & (sample_s <= b + after)]
        here = main_at if main_at is not None and a <= main_at <= b else None
        pose = _lowest(_poses(chosen, room, _part_ups(route, centre, a, b, here)))
        if pose is None:
            pose = _lowest(_poses(chosen, room, _ups(route.outward(0.5 * (a + b), centre))))
        if pose is None:
            return None
        poses.append(pose)
    try:
        builds = _builds(poses, bed)
    except ValueError:
        return None
    return _print_minutes(poses, builds), poses, builds


def _instructions(parts, main, kept: str, fill: str, builds, minutes: float, seams, tried=(), whole=True,
                  face_up=True) -> str:
    lines = [
        "Print at 100% scale, in millimetres. No supports are added: let your printer's software add its own, "
        "and keep each part the way up it is exported. Each lies as low as it goes, which is what makes a resin "
        "print quick: every layer takes about as long, so a build takes as long as its tallest part is high.",
    ]
    text = []
    for number, build in enumerate(builds, 1):
        held = sorted(index + 1 for index, _, _ in build)
        tallest = max(parts[index - 1]["size_mm"][2] for index in held)
        text.append(
            f"build-{number:02d}.stl holds part{'s' if len(held) > 1 else ''} "
            + ", ".join(str(i) for i in held) + f" (the tallest {tallest:.0f} mm)"
        )
    lines.append(
        f"{len(builds)} build{'s' if len(builds) > 1 else ''}: " + "; ".join(text)
        + f". About {int(minutes // 60)} h {int(round(minutes % 60)):02d} min in all at about {MINUTES_PER_MM:g} min "
        "per mm of height with the supports: your printer's software gives the real time. part-NN.stl is each part "
        "alone, in the same pose."
    )
    if main is not None:
        lines.append(
            f"Part {main} is the main part: it keeps {kept.lower()} whole, with no cut near it. "
            + (
                "It is laid with its outer face there turned up, so the printer's supports go on its inner face and "
                "the face the plate lies on prints clean. "
                if face_up else
                "It only fits this printer with its outer face turned partly down: keep the printer's supports off "
                "the face the plate lies on. "
            )
            + "Print it at your machine's finest layer height; the others can be coarser."
        )
        if not whole:
            lines.append(
                f"This printer cannot hold all of {kept.lower()} in one part. The resection and the bone either "
                "side of it that the plate is fixed to are kept whole, and the cut lies beyond them."
            )
    if fill != "solid":
        what = "an open lattice" if fill == "honeycomb" else "nothing"
        lines.append(
            f"Inside each part is {what} within a {SHELL_MM:g} mm wall; the joints are solid. Drain holes of "
            f"{DRAIN_HOLE_MM:g} mm go through the wall on the underside: after printing, let the resin run out of "
            "them, rinse through them in the wash, and only then cure. Resin left inside cracks a part in time."
        )
    if len(parts) > 1:
        lines.append(
            f"The {len(parts)} parts are numbered along the jaw. Where two meet, one carries the jaw's own section as a "
            "long plug, and the other has the socket it fills, with bone left all round. There is one way in: "
            "push them straight together, tip into mouth, until the flat faces meet. Wash and cure both first, "
            "and take any support's stub off the plug flush. A drop of glue on the faces makes the joint permanent; "
            "do not force it. Plugs: " + "; ".join(
                f"{seam.length:.0f} mm long, {seam.area_mm2:.0f} mm2 in section" for seam in seams
            ) + "."
        )
        if tried:
            words = {1: "one hole", 2: "two holes", 3: "three holes"}
            marks = ", ".join(f"{words[list(FIT_TEST_CLEARANCES_MM).index(c) + 1]} for {c:.2f} mm" for c in tried)
            lines.append(
                "Print fit-test.stl first, flat on the plate with no supports. It has this kit's most slender joint, "
                f"short, and the tag on each piece says its clearance: {marks}. Use the tightest pair that goes fully "
                "home by hand as the Joint clearance when you export the kit. A plug lying on its side in a part "
                "prints a little rougher than one standing up: if in doubt take the next one up."
            )
    lines.append("assembly.json records where each part belongs in patient space.")
    return "\n".join(lines) + "\n"


def export_print_kit(folder, surface, build_mm, *, keep_whole="auto", cut_points=(), plate_points=(), midline_x=None,
                     printer_name="Custom", clearance_mm=0.15, frames=None, split_for="time", fill="solid"):
    """Write a new, self-contained kit in ``folder`` and return its files.

    ``keep_whole`` (one of ``KEEP_WHOLE``) is what the main part keeps whole, with no
    cut within ``PROTECT_MM`` of it: ``cut_points`` bound the resection and
    ``plate_points`` are the plate's holes, ``frames`` is the arch curve and
    ``midline_x`` where the front or a side starts. ``split_for`` is "time", the
    quickest print, or "parts", the fewest; ``fill`` one of ``FILLS``. An earlier kit
    in the folder is never overwritten.
    """
    import SimpleITK as sitk

    bed = np.asarray(build_mm, dtype=float)
    keep_whole = str(keep_whole).lower()
    if bed.shape != (3,) or not np.isfinite(bed).all() or np.min(bed) <= 10:
        raise ValueError("Enter three usable printer build dimensions greater than 10 mm.")
    if keep_whole not in KEEP_WHOLE:
        raise ValueError("Choose what to keep whole: " + ", ".join(KEEP_WHOLE.values()).lower() + ".")
    if split_for not in ("time", "parts"):
        raise ValueError("Split the jaw for the quickest print or for the fewest parts.")
    if fill not in FILLS:
        raise ValueError("Choose the inside of the parts: " + ", ".join(FILLS.values()).lower() + ".")
    if not np.isfinite(clearance_mm) or not 0.05 <= clearance_mm <= 0.5:
        raise ValueError("Choose a joint clearance between 0.05 and 0.5 mm.")
    cut = np.asarray(cut_points, dtype=float).reshape(-1, 3)
    plate = np.asarray(plate_points, dtype=float).reshape(-1, 3)
    if not np.isfinite(cut).all() or not np.isfinite(plate).all():
        raise ValueError("Invalid resection or plate coordinates.")
    target = Path(folder)
    if not target.is_dir():
        raise ValueError("Choose an existing print-kit destination folder.")
    if surface is None or not surface.GetNumberOfPolys():
        raise ValueError("There is no jaw surface to print.")
    vertices = vtk_to_numpy(surface.GetPoints().GetData()).astype(float)
    if not np.isfinite(vertices).all():
        raise ValueError("The model contains non-finite coordinates.")
    room = _room(bed)
    if np.any(room <= 1.0):
        raise ValueError("Enter three usable printer build dimensions greater than 10 mm.")

    route = _route_of(frames, vertices)
    mid = float(0.5 * (vertices[:, 0].min() + vertices[:, 0].max()) if midline_x is None else midline_x)
    centre = vertices.mean(axis=0)
    cut_arcs = route.along(cut) if len(cut) else np.zeros(0)
    plate_arcs = route.along(plate) if len(plate) else np.zeros(0)
    guards = _guard_span(route, keep_whole, cut_arcs, plate_arcs, mid)

    step = GRID_MM
    solid, origin = _solid_grid(surface, step)
    if not solid.any():
        raise ValueError("The jaw surface does not enclose a solid. Check the threshold.")
    solid_index = np.nonzero(solid)
    stride = max(len(solid_index[0]) // 400_000, 1)
    solid_index = tuple(i[::stride] for i in solid_index)
    solid_points = _coordinates(solid_index, origin, step)
    solid_s = route.along(solid_points)
    every = max(len(solid_points) // 12_000, 1)
    sample, sample_s = solid_points[::every], solid_s[::every]
    grid = (solid, origin, step)

    # Each height the tallest part may have, the jaw split for it, and how it prints.
    made: dict = {}
    heights = [float(room[2])]
    if split_for == "time":
        heights += [h for h in HEIGHT_BUDGETS_MM if h < room[2] - 1.0]
    best, problem = None, None
    for height in heights:
        limit = np.array([room[0], room[1], height]) - PLAN_MARGIN_MM
        for kept, guard in enumerate(guards or [None]):
            # Where the main part's outer face is to be turned up: at the resection if it
            # holds it, else the middle of what it keeps whole.
            main_at = None if guard is None else (
                float(np.median(cut_arcs)) if len(cut_arcs) and keep_whole in ("auto", "left", "right")
                and guard[0] <= float(np.median(cut_arcs)) <= guard[1] else 0.5 * (guard[0] + guard[1])
            )
            # The main part lies face up at every height tried, if it can at the printer's own.
            face_up_only = main_at is not None and bool(_poses(
                sample[(sample_s >= guard[0]) & (sample_s <= guard[1])], room - PLAN_MARGIN_MM,
                _part_ups(route, centre, guard[0], guard[1], main_at),
            ))
            try:
                seams = _plan_seams(
                    route, sample, sample_s, grid, solid_points, solid_s, limit, guard, clearance_mm, centre,
                    free=keep_whole == "none", made=made, main_at=main_at, face_up_only=face_up_only,
                )
            except ValueError as error:
                problem = problem or error
                continue
            found = _estimate(route, sample, sample_s, seams, main_at, room - PLAN_MARGIN_MM, centre, bed)
            if found is not None:
                cost = found[0] + JOINT_COST_MIN * len(seams)
                if best is None or cost < best["cost"] - 1e-6:
                    best = {"cost": cost, "seams": seams, "guard": guard, "kept": kept, "main_at": main_at}
            break
    if best is None:
        raise problem or ValueError("No split of this jaw fits this printer. Choose a larger printer.")
    seams, guard, main_at = best["seams"], best["guard"], best["main_at"]
    side_whole = guard is None or best["kept"] == 0

    image = sitk.Cast(sitk.GetImageFromArray(solid.astype(np.uint8)), sitk.sitkFloat32)
    smooth = sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(image, SMOOTH_VOXELS)).astype(np.float32)
    depth = _distance_inside(solid, step).astype(np.float32) if fill != "solid" else None
    # Position along the jaw of everything near the bone, on a coarser grid; a
    # voxel off the coarse bone takes the blank position, and is empty anyway.
    coarse = 4
    near = sitk.GetArrayFromImage(
        sitk.BinaryDilate(sitk.GetImageFromArray(solid.astype(np.uint8)), [coarse, coarse, coarse])
    )[::coarse, ::coarse, ::coarse] > 0
    along_coarse = np.zeros(near.shape, dtype=np.float32)
    index = np.nonzero(near)
    along_coarse[index] = route.along(_coordinates(index, origin, step * coarse))
    along = np.repeat(np.repeat(np.repeat(along_coarse, coarse, 0), coarse, 1), coarse, 2)[
        : solid.shape[0], : solid.shape[1], : solid.shape[2]
    ]

    limits = [None, *seams, None]
    built = []
    for i, (a, b) in enumerate(_spans(route, seams)):
        lower, upper = limits[i], limits[i + 1]
        lo_s = lower.s if lower else -np.inf
        hi_s = upper.s if upper else np.inf
        own = [item for item in (lower, upper) if item is not None]
        # The box of this part, wide enough for its plug and its neighbour's.
        occupied = (solid_s >= lo_s - JOINT_REACH_MM) & (solid_s <= hi_s + JOINT_REACH_MM)
        pad = 6
        box = tuple(
            slice(max(int(indices[occupied].min()) - pad, 0), min(int(indices[occupied].max()) + pad + 1, solid.shape[axis]))
            for axis, indices in enumerate(solid_index)
        )
        mesh = _piece_mesh(smooth, along, origin, step, lower, upper, box)
        rough = _tidy(mesh, f"Part {i + 1}")
        points = vtk_to_numpy(rough.GetPoints().GetData()).astype(float)
        here = main_at if main_at is not None and a <= main_at <= b else None
        ups = _part_ups(route, centre, a, b, here)
        # Better, at much the same height: a plug standing up, a socket not opening down.
        plugs, sockets = [], []
        if lower is not None:
            (sockets if lower.plug_on_lower else plugs).append(-lower.along)
        if upper is not None:
            (plugs if upper.plug_on_lower else sockets).append(upper.along)
        liked = [u for u in ups if all(u @ way > 0.3 * np.linalg.norm(u) for way in plugs)
                 and all(u @ way > -0.5 * np.linalg.norm(u) for way in sockets)]
        ordered = liked + [u for u in ups if not any(u is v for v in liked)]
        # Laid with some room to spare, for the scan's surface to come back on, if it goes.
        pose = _lowest(_poses(points, room - PLAN_MARGIN_MM, ordered)) or _lowest(_poses(points, room, ordered))
        face_up = here is not None and pose is not None
        if pose is None:
            pose = _lowest(_poses(points, room, _ups(route.outward(0.5 * (a + b), centre))))
        if pose is None:
            raise ValueError(f"Part {i + 1} does not fit this printer. Choose a larger printer.")
        inner = None
        if fill != "solid":
            box_points = _box_points(origin, step, box)
            shape = tuple(b.stop - b.start for b in box)
            void = _cavity(box_points, depth[box].ravel(), own, fill)
            void, _holes = _drained(void, shape, box_points, along[box].ravel(), pose.rotation[2], grid, step)
            box_origin = origin + np.array([box[2].start, box[1].start, box[0].start]) * step
            grid_void = void.reshape(shape)

            def inner(at, grid_void=grid_void, box_origin=box_origin):
                return _sampled(grid_void, box_origin, step, at) > -1.0

            mesh = _piece_mesh(smooth, along, origin, step, lower, upper, box, void)
            rough = _tidy(mesh, f"Part {i + 1}")
        part = _snapped_to_scan(rough, surface, own, inner)
        built.append({"part": part, "lo": lo_s, "hi": hi_s, "seams": own, "pose": pose, "inner": inner,
                      "main": here is not None, "face_up": face_up,
                      "cut": bool(len(cut_arcs) and ((cut_arcs >= lo_s) & (cut_arcs <= hi_s)).any())})

    # The parts as they will lie, and on which builds.
    for item in built:
        points = vtk_to_numpy(item["part"].GetPoints().GetData()).astype(float) @ item["pose"].rotation.T
        size = points.max(axis=0) - points.min(axis=0)
        if np.any(size > bed):
            raise ValueError("A part does not fit this printer. Choose a larger printer.")
        item["pose"] = _Pose(item["pose"].rotation, float(size[2]), size[:2], item["pose"].order)
    poses = [item["pose"] for item in built]
    builds = _builds(poses, bed)
    minutes = _print_minutes(poses, builds)

    report = {
        "surface_change_from_the_scan": _surface_change([(item["part"], item["inner"]) for item in built], surface, seams),
        "printer": printer_name,
        "build_mm": bed.tolist(),
        "bed_margin_mm": BED_MARGIN,
        "kept_whole": keep_whole,
        "kept_whole_arc_mm": list(guard) if guard else None,
        "all_of_it_kept_whole": bool(side_whole),
        "protected_margin_mm": PROTECT_MM,
        "midline_x_mm": mid,
        "clearance_mm": clearance_mm,
        "split_for": "the quickest print" if split_for == "time" else "the fewest parts",
        "fill": fill,
        "estimated_print_minutes": round(minutes),
        "minutes_per_mm_assumed": MINUTES_PER_MM,
        "support_allowance_mm": SUPPORT_ALLOWANCE_MM,
        "joins": [seam.report() for seam in seams],
        "parts": [],
        "builds": [],
        "units": "mm; source coordinates DICOM LPS",
    }
    with tempfile.TemporaryDirectory(prefix=".mandiplan-", dir=target) as tmp:
        staged = Path(tmp) / "kit"
        staged.mkdir()
        printed_parts = []
        for i, item in enumerate(built, 1):
            rotation = item["pose"].rotation
            oriented = vtk_to_numpy(item["part"].GetPoints().GetData()).astype(float) @ rotation.T
            low, high = oriented.min(axis=0), oriented.max(axis=0)
            shift = np.r_[(bed[:2] - (high[:2] - low[:2])) / 2.0, 0.0] - low
            printed, matrix = _transform(item["part"], rotation, shift)
            printed_parts.append((printed, low, high))
            name = f"part-{i:02d}.stl"
            write_surface_stl(staged / name, printed)
            report["parts"].append({
                "file": name,
                "world_to_print": matrix.tolist(),
                "print_to_world": np.linalg.inv(matrix).tolist(),
                "size_mm": (high - low).tolist(),
                "up_in_patient_lps": rotation[2].tolist(),
                "main_part": item["main"],
                "outer_face_up": item["face_up"],
                "holds_resection": item["cut"],
                "arc_from_mm": float(item["lo"]) if np.isfinite(item["lo"]) else None,
                "arc_to_mm": float(item["hi"]) if np.isfinite(item["hi"]) else None,
            })
        for number, build in enumerate(builds, 1):
            append = vtk.vtkAppendPolyData()
            for index, corner, turned in build:
                printed, low, high = printed_parts[index]
                points = vtk_to_numpy(printed.GetPoints().GetData()).astype(float)
                points = points - points.min(axis=0)
                if turned:
                    points = np.column_stack([points[:, 1], points[:, 0], points[:, 2]])
                points[:, :2] += corner + BED_MARGIN
                laid = vtk.vtkPolyData()
                laid.SetPolys(printed.GetPolys())
                moved = vtk.vtkPoints()
                moved.SetData(numpy_to_vtk(points, deep=True))
                laid.SetPoints(moved)
                if turned:
                    # Swapping two axes turns a solid inside out.
                    flip = vtk.vtkReverseSense()
                    flip.SetInputData(laid)
                    flip.ReverseCellsOn()
                    flip.ReverseNormalsOff()
                    flip.Update()
                    laid = flip.GetOutput()
                append.AddInputData(laid)
            append.Update()
            name = f"build-{number:02d}.stl"
            write_surface_stl(staged / name, append.GetOutput())
            report["builds"].append({
                "file": name,
                "parts": sorted(index + 1 for index, _, _ in build),
                "tallest_mm": round(max(poses[index].height for index, _, _ in build), 1),
            })
        # The joint most in need of the right clearance is the most slender one.
        slenderest = min(seams, key=lambda seam: seam.section_modulus_mm3) if seams else None
        fit_test, tried = _fit_test(slenderest, bed) if seams else (None, ())
        report["fit_test_clearances_mm"] = list(tried)
        if fit_test is not None:
            write_surface_stl(staged / "fit-test.stl", fit_test)
        (staged / "assembly.json").write_text(json.dumps(report, indent=2) + "\n")
        main = next((i for i, item in enumerate(built, 1) if item["main"]), None)
        face_up = main is not None and built[main - 1]["face_up"]
        (staged / "PRINT-AND-ASSEMBLE.txt").write_text(
            _instructions(report["parts"], main, KEEP_WHOLE[keep_whole], fill, builds, minutes, seams, tried, side_whole,
                          face_up)
        )
        # Publish only once everything is complete; never over an earlier kit.
        suffix = 1
        while True:
            final = target / ("MandiPlan-print-kit" if suffix == 1 else f"MandiPlan-print-kit-{suffix}")
            if final.exists():
                suffix += 1
                continue
            try:
                os.rename(staged, final)
                break
            except FileExistsError:
                suffix += 1
        return sorted(final.iterdir())
