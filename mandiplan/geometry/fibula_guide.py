"""A printable guide for cutting the fibula into the planned pieces.

It sits on the fibula, on the face the surgeon comes to it from (lateral by
default; DePuy lets the surgeon have it anterior too), over the whole stretch
the graft is cut from, and carries a guide for the saw at every cut.

The body. A shell standing ``GAP_MM`` off the bone, ``BASE_MM`` thick, wrapped
``WRAP_DEG`` round it centred on that face, so it seats on the bone's own shape
and lifts off the way it went on (BoneReconstructionPlanner: 0.3 mm off the
bone, 120 degrees, 4 mm; Materialise's recipe 0.3 mm; 2 to 4 mm in use).

The saw. Each cut gets a slot ``SLOT_MM`` wide (DePuy's 1.0 mm, for blades of
0.38 to 0.6 mm), in a tower of walls ``WALL_MM`` thick standing ``TOWER_MM`` above
the shell, so the blade is held over some depth. A slot's wall on the kept
piece's side lies on the planned cut, and the slot opens towards the bone that
is thrown away: wherever the blade wanders in it, the saw takes bone from the
wedge and never from a piece (guided pieces otherwise come out short).

At a joint the two cuts of a wedge lean towards each other. Where they stay far
enough apart through the guide for two slots with plastic between them, they
get two; where they do not, the joint gets one window between the two cuts,
whose two walls guide the blade for each (a flange, which held cuts better
than closed slots in Lohn's test). The planner keeps the cuts apart through the
guide's depth as well as through the bone (``REACH_MM``), so a window never
closes.

Screw holes for 2.0 mm monocortical screws hold it, in each piece clear of the
towers; the pieces' numbers are raised on it, and a P marks its proximal end.

The plate's own screw holes can be drilled through it before any cut, from
sleeves coaxial with the holes of the bent plate (``plate_drills``): the plate
then goes onto the shaped graft by holes already made where the plan put them.

Three kinds. An "in_situ" guide makes every cut in the leg. A "harvest" guide
makes only the graft's two end cuts, and drills the plate's holes; the graft is
then lifted out on its pedicle and laid in the "cage", the same shell with room
for the muscle cuff (``CAGE_GAP_MM``), deeper towers (``CAGE_TOWER_MM``: Kwan's
15 mm of guide held a blade to about 1 degree) and pins, drill bits or k-wires
of the drill's size, through sleeves into those holes, two to a piece. The
joints' wedges are cut on the table, beside the leg if the pedicle is not yet
divided.

Everything here is in the leg's own millimetres. No Qt or VTK: the guide is a
signed field (negative inside), contoured in ``render/fibula_guide_mesh.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bending_guide import DIGIT_HEIGHT_MM, digit_parts
from .fibula import fibula_volume

GAP_MM = 0.3
BASE_MM = 3.0
WRAP_DEG = 120.0
SLOT_MM = 1.0
#: The thickest blade the slots are checked with, mm.
BLADE_MM = 0.6
#: The least plastic between two slots side by side, mm.
RIB_MM = 1.5
TOWER_MM = 8.0
WALL_MM = 3.0
#: A slot runs on past the bone this far at each side, mm.
SLOT_REACH_MM = 1.5
SCREW_HOLE_MM = 2.2
#: A screw hole keeps this far from a tower, mm.
SCREW_CLEAR_MM = 2.0
#: The shell runs on past the end towers this far, mm: room for the P.
END_MM = 6.0
#: Contouring grid for printing, and for looking at, mm.
GRID_MM = 0.25
PREVIEW_GRID_MM = 0.5
#: How far out from the bone the guide reaches on its face, mm: two cuts of a
#: joint are kept apart through this as through the bone.
REACH_MM = GAP_MM + BASE_MM + TOWER_MM
#: A screw is two this far apart, at least, mm, when a piece has room for two.
TWO_SCREWS_MM = 16.0
#: A screw's path into the bone, mm: as deep as a monocortical screw goes.
SCREW_DEPTH_MM = 8.0
#: Bone of its own piece kept round a screw's path, mm.
SCREW_BONE_MM = 2.0
#: Room each side of the blade in a slot, mm: a slot is its blade and twice this.
SLOT_PLAY_MM = 0.2
#: Drill sleeves for the plate's screw holes: the wall round the bore, how far a
#: sleeve stands out from the shell to hold the drill straight, the bore's play
#: round the drill, mm.
SLEEVE_WALL_MM = 1.6
SLEEVE_MM = 5.0
DRILL_PLAY_MM = 0.1
#: The cage: room for the muscle cuff left on the graft, its towers' height, mm,
#: and the pins in the plate's drilled holes a piece is held by, at the least.
CAGE_GAP_MM = 1.0
CAGE_TOWER_MM = 12.0
CAGE_PINS = 2
#: Where a joint's two cuts close in on each other above the bone, the walls of
#: its window stop while it is still this much wider than a slot, mm.
WINDOW_OPEN_MM = 0.5
#: How far a blade's far face stays from the other cut's wall in a window, mm.
WINDOW_CLEAR_MM = 0.25
#: Bone of its own piece kept round a drill's whole path through the bone, mm.
DRILL_BONE_MM = 1.5
#: A drill leaning further than this from the guide's face is not guided there:
#: its sleeve would stand off the shell's side, degrees.
MAX_DRILL_TILT_DEG = 50.0
#: Plastic kept between a drill's bore and a slot, mm.
DRILL_SLOT_WALL_MM = 0.8


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


# -- the bone, as a distance ------------------------------------------------------


@dataclass(eq=False)
class Grid:
    """A field sampled on a regular grid: ``values[k, j, i]`` at ``origin + (i, j, k) * step``."""

    origin: np.ndarray
    step: float
    values: np.ndarray

    @property
    def shape_xyz(self) -> tuple[int, int, int]:
        nz, ny, nx = self.values.shape
        return nx, ny, nz

    def points(self, k0: int = 0, k1: int | None = None) -> np.ndarray:
        """The grid's points in slabs ``k0 .. k1 - 1``, x fastest, as (n, 3)."""
        nx, ny, nz = self.shape_xyz
        k1 = nz if k1 is None else k1
        x = self.origin[0] + np.arange(nx) * self.step
        y = self.origin[1] + np.arange(ny) * self.step
        z = self.origin[2] + np.arange(k0, k1) * self.step
        zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
        return np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    def sample(self, points: np.ndarray) -> np.ndarray:
        """Trilinear; outside the grid, the largest value it holds."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        nx, ny, nz = self.shape_xyz
        f = (points - self.origin) / self.step
        inside = np.all((f >= 0.0) & (f <= np.array([nx - 1, ny - 1, nz - 1])), axis=1)
        f = np.clip(f, 0.0, np.array([nx - 1.000001, ny - 1.000001, nz - 1.000001]))
        i = np.floor(f).astype(int)
        t = f - i
        v = self.values
        out = np.zeros(len(points))
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = (
                        (t[:, 0] if dx else 1.0 - t[:, 0])
                        * (t[:, 1] if dy else 1.0 - t[:, 1])
                        * (t[:, 2] if dz else 1.0 - t[:, 2])
                    )
                    out += w * v[i[:, 2] + dz, i[:, 1] + dy, i[:, 0] + dx]
        out[~inside] = float(v.max())
        return out


def bone_distance(volume, fibula, threshold: float, lo, hi, step: float) -> Grid:
    """Signed distance to the fibula's surface over the box ``lo``..``hi``, mm:
    negative inside the bone. The scan is resampled to ``step`` first, so the
    surface is the scan's own at ``threshold``, to a fraction of a step."""
    return distance_to_bone(fibula_volume(volume, fibula), threshold, lo, hi, step)


def distance_to_bone(bone, threshold: float, lo, hi, step: float, keep=None) -> Grid:
    """Signed distance to the surface of the largest piece of bone in ``bone``
    (a volume) over the box ``lo``..``hi``, mm: negative inside it. Given points
    ``keep`` deep in the bone wanted, the pieces holding them instead."""
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(np.ascontiguousarray(bone.array, dtype=np.float32))
    image.SetSpacing(tuple(float(v) for v in bone.spacing))
    image.SetOrigin(tuple(float(v) for v in bone.origin))
    lo = np.asarray(lo, dtype=float)
    size = np.ceil((np.asarray(hi, dtype=float) - lo) / step).astype(int) + 1
    resample = sitk.ResampleImageFilter()
    resample.SetOutputOrigin(tuple(lo))
    resample.SetOutputSpacing((float(step),) * 3)
    resample.SetSize([int(v) for v in size])
    resample.SetInterpolator(sitk.sitkLinear)
    resample.SetDefaultPixelValue(float(np.min(bone.array)))
    fine = resample.Execute(image)
    mask = sitk.BinaryThreshold(fine, lowerThreshold=float(threshold), upperThreshold=1e12, insideValue=1, outsideValue=0)
    # The fibula alone, as its surface is: the largest piece. Specks of soft
    # tissue just over the threshold beside it (a contrast-filled vessel, a
    # fascia, noise) are pieces of their own, and a guide would wrap each one.
    pieces = sitk.RelabelComponent(sitk.ConnectedComponent(mask, True), sortByObjectSize=True)
    chosen = [1]
    if keep is not None and len(keep):
        index = np.rint((np.asarray(keep, dtype=float).reshape(-1, 3) - lo) / step).astype(int)
        index = index[np.all((index >= 0) & (index < size), axis=1)]
        hit = np.array([pieces.GetPixel(*(int(v) for v in i)) for i in index], dtype=int)
        hit = hit[hit > 0]
        if len(hit):
            labels, counts = np.unique(hit, return_counts=True)
            # Not a piece only an odd point of them fell in.
            chosen = [int(v) for v in labels[counts >= max(1, 0.05 * len(hit))]]
    mask = pieces == chosen[0]
    for label in chosen[1:]:
        mask = mask | (pieces == label)
    mask = sitk.Cast(mask, sitk.sitkUInt8)
    distance = sitk.SignedMaurerDistanceMap(
        mask, insideIsPositive=False, squaredDistance=False, useImageSpacing=True
    )
    # Maurer measures to the centres of the bone's outermost voxels; the surface
    # lies half a step out from them.
    values = sitk.GetArrayFromImage(distance).astype(np.float32) - np.float32(0.5 * step)
    return Grid(lo, float(step), values)


# -- the guide ---------------------------------------------------------------------


@dataclass(eq=False)
class Cut:
    """One cut through the guide: a piece's end, and where its slot runs."""

    point: np.ndarray  # on the fibula's line
    normal: np.ndarray  # out of the piece it ends: into the bone thrown away
    piece: int  # the number of the piece it ends
    across: np.ndarray  # in its plane, square to the guide's face
    travel: np.ndarray  # in its plane, out from the bone through the guide
    centre: float  # the middle of the bone across, from ``point`` along ``across``
    half_span: float  # half the slot's length across, mm
    top: float  # how far out along ``travel`` its tower stands, from the line, mm
    slot_mm: float = SLOT_MM  # the slot's width: the blade and its play

    def local(self, points: np.ndarray):
        rel = points - self.point
        return rel @ self.normal, rel @ self.across - self.centre, rel @ self.travel

    def tower(self, points: np.ndarray) -> np.ndarray:
        n, y, t = self.local(points)
        return np.maximum.reduce(
            (-WALL_MM - n, n - (self.slot_mm + WALL_MM), np.abs(y) - (self.half_span + WALL_MM), -t, t - self.top)
        )

    def slot(self, points: np.ndarray) -> np.ndarray:
        n, y, _ = self.local(points)
        return np.maximum.reduce((-n, n - self.slot_mm, np.abs(y) - self.half_span))

    def ball(self) -> tuple[np.ndarray, float]:
        """A ball holding its tower, and the shell and bone under it."""
        centre = self.point + self.centre * self.across + 0.5 * self.top * self.travel
        radius = np.sqrt((self.half_span + WALL_MM) ** 2 + (0.5 * self.top) ** 2 + (self.slot_mm + WALL_MM) ** 2)
        return centre, float(radius) + 1.0


@dataclass(eq=False)
class Opening:
    """Where the saw goes through: one cut's slot, or a joint's window between two."""

    cuts: tuple

    @property
    def is_window(self) -> bool:
        return len(self.cuts) == 2

    def _frame(self):
        """A window's own measure across: one for both its cuts (each cut's slot
        length along its own plane would cut the other's short at the ends,
        where the two planes turn from each other); its middle; its way out.

        Its ends stand square to both cuts' ways out of the bone. A cut that
        leans across as well as along the bone has a way out that drifts
        across as it rises; ends square to the mean of the two cuts' measures
        would let that drift carry the blade into an end wall above the bone."""
        a, b = self.cuts
        # The two cuts face opposite ways, so their measures across run opposite.
        sign = 1.0 if float(a.across @ b.across) >= 0.0 else -1.0
        across = a.across + sign * b.across
        first = a.travel
        second = b.travel - float(b.travel @ first) * first
        across = across - float(across @ first) * first
        if np.linalg.norm(second) > 1e-3:
            second = second / np.linalg.norm(second)
            across = across - float(across @ second) * second
        across = _unit(across)
        middle = 0.5 * ((a.point + a.centre * a.across) + (b.point + b.centre * b.across))
        travel = _unit(a.travel + b.travel)
        return across, middle, travel

    def half_span(self) -> float:
        """Half its length across: far enough for its cut's slot, or both, the
        slot's whole width and not only its kept wall."""
        if not self.is_window:
            return self.cuts[0].half_span
        across, middle, _ = self._frame()
        reach = 0.0
        for cut in self.cuts:
            for sign in (-1.0, 1.0):
                for n in (0.0, cut.slot_mm):
                    end = cut.point + (cut.centre + sign * cut.half_span) * cut.across + n * cut.normal
                    reach = max(reach, abs(float((end - middle) @ across)))
        return reach + 0.5

    def corners(self) -> np.ndarray:
        """The corners of its walls' outline, (n, 3): what a box round the guide
        must hold, however the walls lean."""
        if not self.is_window:
            cut = self.cuts[0]
            return np.array([
                cut.point + n * cut.normal + (cut.centre + y) * cut.across + t * cut.travel
                for n in (-WALL_MM, cut.slot_mm + WALL_MM)
                for y in (-(cut.half_span + WALL_MM), cut.half_span + WALL_MM)
                for t in (0.0, cut.top)
            ])
        a, b = self.cuts
        across, middle, travel = self._frame()
        reach = self.half_span() + WALL_MM
        # The walls are where -n_a <= W, -n_b <= W, |y| <= reach and 0 <= t <= top:
        # each corner is where three of those bounds meet and the rest hold.
        normals = np.array([-a.normal, -b.normal, across, -across, -travel, travel])
        offsets = np.array([
            WALL_MM - float(a.normal @ a.point),
            WALL_MM - float(b.normal @ b.point),
            reach + float(across @ middle),
            reach - float(across @ middle),
            -float(travel @ middle),
            self.top() + float(travel @ middle),
        ])
        out = []
        for i in range(6):
            for j in range(i + 1, 6):
                for k in range(j + 1, 6):
                    rows = normals[[i, j, k]]
                    if abs(float(np.linalg.det(rows))) < 1e-9:
                        continue
                    point = np.linalg.solve(rows, offsets[[i, j, k]])
                    if np.all(normals @ point <= offsets + 1e-6):
                        out.append(point)
        return np.array(out)

    def field(self, points: np.ndarray) -> np.ndarray:
        """Negative inside the opening: the saw's way through the guide."""
        if not self.is_window:
            return self.cuts[0].slot(points)
        a, b = self.cuts
        across, middle, _ = self._frame()
        na = (points - a.point) @ a.normal
        nb = (points - b.point) @ b.normal
        y = (points - middle) @ across
        return np.maximum.reduce((-na, -nb, np.abs(y) - self.half_span()))

    def tower(self, points: np.ndarray) -> np.ndarray:
        """The walls standing round the opening, negative inside: ``WALL_MM`` past
        each cut on its kept piece's side, and past the opening's ends."""
        if not self.is_window:
            return self.cuts[0].tower(points)
        a, b = self.cuts
        across, middle, travel = self._frame()
        na = (points - a.point) @ a.normal
        nb = (points - b.point) @ b.normal
        y = (points - middle) @ across
        t = (points - middle) @ travel
        return np.maximum.reduce(
            (-WALL_MM - na, -WALL_MM - nb, np.abs(y) - (self.half_span() + WALL_MM), -t, t - self.top())
        )

    def top(self) -> float:
        """How far out its walls stand, from the line: a slot's its tower's; a
        window's, along its own way out from its middle, as high as the higher
        of its cuts' towers, each measured along its own way out."""
        if not self.is_window:
            return self.cuts[0].top
        _, middle, travel = self._frame()
        return max(float((c.point + c.centre * c.across + c.top * c.travel - middle) @ travel) for c in self.cuts)

    def stop_below_crossing(self, margin: float) -> None:
        """Lower a window's walls below where its two cuts cross: past that line
        each cut's plane runs into the other's wall, and a blade pressed to one
        cut's wall would catch on the other's. Each cut is followed out from the
        bone at both ends of its slot, the blade's far face kept ``margin`` on
        the open side of the other cut. Where they cross at the bone already, or
        never, there is nothing to lower."""
        if not self.is_window:
            return
        _, middle, travel = self._frame()
        stop = self.top()
        for cut, other in (self.cuts, self.cuts[::-1]):
            # The blade's far face lies its slot's width off its kept wall.
            need = margin + cut.slot_mm * max(0.0, -float(cut.normal @ other.normal))
            closing = float(cut.travel @ other.normal)
            if closing >= 0.0:
                continue
            for sign in (-1.0, 1.0):
                end = cut.point + (cut.centre + sign * cut.half_span) * cut.across
                open_ = float((end - other.point) @ other.normal)
                t = (open_ - need) / -closing
                if t <= 0.0:
                    continue
                stop = min(stop, float((end + t * cut.travel - middle) @ travel))
        if stop >= self.top():
            return
        for cut in self.cuts:
            base = float((cut.point + cut.centre * cut.across - middle) @ travel)
            cut.top = min(cut.top, max(stop - base, 0.0) / max(float(cut.travel @ travel), 0.5))

    def ball(self) -> tuple[np.ndarray, float]:
        """A ball holding its walls, and the shell and bone under them."""
        if not self.is_window:
            return self.cuts[0].ball()
        a, b = self.cuts
        across, middle, travel = self._frame()
        top = self.top()
        wide = float(np.linalg.norm(a.point - b.point)) + top + 2.0 * WALL_MM + max(a.slot_mm, b.slot_mm)
        radius = np.sqrt((self.half_span() + WALL_MM) ** 2 + (0.5 * top) ** 2 + wide**2)
        return middle + 0.5 * top * travel, float(radius) + 2.0


@dataclass(eq=False)
class Screw:
    point: np.ndarray  # on the fibula's line
    direction: np.ndarray  # out from the bone, through the guide
    piece: int

    def hole(self, points: np.ndarray) -> np.ndarray:
        rel = points - self.point
        along = rel @ self.direction
        return np.linalg.norm(rel - along[:, None] * self.direction, axis=1) - 0.5 * SCREW_HOLE_MM


@dataclass(eq=False)
class Drill:
    """One of the plate's screw holes, drilled through the guide before the cuts.

    Along its axis ``t`` runs from ``point`` (where the plate's hole centre comes
    to lie, carried into the leg) outwards along ``direction``; the bone is
    between ``exit`` and ``entry``, both negative: the drill goes in at
    ``entry`` and out of the far cortex at ``exit``."""

    point: np.ndarray
    direction: np.ndarray  # unit, out of the bone along the screw's axis
    piece: int
    hole: int  # the plate's hole number, from 1
    diameter: float  # the drill's, mm
    entry: float = 0.0
    exit: float = 0.0
    #: How far the guide's surface stands out from where the drill goes in: its
    #: gap off the bone and its shell, mm.
    shell: float = GAP_MM + BASE_MM

    @property
    def bore_radius(self) -> float:
        return 0.5 * self.diameter + DRILL_PLAY_MM

    @property
    def sleeve_radius(self) -> float:
        return self.bore_radius + SLEEVE_WALL_MM

    @property
    def top(self) -> float:
        """Where its sleeve ends, along its axis."""
        return self.entry + self.shell + SLEEVE_MM

    def _local(self, points: np.ndarray):
        rel = points - self.point
        t = rel @ self.direction
        r = np.linalg.norm(rel - t[:, None] * self.direction, axis=1)
        return t, r

    def bore(self, points: np.ndarray) -> np.ndarray:
        """Negative inside the drill's way through the guide: all along its axis."""
        _, r = self._local(points)
        return r - self.bore_radius

    def sleeve(self, points: np.ndarray) -> np.ndarray:
        """Negative inside the sleeve: from just off the bone to its top."""
        t, r = self._local(points)
        return np.maximum.reduce((r - self.sleeve_radius, self.entry - t, t - self.top))

    def ball(self) -> tuple[np.ndarray, float]:
        middle = self.point + 0.5 * (self.entry + self.top) * self.direction
        half = 0.5 * (self.top - self.entry)
        return middle, float(np.hypot(half, self.sleeve_radius)) + 1.0


@dataclass(eq=False)
class FibulaGuide:
    origin: np.ndarray  # on the line at the lowest cut
    axis: np.ndarray  # up the fibula
    side: np.ndarray  # out of the bone on the guide's face
    across: np.ndarray  # axis x side
    face: str  # "lateral" or "anterior"
    u_range: tuple[float, float]  # the shell's run along the axis, from the origin
    cuts: list[Cut]
    openings: list[Opening]
    screws: list[Screw]
    labels: list = field(default_factory=list)
    #: The least plastic between two slots side by side, as planned, mm; inf if none.
    rib_mm: float = float("inf")
    #: Pieces too short for a screw clear of their towers.
    unscrewed: list[int] = field(default_factory=list)
    #: The bone's top, seen from the guide's face: see ``TopMap``.
    tops: object = None
    #: The slots' width, and the blade they are checked with, mm.
    slot_mm: float = SLOT_MM
    blade_mm: float = BLADE_MM
    #: The plate's screw holes drilled through it, and why any others are not.
    drills: list = field(default_factory=list)
    skipped_drills: list = field(default_factory=list)
    #: Pieces held by their drills, the guide having no room for a screw in them.
    held_by_drills: list = field(default_factory=list)
    #: "in_situ": every cut made through it in the leg; "harvest": only the graft's
    #: two ends, the joints being cut afterwards in the cage; "cage": the joints,
    #: the graft pinned in it through the plate's drilled holes.
    kind: str = "in_situ"
    #: How far it stands off the bone, and its towers' height, mm.
    gap_mm: float = GAP_MM
    tower_mm: float = TOWER_MM
    #: In a cage, how many pins hold each piece, by its number.
    pins: dict = field(default_factory=dict)

    def field(self, points: np.ndarray, bone: np.ndarray) -> np.ndarray:
        """The guide, negative inside, at ``points`` whose distance to the bone is ``bone``.

        Each tower, label, opening and hole is worked out only near itself: far
        from it, it changes nothing. ``labels`` are ``(centre, radius, parts)``:
        a word's strokes and a ball holding them.
        """
        points = np.asarray(points, dtype=float)
        bone = np.asarray(bone, dtype=float)
        # Away from the shell's band round the bone and from every tower there is
        # nothing: the shell's own bound says so, and nothing else need be worked out.
        gap = self.gap_mm
        solid = np.maximum(bone - (gap + BASE_MM), gap - bone)
        balls = [opening.ball() for opening in self.openings]
        near_opening = [np.linalg.norm(points - c, axis=1) < r for c, r in balls]
        near_drill = [np.linalg.norm(points - c, axis=1) < r for c, r in (d.ball() for d in self.drills)]
        active = bone < gap + BASE_MM + 1.0
        for near in near_opening + near_drill:
            active |= near
        if not active.any():
            return solid
        at = points[active]
        d = bone[active]
        rel = at - self.origin
        u, x, y = rel @ self.axis, rel @ self.side, rel @ self.across
        half = np.radians(0.5 * WRAP_DEG)
        sector = np.maximum(-np.sin(half) * x + np.cos(half) * y, -np.sin(half) * x - np.cos(half) * y)
        part = np.maximum.reduce(
            (gap - d, d - (gap + BASE_MM), sector, self.u_range[0] - u, u - self.u_range[1])
        )
        nears = [near[active] for near in near_opening]
        for opening, near in zip(self.openings, nears):
            if near.any():
                part[near] = np.minimum(part[near], opening.tower(at[near]))
        drill_nears = [near[active] for near in near_drill]
        for drill, near in zip(self.drills, drill_nears):
            if near.any():
                part[near] = np.minimum(part[near], drill.sleeve(at[near]))
        for centre, radius, parts in self.labels:
            near = np.linalg.norm(at - centre, axis=1) < radius
            if not near.any():
                continue
            for glyph in parts:
                local = (at[near] - glyph.centre) @ glyph.frame
                part[near] = np.minimum(part[near], glyph.field((local[:, 0], local[:, 1], local[:, 2])))
        # Nothing within the gap of the bone, wherever the towers reach; and
        # nothing under the bone's top seen from the guide's face, so it lifts
        # straight off that face however its towers lean.
        part = np.maximum(part, gap - d)
        if self.tops is not None:
            top = self.tops.at(u, y)
            under = np.isfinite(top)
            part[under] = np.maximum(part[under], top[under] + gap - x[under])
        for opening, near in zip(self.openings, nears):
            if near.any():
                part[near] = np.maximum(part[near], -opening.field(at[near]))
        for screw in self.screws:
            near = np.abs((at - screw.point) @ self.axis) < SCREW_HOLE_MM
            if near.any():
                part[near] = np.maximum(part[near], -screw.hole(at[near]))
        for drill, near in zip(self.drills, drill_nears):
            if near.any():
                part[near] = np.maximum(part[near], -drill.bore(at[near]))
        solid[active] = part
        return solid

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """A box, in the leg's axes, that holds the guide and the bone under it."""
        reach = max(c.top for c in self.cuts) + 2.0
        wide = max(o.half_span() for o in self.openings) + max(abs(c.centre) for c in self.cuts) + WALL_MM + 2.0
        corners = [
            self.origin + u * self.axis + x * self.side + y * self.across
            for u in (self.u_range[0] - 1.0, self.u_range[1] + 1.0)
            for x in (-wide, reach)
            for y in (-wide, wide)
        ]
        lo, hi = np.min(corners, axis=0), np.max(corners, axis=0)
        # Walls lean with their cuts and sleeves with their drills: where they
        # reach past that, the box reaches with them, or they would be cut flat.
        reaching = [opening.corners() for opening in self.openings]
        for drill in self.drills:
            ends = drill.point + np.outer([drill.entry, drill.top], drill.direction)
            reaching.append(np.vstack([ends - drill.sleeve_radius, ends + drill.sleeve_radius]))
        reaching = np.vstack(reaching)
        return np.minimum(lo, reaching.min(axis=0) - 1.0), np.maximum(hi, reaching.max(axis=0) + 1.0)


@dataclass(eq=False)
class TopMap:
    """How far out on the guide's face the bone reaches, over a grid along and
    across it: ``values[i, j]`` at ``u0 + i * step`` along, ``y0 + j * step``
    across; -inf where there is no bone under that spot."""

    u0: float
    y0: float
    step: float
    values: np.ndarray

    STEP_MM = 0.5

    @classmethod
    def of(cls, bone_points, origin, axis, side, across, step: float | None = None,
           fill: int = 0, grow: int = 2) -> "TopMap":
        """The map of ``bone_points`` seen along ``side`` from ``origin``. The
        surface's points are about a voxel apart: the cells between them are
        filled, each with the highest of its neighbours, ``fill`` times; then
        every cell is raised so ``grow`` times (the bone's top rounded up)."""
        rel = np.asarray(bone_points, dtype=float) - origin
        u, x, y = rel @ axis, rel @ side, rel @ across
        step = cls.STEP_MM if step is None else float(step)
        u0, y0 = float(u.min()) - step, float(y.min()) - step
        shape = (int(np.ceil((u.max() - u0) / step)) + 3, int(np.ceil((y.max() - y0) / step)) + 3)
        values = np.full(shape, -np.inf)
        np.maximum.at(values, (np.rint((u - u0) / step).astype(int), np.rint((y - y0) / step).astype(int)), x)
        for k in range(fill + grow):
            padded = np.pad(values, 1, constant_values=-np.inf)
            grown = np.max(
                [padded[1 + di : 1 + di + shape[0], 1 + dj : 1 + dj + shape[1]] for di in (-1, 0, 1) for dj in (-1, 0, 1)],
                axis=0,
            )
            values = np.where(np.isfinite(values), values, grown) if k < fill else grown
        return cls(u0, y0, step, values)

    def at(self, u: np.ndarray, y: np.ndarray) -> np.ndarray:
        i = np.rint((u - self.u0) / self.step).astype(int)
        j = np.rint((y - self.y0) / self.step).astype(int)
        inside = (i >= 0) & (i < self.values.shape[0]) & (j >= 0) & (j < self.values.shape[1])
        out = np.full(np.shape(u), -np.inf)
        out[inside] = self.values[i[inside], j[inside]]
        return out


def _faces_up_the_leg(plan):
    """Each cut, lowest first, with the number of the piece it ends."""
    out = []
    for piece in plan.pieces_up_the_leg():
        out.append((piece.distal_face, piece.number))
        out.append((piece.proximal_face, piece.number))
    return out


def _axial_gap(axis, a, b, points) -> np.ndarray:
    """How far apart, along ``axis``, the planes of cut ``a`` (lower) and ``b`` lie
    at each of ``points``: positive while ``b`` is above ``a``."""
    def height(cut):
        return ((cut.point - points) @ cut.normal) / float(cut.normal @ axis)

    return height(b) - height(a)


def slot_width(blade_mm: float) -> float:
    """The slot for a blade ``blade_mm`` thick: the blade, and play each side."""
    return float(blade_mm) + 2.0 * SLOT_PLAY_MM


def plan_guide(
    plan,
    fibula,
    bone_points: np.ndarray,
    face: str = "lateral",
    blade_mm: float = BLADE_MM,
    slot_mm: float | None = None,
    drills=(),
    kind: str = "in_situ",
) -> FibulaGuide:
    """The guide for cutting ``plan``'s pieces from ``fibula``, seated on ``face``.

    ``bone_points`` are points of the fibula's surface, in the leg. Its slots are
    ``slot_mm`` wide, the blade ``blade_mm`` and its play if not given. ``drills``
    are the plate's screw holes to drill through it (see ``plate_drills``); those
    it cannot guide are listed in ``skipped_drills``. ``kind`` "harvest" makes
    only the graft's two end cuts, the joints being cut afterwards in the cage;
    "cage" makes the joints' cuts, the graft pinned in it by ``drills``.
    """
    if kind not in ("in_situ", "harvest", "cage"):
        raise ValueError(f"unknown kind of fibula guide: {kind}")
    bone_points = np.asarray(bone_points, dtype=float)
    slot = slot_width(blade_mm) if slot_mm is None else float(slot_mm)
    if slot <= blade_mm:
        raise ValueError(f"a {slot:.2f} mm slot cannot take a {blade_mm:.2f} mm blade")
    every_face = _faces_up_the_leg(plan)
    faces = every_face
    stand_off, tower = GAP_MM, TOWER_MM
    if kind == "harvest":
        faces = [faces[0], faces[-1]]
    elif kind == "cage":
        if len(plan.pieces) < 2:
            raise ValueError("A graft of one piece has no joint to cut in a cage.")
        if not len(drills):
            raise ValueError(
                "A cage holds the graft by the plate's holes drilled through the harvest guide: "
                "drill them through it first."
            )
        faces = faces[1:-1]
        stand_off, tower = CAGE_GAP_MM, CAGE_TOWER_MM
    reach_mm = stand_off + BASE_MM + tower
    low, high = plan.harvest_mm
    origin = fibula.point_at(low)
    axis = _unit(fibula.point_at(high) - origin)
    side = fibula.side_at(0.5 * (low + high), face)
    side = _unit(side - float(side @ axis) * axis)
    across = np.cross(axis, side)
    radius = float(np.max(fibula.radius_mm))
    cuts: list[Cut] = []
    for face_, number in faces:
        normal = _unit(face_.normal)
        point = np.asarray(face_.point, dtype=float)
        cut_across = _unit(np.cross(normal, side))
        travel = _unit(side - float(side @ normal) * normal)
        near = bone_points[np.abs((bone_points - point) @ normal) < 1.0]
        if len(near) >= 12:
            ys = (near - point) @ cut_across
            centre = 0.5 * float(ys.max() + ys.min())
            half_span = 0.5 * float(ys.max() - ys.min()) + SLOT_REACH_MM
        else:
            centre, half_span = 0.0, radius + SLOT_REACH_MM
        around = bone_points[np.abs((bone_points - point) @ axis) < 4.0]
        outer = float(((around - point) @ side).max()) if len(around) else radius
        top = (outer + stand_off + BASE_MM + tower) / max(float(travel @ side), 0.5)
        cuts.append(Cut(point, normal, number, cut_across, travel, centre, half_span, top, slot))
    # A cage has only joints: its cuts come in twos. The others start and end with
    # a cut of the graft's own ends, each on its own.
    first = 0 if kind == "cage" else 1
    openings: list[Opening] = [] if kind == "cage" else [Opening((cuts[0],))]
    rib = float("inf")
    for k in range(first, len(cuts) - 1, 2):
        a, b = cuts[k], cuts[k + 1]
        # The room the guide takes over this joint: the bone under it and the
        # guide's depth above, on its face.
        region = bone_points[np.abs((bone_points - 0.5 * (a.point + b.point)) @ axis) < 12.0]
        facing = region[((region - a.point) @ side) >= 0.0] if len(region) else region
        sample = np.vstack([facing + d * side for d in np.linspace(0.0, reach_mm, 5)]) if len(facing) else facing
        gap = float(_axial_gap(axis, a, b, sample).min()) if len(sample) else float(
            _axial_gap(axis, a, b, a.point[None, :])[0]
        )
        if gap >= 2.0 * slot + RIB_MM:
            openings.append(Opening((a,)))
            openings.append(Opening((b,)))
            rib = min(rib, gap - 2.0 * slot)
        else:
            openings.append(Opening((a, b)))
            # A wedge that narrows towards the guide's face: its two cuts close in
            # on each other above the bone. The window's walls stop while it is
            # still wider than a slot (the planner keeps it so through REACH_MM;
            # a cage's deeper towers would reach past that).
            if len(facing):
                heights = np.linspace(0.0, reach_mm, 25)
                widths = np.array([float(_axial_gap(axis, a, b, facing + h * side).min()) for h in heights])
                if widths[-1] < slot + WINDOW_OPEN_MM:
                    open_ = heights[widths >= slot + WINDOW_OPEN_MM]
                    cap = float(open_.max()) if len(open_) else 0.0
                    for cut in (a, b):
                        outer = float(((facing - cut.point) @ side).max())
                        cut.top = min(cut.top, (outer + cap) / max(float(cut.travel @ side), 0.5))
            # Measured over the bone, that may still leave the walls past where
            # the cuts cross at an end of the window, beyond the bone's edge.
            openings[-1].stop_below_crossing(WINDOW_CLEAR_MM)
    if kind != "cage":
        openings.append(Opening((cuts[-1],)))
    # Along the axis: from below the lowest tower to above the highest; a cage
    # from the graft's lower end to its upper.
    ends = [float((np.asarray(f.point, dtype=float) - origin) @ axis) for f, _ in every_face]
    if kind != "cage":
        ends = [float((c.point - origin) @ axis) for c in cuts]
    u_range = (min(ends) - (slot + WALL_MM + END_MM), max(ends) + (slot + WALL_MM + END_MM))
    guide = FibulaGuide(origin, axis, side, across, face, u_range, cuts, openings, [], [], rib)
    guide.slot_mm, guide.blade_mm, guide.kind = slot, float(blade_mm), kind
    guide.gap_mm, guide.tower_mm = stand_off, tower
    guide.tops = TopMap.of(bone_points, origin, axis, side, across)
    guide.drills, guide.skipped_drills = _guided_drills(guide, drills, bone_points)
    if kind == "cage":
        guide.pins = {p.number: sum(1 for d in guide.drills if d.piece == p.number) for p in plan.pieces}
    _place_screws_and_labels(guide, plan, fibula, bone_points)
    return guide


def _guided_drills(guide: FibulaGuide, drills, bone_points) -> tuple[list, list]:
    """The drills the guide can hold, and why it cannot hold the others: one that
    leans too far from its face, comes in outside its wrap, or runs into a slot."""
    from dataclasses import replace

    kept, skipped = [], []
    radius_out = guide.gap_mm + BASE_MM
    half = np.radians(0.5 * WRAP_DEG)
    for drill in drills:
        drill = replace(drill, shell=radius_out)
        tilt = float(np.degrees(np.arccos(np.clip(drill.direction @ guide.side, -1.0, 1.0))))
        if tilt > MAX_DRILL_TILT_DEG:
            skipped.append((drill.hole, f"leans {tilt:.0f} degrees from the guide's face"))
            continue
        # Where it comes through the shell: within the wrap, its sleeve and all.
        at = drill.point + (drill.entry + radius_out) * drill.direction - guide.origin
        x, y = float(at @ guide.side), float(at @ guide.across)
        reach = max(float(np.hypot(x, y)), 1.0)
        if abs(float(np.arctan2(y, x))) + drill.sleeve_radius / reach > half:
            skipped.append((drill.hole, "comes in outside the guide's wrap round the bone"))
            continue
        # Plastic all round its bore, between it and every slot.
        t = np.linspace(drill.entry, drill.top, 24)
        ring = [np.cos(a) * _square_to(drill.direction) + np.sin(a) * np.cross(drill.direction, _square_to(drill.direction))
                for a in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)]
        wall = drill.bore_radius + DRILL_SLOT_WALL_MM
        samples = np.vstack([drill.point + np.outer(t, drill.direction) + wall * r for r in ring])
        if any(float(o.field(samples).min()) < 0.0 for o in guide.openings):
            skipped.append((drill.hole, "is too close to a slot to have plastic round it"))
            continue
        u = float((drill.point - guide.origin) @ guide.axis)
        if not guide.u_range[0] + drill.sleeve_radius <= u <= guide.u_range[1] - drill.sleeve_radius:
            skipped.append((drill.hole, "is beyond the guide's ends"))
            continue
        kept.append(drill)
    return kept, skipped


def _square_to(direction: np.ndarray) -> np.ndarray:
    """A unit vector square to ``direction``."""
    other = np.array([1.0, 0.0, 0.0]) if abs(direction[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    return _unit(np.cross(direction, other))


def _distance_to_line(points: np.ndarray, point: np.ndarray, direction: np.ndarray) -> np.ndarray:
    rel = points - point
    return np.linalg.norm(rel - np.outer(rel @ direction, direction), axis=1)


def _outer_height(bone_points, origin, axis, side, across, u: float, y: float) -> float:
    """How far out on the guide's face the bone's surface is, at ``u`` along and ``y`` across."""
    rel = bone_points - origin
    near = (np.abs(rel @ axis - u) < 1.5) & (np.abs(rel @ across - y) < 1.0) & ((rel @ side) > 0.0)
    if not near.any():
        return float((rel @ side).max()) if len(rel) else 0.0
    return float((rel[near] @ side).max())


def _radius_at(bone_points, origin, axis, side, across, u: float, angle: float) -> float:
    """How far from the line the bone's surface is at ``u`` along, ``angle`` round
    from the guide's face (radians)."""
    rel = bone_points - origin
    along = rel @ axis
    x, y = rel @ side, rel @ across
    near = (np.abs(along - u) < 1.5) & (np.abs(np.arctan2(y, x) - angle) < np.radians(4.0))
    if not near.any():
        return float(np.hypot(x, y).max()) if len(rel) else 0.0
    return float(np.hypot(x[near], y[near]).max())


def _place_screws_and_labels(guide: FibulaGuide, plan, fibula, bone_points) -> None:
    """Screw holes to hold the guide, in each piece clear of its towers and of
    the drills, and the pieces' numbers. A harvest guide is screwed only in the
    graft's two end pieces, the only ones it cuts."""
    axis, side, across, origin = guide.axis, guide.side, guide.across, guide.origin
    radius = 0.5 * SCREW_HOLE_MM
    clear_of_towers = WALL_MM + SCREW_CLEAR_MM + radius
    in_bone = SCREW_BONE_MM + radius
    cut_here = [c.point for c in guide.cuts]
    pieces = plan.pieces_up_the_leg()
    if guide.kind == "harvest":
        screwed = {pieces[0].number, pieces[-1].number}
    elif guide.kind == "cage":
        # Held by its pins; a piece with too few gets a screw too, if it has room.
        screwed = {p.number for p in pieces if guide.pins.get(p.number, 0) < CAGE_PINS}
    else:
        screwed = {p.number for p in pieces}
    shell = guide.gap_mm + BASE_MM

    def is_cut(face_) -> bool:
        return any(np.linalg.norm(np.asarray(face_.point, dtype=float) - p) < 1e-6 for p in cut_here)

    def at_level(face_, height: float) -> float:
        # Where the face's plane is along the axis, ``height`` out on the guide's face.
        normal = _unit(face_.normal)
        return float((np.asarray(face_.point, dtype=float) - origin) @ axis) - height * float(side @ normal) / float(
            axis @ normal
        )

    def levels(face_, entry: float):
        out = [(entry, in_bone), (entry - SCREW_DEPTH_MM, in_bone)]
        if is_cut(face_):
            out.append((entry + shell, clear_of_towers))
        return out

    for piece in pieces:
        lower, upper = sorted(
            (piece.distal_face, piece.proximal_face),
            key=lambda f: float((np.asarray(f.point, dtype=float) - origin) @ axis),
        )
        # A cut leans, and the bone's surface rises and falls: try each place along
        # the piece, with the bone's surface where the screw goes in there, and keep
        # those whose whole path is clear of the towers at the guide's surface,
        # inside the piece from the bone's surface to the screw's tip, and clear
        # of every drill and its sleeve.
        ends = [float((np.asarray(f.point, dtype=float) - origin) @ axis) for f in (lower, upper)]
        candidates = np.arange(min(ends) - 15.0, max(ends) + 15.0, 0.5)
        fits = []
        for u in candidates:
            entry = _outer_height(bone_points, origin, axis, side, across, float(u), 0.0)
            ok = all(at_level(lower, h) + m <= u for h, m in levels(lower, entry)) and all(
                u <= at_level(upper, h) - m for h, m in levels(upper, entry)
            )
            if ok and guide.drills:
                line = origin + u * axis + np.outer(np.linspace(entry - SCREW_DEPTH_MM, entry + shell + 1.0, 12), side)
                ok = all(
                    float(_distance_to_line(line, d.point, d.direction).min()) >= d.sleeve_radius + radius + 0.5
                    for d in guide.drills
                )
            fits.append(ok)
        fits = np.array(fits)
        run = _longest_run(fits)
        text = str(piece.number)
        label_half = 0.5 * len(text) * (0.6 * DIGIT_HEIGHT_MM + 0.8)
        middle = 0.5 * sum(ends)
        wanted = piece.number in screwed
        if run is None or not wanted:
            if wanted:
                if guide.kind != "cage" and any(d.piece == piece.number for d in guide.drills):
                    guide.held_by_drills.append(piece.number)
                elif guide.kind != "cage" or guide.pins.get(piece.number, 0) < CAGE_PINS:
                    guide.unscrewed.append(piece.number)
            places = []
            label_at = (middle, 0.0) if run is None else (0.5 * (candidates[run[0]] + candidates[run[1]]), 0.0)
        else:
            lo, hi = float(candidates[run[0]]), float(candidates[run[1]])
            if hi - lo >= 2.0 * (label_half + SCREW_CLEAR_MM + radius) and hi - lo >= TWO_SCREWS_MM:
                places = [lo + 0.25 * (hi - lo), hi - 0.25 * (hi - lo)]
                label_at = (0.5 * (lo + hi), 0.0)
            else:
                places = [0.5 * (lo + hi)]
                label_at = (0.5 * (lo + hi), radius + SCREW_CLEAR_MM + 0.5 * DIGIT_HEIGHT_MM)
        for u in places:
            guide.screws.append(Screw(origin + u * axis, side.copy(), piece.number))
        u, y = label_at
        guide.labels.append(_word(_label(text, guide, bone_points, float(u), y)))
    # The proximal end: a P beyond the highest tower, or in a cage beyond the graft.
    top = guide.u_range[1] - 0.5 * END_MM
    guide.labels.append(_word(_label("P", guide, bone_points, top, 0.0)))


def _longest_run(flags: np.ndarray) -> tuple[int, int] | None:
    """The first and last index of the longest run of True in ``flags``."""
    best, start = None, None
    for i, flag in enumerate(np.append(flags, False)):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if best is None or i - 1 - start > best[1] - best[0]:
                best = (start, i - 1)
            start = None
    return best


def _word(parts: list) -> tuple[np.ndarray, float, list]:
    """A word's strokes, with a ball that holds them all."""
    centres = np.array([p.centre for p in parts])
    middle = centres.mean(axis=0)
    radius = max(float(np.linalg.norm(p.centre - middle) + np.linalg.norm(p.half)) for p in parts) + 0.5
    return middle, radius, parts


def _label(text: str, guide: FibulaGuide, bone_points, u: float, y: float) -> list:
    """Raised characters on the shell at ``u`` along and about ``y`` across, reading
    up the leg, flat on the shell where they stand: sunk 0.3 mm into it."""
    reach = _radius_at(bone_points, guide.origin, guide.axis, guide.side, guide.across, u, 0.0)
    angle = y / max(reach + guide.gap_mm + BASE_MM, 1.0)
    radius = _radius_at(bone_points, guide.origin, guide.axis, guide.side, guide.across, u, angle)
    normal = np.cos(angle) * guide.side + np.sin(angle) * guide.across
    up = _unit(np.cross(normal, guide.axis))
    centre = guide.origin + u * guide.axis + (radius + guide.gap_mm + BASE_MM) * normal
    return digit_parts(text, centre, guide.axis, up, normal)


# -- following its use ------------------------------------------------------------------


@dataclass
class GuideCheck:
    """What following the guide's use found, in mm."""

    bone_clear_mm: float  # the least room between guide and bone, seated
    lift_off_mm: float  # the deepest it runs into bone being lifted off its face: 0 is clean
    blade_clear_mm: float  # the least room round a blade pressed to any slot's kept wall
    uncut_share: float  # of the bone in any cut's plane, the share the blade cannot reach
    kerf_into_piece_mm: float  # how far any slot lets the saw into a kept piece
    rib_mm: float  # the thinnest plastic between two slots side by side
    screw_margin_mm: float  # the least bone of its own piece round where a screw goes in
    unscrewed: list[int] = field(default_factory=list)
    #: The graft's joints, and how many of them have one window for both cuts.
    joints: int = 0
    windows: int = 0
    #: The blade it was checked with and its slots' width.
    blade_mm: float = BLADE_MM
    slot_mm: float = SLOT_MM
    kind: str = "in_situ"
    #: The plate's holes drilled through it: how many; the least bone of its own
    #: piece round any drill's whole path; the least room round a drill in its
    #: bore (positive: the bore is open all the way); the deepest any drill must
    #: go from its sleeve's top to come out of the far cortex.
    drills: int = 0
    drill_margin_mm: float = float("inf")
    drill_clear_mm: float = float("inf")
    drill_depth_mm: float = 0.0
    skipped_drills: list = field(default_factory=list)
    held_by_drills: list[int] = field(default_factory=list)
    #: How far it was made to stand off the bone, mm; in a cage, each piece's pins.
    gap_mm: float = GAP_MM
    pins: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return (
            self.bone_clear_mm >= self.gap_mm - 0.05
            and self.lift_off_mm <= 0.05
            and self.blade_clear_mm > 0.0
            and self.uncut_share <= 0.001
            and self.kerf_into_piece_mm <= 0.05
            and self.rib_mm >= RIB_MM - 1e-6
            and self.screw_margin_mm >= 1.0
            and not self.unscrewed
            and (self.drills == 0 or (self.drill_margin_mm >= 1.0 and self.drill_clear_mm > 0.0))
            and (self.kind != "cage" or self.joints > 0)
        )

    def lines(self) -> list[str]:
        play = self.slot_mm - self.blade_mm
        purpose = {
            "harvest": "It makes the graft's two end cuts and drills the plate's holes; the joints are cut in the cage.",
            "cage": "The graft, lifted out, lies in it pinned through the plate's drilled holes; it guides the "
                    "joints' cuts.",
        }.get(self.kind, "It makes every cut of the graft in the leg.")
        seated = f"Seated, it stands {self.bone_clear_mm:.2f} mm off the bone at its closest"
        out = [
            purpose,
            seated + (", room for the muscle cuff." if self.kind == "cage" else "."),
            "It lifts straight off its face." if self.lift_off_mm <= 0.05 else
            f"Lifting it off its face it would catch the bone by {self.lift_off_mm:.2f} mm.",
            f"A {self.blade_mm:.2f} mm blade runs freely down every {self.slot_mm:.2f} mm slot, with "
            f"{play:.2f} mm of play." if self.blade_clear_mm > 0.0 else
            f"A {self.blade_mm:.2f} mm blade catches on the guide in a slot.",
            "Every cut's slot reaches across the whole bone." if self.uncut_share <= 0.001 else
            f"{self.uncut_share:.1%} of a cut's bone is out of the blade's reach.",
            "No slot lets the saw into a piece that is kept." if self.kerf_into_piece_mm <= 0.05 else
            f"A slot lets the saw {self.kerf_into_piece_mm:.2f} mm into a kept piece.",
            self._joint_line(),
        ]
        if self.kind == "cage":
            out.extend(self._pin_lines())
        elif self.unscrewed:
            out.append("Piece " + ", ".join(str(i) for i in self.unscrewed) + " is too short for a screw clear of its slots.")
        elif self.screw_margin_mm < float("inf"):
            out.append(f"Each screw goes into its own piece, {self.screw_margin_mm:.1f} mm or more from its cuts.")
        if self.held_by_drills:
            out.append(
                "Piece " + ", ".join(str(i) for i in self.held_by_drills)
                + " has no room for a screw: leave the drill bits in its plate holes while it is cut."
            )
        out.extend(self._drill_lines())
        return out

    def _pin_lines(self) -> list[str]:
        out = []
        held = [n for n, count in sorted(self.pins.items()) if count >= CAGE_PINS]
        if held:
            out.append(
                "Piece " + ", ".join(map(str, held)) + f" {'is' if len(held) == 1 else 'are'} held by "
                f"{CAGE_PINS} or more pins: drill bits or k-wires of the drill's size, through the cage's "
                "sleeves into the holes drilled at harvest."
            )
        few = [n for n, count in sorted(self.pins.items()) if count < CAGE_PINS]
        for n in few:
            screwed = n not in self.unscrewed
            out.append(
                f"Piece {n} has {self.pins[n]} pin{'' if self.pins[n] == 1 else 's'}: "
                + ("a screw holds it too." if screwed else "hold it in the cage with bone forceps while it is cut.")
            )
        return out

    def _drill_lines(self) -> list[str]:
        out = []
        if self.kind == "cage":
            for hole, reason in self.skipped_drills:
                out.append(f"Plate hole {hole} is not pinned in the cage: it {reason}.")
            return out
        if self.drills:
            out.append(
                f"{self.drills} of the plate's holes are drilled through it, each in its own piece, "
                f"{self.drill_margin_mm:.1f} mm or more from its cuts; the deepest goes "
                f"{self.drill_depth_mm:.0f} mm from its sleeve's top."
                if self.drill_clear_mm > 0.0 else
                f"{self.drills} of the plate's holes are drilled through it, but a bore is blocked."
            )
        for hole, reason in self.skipped_drills:
            out.append(f"Plate hole {hole} is not drilled through it: it {reason}.")
        return out

    def _joint_line(self) -> str:
        if self.joints == 0:
            return "One piece: no joint to cut."
        if self.kind == "harvest":
            return f"The {self.joints} joint{'s are' if self.joints != 1 else ' is'} left for the cage."
        if self.windows == self.joints:
            return "Each joint has one window, its two walls guiding its two cuts."
        line = f"The thinnest plastic between two slots is {self.rib_mm:.1f} mm."
        if self.windows:
            line += f" {self.windows} of the {self.joints} joints have one window for both cuts."
        return line


def _in_piece_depth(piece, points: np.ndarray) -> np.ndarray:
    """How deep each point is inside ``piece``'s stretch, between its two cuts: >0 inside."""
    d1 = -((points - piece.distal_face.point) @ piece.distal_face.normal)
    d2 = -((points - piece.proximal_face.point) @ piece.proximal_face.normal)
    return np.minimum(d1, d2)


def check_guide(
    guide: FibulaGuide, plan, bone: Grid, solid: np.ndarray | None = None, printed_clear_mm: float | None = None
) -> GuideCheck:
    """Seat the guide, lift it off, run a blade down every slot, and drive every
    screw, on the bone as the scan has it. ``solid`` is the guide's field on the
    grid of ``bone``, if it has been worked out already. ``printed_clear_mm`` is
    how far the printed guide's surface stands from the bone's, measured on the
    two meshes; without it, the grid's own figure is used."""
    step = bone.step
    if solid is None:
        solid = guide_field_on(guide, bone)
    inside = solid.ravel() < 0.0
    distance = bone.values.ravel()
    clear = float(distance[inside].min()) if inside.any() else float("inf")
    if printed_clear_mm is not None:
        clear = float(printed_clear_mm)
    # Lift it off: every bit of it near the bone moved straight out along its face.
    near = inside & (distance < guide.gap_mm + 2.0)
    points = _grid_points_where(bone, near)
    worst = 0.0
    for t in np.arange(step, 6.0 + 1e-9, step):
        worst = max(worst, float(-bone.sample(points + t * guide.side).min()))
    # The blades, pressed to each slot's kept wall, through the guide and the bone.
    blade_clear = float("inf")
    uncut = 0.0
    bone_in = _grid_points_where(bone, distance < 0.0)
    blade = guide.blade_mm
    for cut in guide.cuts:
        n = np.array([0.05, 0.5 * blade, blade - 0.05])
        y = np.linspace(-cut.half_span + 0.1, cut.half_span - 0.1, int(2.0 * cut.half_span / 0.25) + 1)
        t = np.arange(-cut.top, cut.top + 2.0, 0.25)
        nn, yy, tt = np.meshgrid(n, y, t, indexing="ij")
        samples = (
            cut.point
            + nn.reshape(-1, 1) * cut.normal
            + (yy.reshape(-1, 1) + cut.centre) * cut.across
            + tt.reshape(-1, 1) * cut.travel
        )
        blade_clear = min(blade_clear, float(guide.field(samples, bone.sample(samples)).min()))
        # The bone in the cut's plane, and how much of it the slot's length covers.
        local_n, local_y, _ = cut.local(bone_in)
        in_plane = (local_n >= 0.0) & (local_n <= blade)
        if in_plane.any():
            uncut = max(uncut, float(np.mean(np.abs(local_y[in_plane]) > cut.half_span)))
    # The saw anywhere in a slot or a window: does it reach into a kept piece?
    into = 0.0
    for opening in guide.openings:
        cutting = bone_in[opening.field(bone_in) < 0.0]
        for piece in plan.pieces:
            depth = _in_piece_depth(piece, cutting)
            if len(depth):
                into = max(into, float(depth.max()))
    # The screws: each driven from the guide into the bone, as deep as a
    # monocortical screw goes; how far its path stays inside its own piece.
    margin = float("inf")
    by_number = {p.number: p for p in plan.pieces}
    for screw in guide.screws:
        out = np.arange(25.0, -25.0, -0.1)  # from beyond the guide, inwards
        line = screw.point + np.outer(out, screw.direction)
        d = bone.sample(line)
        entering = np.flatnonzero((d[:-1] >= 0.0) & (d[1:] < 0.0))
        if not len(entering):
            margin = -1.0
            continue
        entry = out[entering[0] + 1]
        path = screw.point + np.outer(np.arange(entry, entry - SCREW_DEPTH_MM - 1e-9, -0.25), screw.direction)
        margin = min(margin, float(_in_piece_depth(by_number[screw.piece], path).min()))
    drill_margin, drill_clear, drill_depth = _check_drills(guide, plan, bone)
    return GuideCheck(
        bone_clear_mm=clear,
        lift_off_mm=worst,
        blade_clear_mm=blade_clear,
        uncut_share=uncut,
        kerf_into_piece_mm=into,
        rib_mm=guide.rib_mm,
        screw_margin_mm=margin,
        unscrewed=list(guide.unscrewed),
        joints=len(plan.pieces) - 1,
        windows=sum(1 for o in guide.openings if o.is_window),
        blade_mm=guide.blade_mm,
        slot_mm=guide.slot_mm,
        kind=guide.kind,
        drills=len(guide.drills),
        drill_margin_mm=drill_margin,
        drill_clear_mm=drill_clear,
        drill_depth_mm=drill_depth,
        skipped_drills=list(guide.skipped_drills),
        held_by_drills=list(guide.held_by_drills),
        gap_mm=guide.gap_mm,
        pins=dict(guide.pins),
    )


def _ring(direction: np.ndarray, radius: float, count: int = 12) -> np.ndarray:
    """Points round ``direction``, ``radius`` from it: (count, 3) offsets."""
    a = _square_to(direction)
    b = np.cross(direction, a)
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    return radius * (np.outer(np.cos(angles), a) + np.outer(np.sin(angles), b))


def _check_drills(guide: FibulaGuide, plan, bone: Grid) -> tuple[float, float, float]:
    """Drive a drill down every sleeve, on the bone as the scan has it: the least
    bone of its own piece round any drill's path from where it goes in to where
    it comes out, the least room round it in its bore, and the deepest it goes
    from its sleeve's top to 1 mm past the far cortex."""
    margin, clear, depth = float("inf"), float("inf"), 0.0
    by_number = {p.number: p for p in plan.pieces}
    for drill in guide.drills:
        t = np.arange(drill.top + 2.0, drill.exit - 15.0, -0.1)  # from beyond the guide, inwards
        line = drill.point + np.outer(t, drill.direction)
        inside = bone.sample(line) < 0.0
        if not inside.any():
            margin = min(margin, -1.0)
            continue
        entry, exit_ = float(t[np.flatnonzero(inside)[0]]), float(t[np.flatnonzero(inside)[-1]])
        ring = _ring(drill.direction, 0.5 * drill.diameter)
        path = np.arange(exit_, entry + 1e-9, 0.25)
        samples = (drill.point + np.outer(path, drill.direction))[:, None, :] + ring[None, :, :]
        margin = min(margin, float(_in_piece_depth(by_number[drill.piece], samples.reshape(-1, 3)).min()))
        way = np.arange(entry + guide.gap_mm, drill.top + 1e-9, 0.25)
        samples = ((drill.point + np.outer(way, drill.direction))[:, None, :] + ring[None, :, :]).reshape(-1, 3)
        clear = min(clear, float(guide.field(samples, bone.sample(samples)).min()))
        depth = max(depth, drill.top - exit_ + 1.0)
    return margin, clear, depth


#: A plate's hole lands on a piece when the piece's bone lies within this of its
#: centre, along its axis, mm.
DRILL_REACH_MM = 4.0


def plate_drills(plan, bone_points: np.ndarray, hole_centres, hole_axes, drill_mm: float):
    """The bent plate's screw holes that land on the graft, as drills in the leg.

    ``hole_centres`` and ``hole_axes`` are the plate's in the jaw, each axis out
    of the bone. Each hole is carried into the leg with each piece in turn, and
    goes with the one whose bone lies under it and holds the drill's whole path
    deepest, from the near cortex out of the far one: the bone the drill meets
    along its line, whichever piece it belongs to, so a hole that would come out
    through a cut face is seen to. Returns the drills, and ``(hole, reason)`` for
    holes that land on a piece too near one of its cuts to be drilled; holes over
    the jaw's own bone are neither.
    """
    bone_points = np.asarray(bone_points, dtype=float)
    drills, refused = [], []
    ring = None
    for index, (centre, out) in enumerate(zip(np.asarray(hole_centres, float), np.asarray(hole_axes, float))):
        best = None
        for piece in plan.pieces:
            back = piece.to_jaw.inverse()
            c = back.rotation @ centre + back.translation
            a = _unit(back.rotation @ out)
            rel = bone_points - c
            t = rel @ a
            near = (t < 2.0) & (t > -60.0)
            near &= np.linalg.norm(rel - np.outer(t, a), axis=1) < 1.0
            if near.sum() < 2:
                continue
            near_points = bone_points[near]
            own = _in_piece_depth(piece, near_points) > -1.0
            if own.sum() < 2 or float(t[near][own].max()) < -DRILL_REACH_MM:
                continue
            # The drill goes through all the bone on its line, the piece's or not.
            ts = t[near]
            entry, exit_ = float(ts.max()), float(ts.min())
            ring = _ring(a, 0.5 * drill_mm)
            path = c + np.outer(np.arange(exit_, entry + 1e-9, 0.25), a)
            samples = (path[:, None, :] + ring[None, :, :]).reshape(-1, 3)
            margin = float(_in_piece_depth(piece, samples).min())
            if best is None or margin > best[0]:
                best = (margin, piece, c, a, entry, exit_)
        if best is None:
            continue
        margin, piece, c, a, entry, exit_ = best
        if margin < DRILL_BONE_MM:
            refused.append(
                (index + 1, f"would come out through a cut of piece {piece.number}" if margin < 0.0
                 else f"lies {margin:.1f} mm from a cut of piece {piece.number}")
            )
            continue
        drills.append(Drill(c, a, piece.number, index + 1, float(drill_mm), entry, exit_))
    return drills, refused


def _grid_points_where(grid: Grid, mask: np.ndarray) -> np.ndarray:
    index = np.flatnonzero(mask)
    nx, ny, _ = grid.shape_xyz
    i = index % nx
    j = (index // nx) % ny
    k = index // (nx * ny)
    return grid.origin + np.column_stack([i, j, k]) * grid.step


def guide_field_on(guide: FibulaGuide, bone: Grid) -> np.ndarray:
    """The guide's field over the whole of ``bone``'s grid, (nz, ny, nx)."""
    nx, ny, nz = bone.shape_xyz
    out = np.empty((nz, ny, nx), dtype=np.float32)
    slab = max(1, 600_000 // (nx * ny))
    for k in range(0, nz, slab):
        last = min(nz, k + slab)
        points = bone.points(k, last)
        out[k:last] = guide.field(points, bone.values[k:last].reshape(-1)).reshape(last - k, ny, nx)
    return out
