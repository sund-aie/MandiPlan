"""A printable guide for the jaw's own cuts, made with the plate's holes.

What it is for. The fibula's pieces are planned to fill the gap between the
jaw's two cuts, and the fibula guide cuts them to those lengths. This guide
cuts the jaw where the plan put its cuts, so the gap is the one the pieces were
made for. Before either cut, it also drills the bent plate's holes in the two
ends of the jaw that stay. Put back in those holes, the plate holds the jaw's
ends where they were, with the pieces between them. The jaw's guide and the
graft's are made "with respect to each other" (Brouwer de Koning 2021).

The saw. Each cut has a slot as wide as its blade's cut plus some play. The
slot's wall on the side of the jaw that stays lies on the planned cut. The
kerf is therefore taken from the bone removed, and the kept end is cut where
the plan has it. The planner infers this; no paper says where its kerf falls.
The removed bone's cut face then lies one kerf nearer the lesion. The report
says so, so the cut can be planned at the margin plus the kerf.

The slot runs the jaw's whole height, from under the lower border to above the
top of the bone. Brouwer de Koning's posterior cuts were sawn freehand above a
slot that stopped short. The slot is open at the top, clear of the other jaw's
teeth. Its walls are ``WALL_MM`` thick and stand ``JAW_TOWER_MM`` over the
shell. That is some 13 mm of guide, where 15 mm held a blade to a degree or so
(Kwan 2023). The walls also wrap under the lower border, so there the blade is
held over the bone's whole depth.

The body. A shell stands ``GAP_MM`` off the bone and is ``BASE_MM`` thick, on
the jaw's outer face (BRP's 0.3 mm off; 3 mm shells are in use). It runs from
under the lower border up to ``SHELL_HEIGHT_MM`` above it, or higher if the
plate's highest hole needs it, and stays short of the top of the bone. Along
each kept end of the jaw it runs as far as that end's plate holes and screws
need. Under the lower border it stands ``LIP_GAP_MM`` off, because rigid guides
have been found sitting off the inferior cortex (McKay 2026). It lifts
straight off outwards, the way it went on: no part of it lies behind the bone
seen from that way.

One piece or two. Joined over the bone taken out, the two cuts' guides go on
together, as the plan has them. In cadavers that put them 0.7 mm from plan
against 2.1 mm for separate pieces (Weijs 2025). The join is either a bar
standing ``BRIDGE_CLEAR_MM`` off that bone, so nothing presses on it, or the
shell seated on it. Or the guide is made as two pieces, each with a short seat
beyond its slot. A resection with one cut has one piece.

The plate's holes. In each kept end, up to ``DRILLS_PER_END`` of the bent
plate's holes are drilled before any cut. They are the holes the plan puts
screws in, nearest the cut first. Each is drilled through a sleeve coaxial
with its hole, as the fibula guide drills the plate's holes in the graft, so
the plate goes on by holes the plan made.

Screws. ``SCREWS_PER_END`` monocortical 2.0 mm screws, in 2.2 mm holes, hold it
to each kept end (DePuy's flanged guides take these; four screws a guide are
in use: Weijs 2016). They sit off the plate's footprint (Asensio-Salazar 2024),
as near the lower border as there is room: under the plate if it leaves room,
else over it, where the shell is raised in a strip to take them. A kept end
with no room for one is held by drill bits left in its plate holes. The app
does not trace the mandibular canal, the mental foramen or the roots, and says
so: every screw and drill is to be checked on the scan.

Finding its place. A guide that can slide on the jaw before its screws go in
moves its cuts with it. Each kept end's seat is pressed into the bone at its
middle, along the bone's mean normal there (onto the face and up under the
border); every rigid motion that carries none of those points off its seat is
tried, and the check says how far the loosest carries any point of a cut's
face along the arch before the seat meets bone: the bone smoothed 0.6 mm,
since the guide copies the scan's voxel steps but cannot find its place on
them. A jaw the same all along its arch holds it nowhere, and the check says
so. One piece moves both cuts together, so the gap keeps its length and
angles; two pieces each find their place alone, and their errors add in it.

Everything here is in the jaw's own millimetres. No Qt or VTK: the guide is a
signed field (negative inside), contoured in ``render/jaw_guide_mesh.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .bending_guide import DIGIT_HEIGHT_MM, digit_parts
from .fibula_guide import (
    BASE_MM,
    DRILL_BONE_MM,
    DRILL_SLOT_WALL_MM,
    GAP_MM,
    SCREW_CLEAR_MM,
    SCREW_HOLE_MM,
    SLOT_REACH_MM,
    WALL_MM,
    Drill,
    Grid,
    TopMap,
    _grid_points_where,
    _ring,
    _unit,
    _word,
)
from .resection import CutPlane, curve_crossings

#: The slot's walls stand this far over the shell, mm.
JAW_TOWER_MM = 10.0
#: Under the lower border the shell stands this far off the bone, mm.
LIP_GAP_MM = 0.6
#: The lip: below this height over the lower border the shell may run round under it, mm.
LIP_MM = 1.0
#: The shell's height over the lower border, at least, mm.
SHELL_HEIGHT_MM = 14.0
#: Its top edge stays this far below the top of the bone, mm.
CREST_CLEAR_MM = 3.0
#: The jaw's faces are read this high over its lower border, mm: the body,
#: below the ramus and the coronoid that rise from it at the back.
BODY_MM = 22.0
#: A piece of a section counts as bone of the jaw if it has this share of the
#: largest piece's points; a station's lower border further than OUTLIER_MM
#: from its neighbours' is looked for again near theirs.
BODY_PIECE = 0.15
OUTLIER_MM = 6.0
#: How far along each kept end of the jaw it runs, mm: at least, at most.
STUMP_MIN_MM = 12.0
STUMP_MAX_MM = 40.0
#: Nor past where the arch curve turns up into the ramus: its up there is this
#: far from the cut's, degrees.
STUMP_TURN_DEG = 35.0
#: It runs on past the last sleeve or screw this far, mm.
END_MM = 3.0
#: A bar over the bone taken out: how far it stands off that bone, how thick it
#: is, how high it reaches over the lower border, mm.
BRIDGE_CLEAR_MM = 3.0
BAR_MM = 4.0
BAR_HEIGHT_MM = 10.0
#: A piece of its own seats this far on the bone taken out, beyond its slot's wall, mm.
FLANGE_MM = 6.0
#: The plate's holes drilled through it in each kept end, nearest the cut first.
DRILLS_PER_END = 3
#: Screws holding it to each kept end; how deep, monocortical; bone kept round
#: their path from the cut; how far apart, mm.
SCREWS_PER_END = 2
SCREW_DEPTH_MM = 5.0
SCREW_BONE_MM = 2.0
SCREW_APART_MM = 8.0
#: A screw's hole keeps this far outside the plate's footprint, mm.
PLATE_CLEAR_MM = 1.0
#: Plastic round a screw's hole where the shell is raised to take it, mm.
TAB_RIM_MM = 2.5
#: Bone this far along the arch from a cut is its section, mm.
CUT_REACH_MM = 15.0
#: The arch is read in stations this far apart; its coordinates kept on a grid this fine, mm.
STATION_MM = 1.0
COORD_MM = 1.0
#: Bone further than this from the arch curve is not the jaw at that station, mm.
#: The curve may run through the teeth, the lower border 35 mm under it.
FAR_MM = 60.0
#: A point is of a station only within this of its section, mm: room for the
#: guide's walls, and no more, so the far side of the arch is not taken for it.
SECTION_REACH_MM = 16.0
#: A sleeve holds its drill with at least this share of its wall whole. The
#: planner, which sees only what lifting the guide off cuts away, asks
#: SLEEVE_PLAN_MARGIN more, for the rest; once the guide is fitted to the grid
#: it is made on, a sleeve that grid would not hold so is dropped.
SLEEVE_WHOLE = 0.9
SLEEVE_PLAN_MARGIN = 0.04
CATCHES = "leans so that its sleeve would catch on the bone as the guide comes off"
#: How the two cuts' guides are held together.
JOINS = ("bar", "seated", "apart")
#: Pressed on, a guide that can still carry a cut's face more than this along
#: the arch before it meets bone does not find its own place, mm. Slot guides
#: have put the gap within 0.37 mm (one SD) of plan (El-Mahallawy 2024).
PLAY_MM = 0.5
#: The most play looked for, mm.
PLAY_CAP_MM = 8.0
#: The bone is smoothed this much for it, mm: a guide finds no place on the
#: scan's voxel steps, though it copies them.
PLAY_SMOOTH_MM = 0.6


# -- the jaw along its arch ---------------------------------------------------------


@dataclass(eq=False)
class Profile:
    """The jaw at stations along the arch curve: the frame there, and where its
    section's lower border, top, outer and inner faces are, along the frame's up
    and out from the station. ``valid`` marks the stations whose section was read."""

    s: np.ndarray
    points: np.ndarray
    tangents: np.ndarray
    ups: np.ndarray
    outs: np.ndarray  # out of the jaw: away from the arch's middle
    border: np.ndarray
    top: np.ndarray
    outer: np.ndarray
    inner: np.ndarray
    valid: np.ndarray

    def index(self, s) -> np.ndarray:
        return np.clip(np.rint((np.asarray(s, dtype=float) - self.s[0]) / STATION_MM).astype(int), 0, len(self.s) - 1)

    def nearest(self, points: np.ndarray) -> np.ndarray:
        """The index of the station nearest each point."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        out = np.empty(len(points), dtype=int)
        chunk = max(1, 4_000_000 // max(len(self.s), 1))
        for k in range(0, len(points), chunk):
            part = points[k : k + chunk]
            d2 = ((part[:, None, :] - self.points[None, :, :]) ** 2).sum(axis=2)
            out[k : k + chunk] = np.argmin(d2, axis=1)
        return out

    def along(self, points: np.ndarray) -> np.ndarray:
        """Arc position of each point: its nearest station's, carried along the tangent."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        i = self.nearest(points)
        return self.s[i] + np.einsum("ij,ij->i", points - self.points[i], self.tangents[i])


def _dilate(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask, 1)
    out = np.zeros_like(mask)
    for di in (0, 1, 2):
        for dj in (0, 1, 2):
            out |= padded[di : di + mask.shape[0], dj : dj + mask.shape[1]]
    return out


def _label(mask: np.ndarray) -> np.ndarray:
    """The connected pieces of a 2D mask, numbered from 1; 0 off it."""
    import SimpleITK as sitk

    image = sitk.GetImageFromArray(np.ascontiguousarray(mask, dtype=np.uint8))
    return sitk.GetArrayFromImage(sitk.ConnectedComponent(image, True))


def _body_of(y: np.ndarray, t: np.ndarray, near: float | None = None, cell: float = 0.5) -> np.ndarray:
    """Which points of a section, at heights ``y`` and ``t`` out in its plane, are
    of the jaw's body: of the pieces of bone of any size there, the lowest, or
    with ``near`` the one whose bottom is nearest that height; with the bits of
    its cortex the threshold broke off it. Teeth over it (a scan this coarse may
    show them apart from it), the ramus and the coronoid rising from it, and
    specks are left out."""
    keep = np.zeros(len(y), dtype=bool)
    if not len(y):
        return keep
    iy = np.floor((y - y.min()) / cell).astype(int) + 1
    it = np.floor((t - t.min()) / cell).astype(int) + 1
    occupied = np.zeros((iy.max() + 2, it.max() + 2), dtype=bool)
    occupied[iy, it] = True
    piece = _label(_dilate(occupied))[iy, it]  # the gaps between the grid's points closed
    sizes = np.bincount(piece)
    sizes[0] = 0
    big = np.flatnonzero(sizes >= max(8, BODY_PIECE * sizes.max()))
    if not len(big):
        return keep
    bottoms = np.array([y[piece == k].min() for k in big])
    k = big[np.argmin(bottoms if near is None else np.abs(bottoms - near))]
    body = piece == k
    m = 1.0
    return body | ((y >= y[body].min() - m) & (y <= y[body].max() + m)
                   & (t >= t[body].min() - m) & (t <= t[body].max() + m))


def _interp_frames(frames, s: np.ndarray):
    """Points and the frame on the arch curve at arc positions ``s``, by interpolation."""
    s = np.clip(np.asarray(s, dtype=float), float(frames.s[0]), float(frames.s[-1]))
    points = np.column_stack([np.interp(s, frames.s, frames.points[:, k]) for k in range(3)])
    tangents = np.column_stack([np.interp(s, frames.s, frames.tangents[:, k]) for k in range(3)])
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    if frames.ups is not None:
        ups = np.column_stack([np.interp(s, frames.s, frames.ups[:, k]) for k in range(3)])
    else:
        ups = np.tile(np.array([0.0, 0.0, 1.0]), (len(s), 1))
    ups -= np.einsum("ij,ij->i", ups, tangents)[:, None] * tangents
    ups /= np.maximum(np.linalg.norm(ups, axis=1, keepdims=True), 1e-12)
    return s, points, tangents, ups


def jaw_profile(frames, s_range: tuple[float, float], bone_points: np.ndarray) -> Profile:
    """The jaw's sections over ``s_range`` of the arch curve, from points of its surface."""
    s0, s1 = sorted(float(v) for v in s_range)
    s0, s1 = max(s0, float(frames.s[0])), min(s1, float(frames.s[-1]))
    s = np.arange(s0, s1 + 1e-9, STATION_MM)
    if len(s) < 3:
        raise ValueError("The arch curve does not run far enough round the cuts.")
    s, points, tangents, ups = _interp_frames(frames, s)
    outs = np.cross(tangents, ups)
    middle = np.asarray(frames.points, dtype=float).mean(axis=0)
    # Away from the arch's middle, and one way all along.
    if float(((points - middle) * outs).sum(axis=1).mean()) < 0.0:
        outs = -outs
    profile = Profile(s, points, tangents, ups, outs, *(np.zeros(len(s)) for _ in range(4)), np.zeros(len(s), bool))
    bone_points = np.asarray(bone_points, dtype=float).reshape(-1, 3)
    nearest = profile.nearest(bone_points)
    rel = bone_points - points[nearest]
    h = np.einsum("ij,ij->i", rel, ups[nearest])
    b = np.einsum("ij,ij->i", rel, outs[nearest])
    near = np.flatnonzero(np.linalg.norm(rel, axis=1) < FAR_MM)
    # Each station's own section: the jaw's body there.
    order = near[np.argsort(nearest[near], kind="stable")]
    stations, starts = np.unique(nearest[order], return_index=True)
    bounds = list(starts) + [len(order)]
    for name in ("border", "top", "inner", "outer"):
        setattr(profile, name, np.full(len(s), np.nan))
    slabs = {int(i): order[a:z] for i, a, z in zip(stations, bounds[:-1], bounds[1:]) if z - a >= 8}

    def measure(i: int, near: float | None = None) -> bool:
        mine = slabs[i]
        body = mine[_body_of(h[mine], b[mine], near)]
        if len(body) < 8:
            return False
        border = h[body].min()
        profile.border[i], profile.top[i] = border, h[body].max()
        # Its faces from the body alone, not the ramus flaring out above it.
        low = body[h[body] <= border + BODY_MM]
        profile.inner[i], profile.outer[i] = b[low].min(), b[low].max()
        profile.valid[i] = True
        return True

    for i in slabs:
        measure(i)
    # Where the lowest piece is not the body (a lesion has eaten it, a fragment
    # hangs under it), the piece nearest its neighbours' lower border, or none.
    good = np.flatnonzero(profile.valid)
    if len(good) >= 5:
        borders = profile.border[good].copy()
        median = np.array([np.median(borders[max(0, k - 6) : k + 7]) for k in range(len(good))])
        for k in np.flatnonzero(np.abs(borders - median) > OUTLIER_MM):
            i = int(good[k])
            profile.valid[i] = False
            if measure(i, float(median[k])) and abs(profile.border[i] - median[k]) > OUTLIER_MM:
                profile.valid[i] = False
    if not profile.valid.any():
        raise ValueError("No bone is found along the arch curve round the cuts.")
    # Stations with no section take their nearest neighbour's.
    good = np.flatnonzero(profile.valid)
    for name in ("border", "top", "inner", "outer"):
        values = getattr(profile, name)
        setattr(profile, name, np.interp(s, s[good], values[good]))
    return profile


@dataclass(eq=False)
class ArchCoordinates:
    """Each point's place on the arch, kept on a grid: arc position, height
    along the station's up, and how far out along its out."""

    origin: np.ndarray
    step: float
    values: np.ndarray  # (3, nz, ny, nx)

    def at(self, points: np.ndarray):
        """Arc position, height and how far out at each point; points outside the
        grid are far off the arch, as points far from every station are."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        _, nz, ny, nx = self.values.shape
        f = (points - self.origin) / self.step
        top = np.array([nx - 1.0, ny - 1.0, nz - 1.0])
        outside = np.any((f < 0.0) | (f > top), axis=1)
        f = np.clip(f, 0.0, top - 1e-6)
        i = np.floor(f).astype(int)
        t = f - i
        out = np.zeros((3, len(points)))
        for dz in (0, 1):
            for dy in (0, 1):
                for dx in (0, 1):
                    w = (
                        (t[:, 0] if dx else 1.0 - t[:, 0])
                        * (t[:, 1] if dy else 1.0 - t[:, 1])
                        * (t[:, 2] if dz else 1.0 - t[:, 2])
                    )
                    out += w * self.values[:, i[:, 2] + dz, i[:, 1] + dy, i[:, 0] + dx]
        out[0, outside], out[1, outside], out[2, outside] = 1.0e4, 1.0e4, -1.0e4
        return out[0], out[1], out[2]


def arch_coordinates(profile: Profile, lo, hi, step: float = COORD_MM) -> ArchCoordinates:
    """Arc position, height and how far out, for every point of the box ``lo``..``hi``.
    Points far from every station get positions far off the arch, so nothing of
    the guide is put there."""
    lo = np.asarray(lo, dtype=float) - step
    hi = np.asarray(hi, dtype=float) + step
    nx, ny, nz = (np.ceil((hi - lo) / step).astype(int) + 1).tolist()
    x = lo[0] + np.arange(nx) * step
    y = lo[1] + np.arange(ny) * step
    z = lo[2] + np.arange(nz) * step
    zz, yy, xx = np.meshgrid(z, y, x, indexing="ij")
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    i = profile.nearest(points)
    rel = points - profile.points[i]
    s = profile.s[i] + np.einsum("ij,ij->i", rel, profile.tangents[i])
    h = np.einsum("ij,ij->i", rel, profile.ups[i])
    b = np.einsum("ij,ij->i", rel, profile.outs[i])
    m = SECTION_REACH_MM
    far = (
        (np.linalg.norm(rel, axis=1) > FAR_MM)
        | (h < profile.border[i] - m) | (h > profile.top[i] + m)
        | (b < profile.inner[i] - m) | (b > profile.outer[i] + m)
    )
    s[far], h[far], b[far] = 1.0e4, 1.0e4, -1.0e4
    values = np.stack([v.reshape(nz, ny, nx) for v in (s, h, b)]).astype(np.float32)
    return ArchCoordinates(lo, float(step), values)


# -- the guide ------------------------------------------------------------------------


@dataclass(eq=False)
class JawCut:
    """One of the jaw's cuts, and where its slot runs through the guide."""

    number: int  # 1, 2 along the arch
    point: np.ndarray  # on the cut, in the middle of the bone's section there
    normal: np.ndarray  # into the bone taken out
    up: np.ndarray  # in its plane, towards the top of the bone
    out: np.ndarray  # in its plane, out of the jaw's outer face
    low: float  # the slot's lower end along ``up``: under the lower border
    high: float  # where its walls stop: over the top of the bone
    outer: float  # the bone's outer face, along ``out``: its furthest
    inner: float  # the bone's inner face, along ``out``: its furthest in
    top: float  # how far out its walls stand, along ``out``
    slot_mm: float
    s: float  # where it crosses the arch curve
    side: float  # +1 or -1: the way along the arch it removes
    #: How far along its kept end the guide runs, mm.
    stump: float = STUMP_MIN_MM

    def local(self, points: np.ndarray):
        rel = points - self.point
        return rel @ self.normal, rel @ self.up, rel @ self.out

    def slot(self, points: np.ndarray) -> np.ndarray:
        """The saw's way through: open at the top, closed under the lower border."""
        n, y, _ = self.local(points)
        return np.maximum.reduce((-n, n - self.slot_mm, self.low - y))

    def near_slot(self, points: np.ndarray, above: float = 30.0) -> np.ndarray:
        """Points where its slot is cut: by the cut, from under the lower border to
        ``above`` over its walls, and from behind the bone to past its walls' tops.
        The plane runs on across the arch; the slot does not."""
        n, y, t = self.local(points)
        return ((n > -0.5) & (n < self.slot_mm + 0.5) & (y > self.low - WALL_MM - 1.0) & (y < self.high + above)
                & (t > self.inner - 6.0) & (t < self.top + 2.0))

    def tower(self, points: np.ndarray) -> np.ndarray:
        n, y, t = self.local(points)
        return np.maximum.reduce(
            (-WALL_MM - n, n - (self.slot_mm + WALL_MM), (self.low - WALL_MM) - y, y - self.high, -t, t - self.top)
        )

    def corners(self) -> np.ndarray:
        return np.array([
            self.point + n * self.normal + y * self.up + t * self.out
            for n in (-WALL_MM, self.slot_mm + WALL_MM)
            for y in (self.low - WALL_MM, self.high)
            for t in (0.0, self.top)
        ])

    def ball(self) -> tuple[np.ndarray, float]:
        corners = self.corners()
        centre = corners.mean(axis=0)
        return centre, float(np.linalg.norm(corners - centre, axis=1).max()) + 1.5

    def kept_depth(self, points: np.ndarray) -> np.ndarray:
        """How deep in the jaw's kept end each point is, from the cut: >0 kept."""
        return -((np.asarray(points, dtype=float) - self.point) @ self.normal)


@dataclass(eq=False)
class JawScrew:
    """A screw holding the guide to a kept end of the jaw."""

    point: np.ndarray  # where it goes into the bone
    direction: np.ndarray  # unit, out of the bone
    cut: int  # the cut whose kept end it is in
    above_border_mm: float
    from_cut_mm: float  # along the arch
    s_mm: float = 0.0  # where it is on the arch
    h_mm: float = 0.0  # its height along the station's up

    def hole(self, points: np.ndarray) -> np.ndarray:
        rel = points - self.point
        t = rel @ self.direction
        r = np.linalg.norm(rel - t[:, None] * self.direction, axis=1)
        return np.maximum.reduce((r - 0.5 * SCREW_HOLE_MM, t - 8.0, -t - SCREW_DEPTH_MM - 1.0))


@dataclass(eq=False)
class JawGuide:
    """One printed piece: one cut's guide, or both cuts' joined."""

    name: str
    cuts: list[JawCut]
    origin: np.ndarray
    lift: np.ndarray  # the way it comes off: out of the jaw
    axis: np.ndarray  # square to ``lift``, about the jaw's up
    across: np.ndarray  # axis x lift
    profile: Profile
    band_top: np.ndarray  # over the profile's stations: the shell's top edge, along up
    join: str
    slot_mm: float
    blade_cut_mm: float
    blade_body_mm: float
    gap_mm: float = GAP_MM
    screws: list[JawScrew] = field(default_factory=list)
    drills: list[Drill] = field(default_factory=list)
    skipped_drills: list = field(default_factory=list)
    labels: list = field(default_factory=list)
    tops: TopMap | None = None
    coords: ArchCoordinates | None = None
    region: tuple[np.ndarray, np.ndarray] | None = None
    #: Points deep in the jaw's body under it: which piece of bone is the jaw.
    anchors: np.ndarray | None = None
    #: Balls (centre, radius) holding the bar, which may run further from the
    #: bone than the rest of it where a lesion has eaten the bone.
    bar_balls: list = field(default_factory=list)
    #: The planning grid's bone surface beyond its box: what may stand in its
    #: way out that a grid of its own box does not hold.
    far_points: np.ndarray | None = None
    #: Kept ends with no room for a screw off the plate and clear of its sleeves.
    unscrewed: list[int] = field(default_factory=list)

    @property
    def reach_mm(self) -> float:
        """How far from the bone any of its body reaches, towers and sleeves apart."""
        seated = max(self.gap_mm, LIP_GAP_MM) + BASE_MM
        if self.join == "bar" and len(self.cuts) == 2:
            return max(seated, self.gap_mm + BRIDGE_CLEAR_MM + BAR_MM)
        return seated

    def field(self, points: np.ndarray, bone: np.ndarray) -> np.ndarray:
        """The guide, negative inside, at ``points`` whose distance to the bone is ``bone``."""
        points = np.asarray(points, dtype=float)
        bone = np.asarray(bone, dtype=float)
        gap = self.gap_mm
        reach = self.reach_mm
        solid = np.maximum(bone - reach, gap - bone)
        near_tower = [np.linalg.norm(points - c, axis=1) < r for c, r in (cut.ball() for cut in self.cuts)]
        near_drill = [np.linalg.norm(points - c, axis=1) < r for c, r in (d.ball() for d in self.drills)]
        near_label = [np.linalg.norm(points - c, axis=1) < r for c, r, _ in self.labels]
        active = bone < reach + 1.0
        for near in near_tower + near_drill + near_label:
            active |= near
        for centre, radius in self.bar_balls:
            active |= np.linalg.norm(points - centre, axis=1) < radius
        if not active.any():
            return solid
        at, d = points[active], bone[active]
        s, h, b = self.coords.at(at)
        prof = self.profile
        border = np.interp(s, prof.s, prof.border)
        band = np.interp(s, prof.s, self.band_top)
        middle = np.interp(s, prof.s, 0.5 * (prof.outer + prof.inner))
        lip = h - (border + LIP_MM)
        inner = np.where(lip < 0.0, LIP_GAP_MM, gap)
        # On the jaw's outer half, or round under its lower border.
        side = np.minimum(middle - b, lip)
        seated = np.maximum.reduce((inner - d, d - (inner + BASE_MM), h - band, side))
        depths = [(at - cut.point) @ cut.normal for cut in self.cuts]
        ends = np.full(len(at), np.inf)
        for cut, depth in zip(self.cuts, depths):
            run = cut.side * (s - cut.s)
            ends = np.minimum(ends, np.maximum.reduce((depth, -cut.stump - run, run - CUT_REACH_MM)))
        part = np.maximum(seated, ends)
        # Each screw's strip of shell, from the lower border up past its hole.
        reach = 0.5 * SCREW_HOLE_MM + TAB_RIM_MM
        for screw in self.screws:
            near = np.abs(s - screw.s_mm) < reach + 1.0
            if near.any():
                tab = np.maximum.reduce((
                    inner[near] - d[near],
                    d[near] - (inner[near] + BASE_MM),
                    side[near],
                    np.abs(s[near] - screw.s_mm) - reach,
                    h[near] - (screw.h_mm + reach),
                ))
                part[near] = np.minimum(part[near], tab)
        if len(self.cuts) == 2:
            lo_s, hi_s = sorted((self.cuts[0].s, self.cuts[1].s))
            between = np.maximum.reduce((self.slot_mm - depths[0], self.slot_mm - depths[1], lo_s - s, s - hi_s))
            if self.join == "seated":
                part = np.minimum(part, np.maximum(seated, between))
            elif self.join == "bar":
                part = np.minimum(part, self._bar(s, h, b, d, between))
        else:
            cut, depth = self.cuts[0], depths[0]
            flange = np.maximum.reduce((
                self.slot_mm - depth,
                depth - (self.slot_mm + WALL_MM + FLANGE_MM),
                np.abs(s - cut.s) - (FLANGE_MM + CUT_REACH_MM),
            ))
            part = np.minimum(part, np.maximum(seated, flange))
        for cut, near in zip(self.cuts, near_tower):
            sub = near[active]
            if sub.any():
                part[sub] = np.minimum(part[sub], cut.tower(at[sub]))
        for drill, near in zip(self.drills, near_drill):
            sub = near[active]
            if sub.any():
                part[sub] = np.minimum(part[sub], drill.sleeve(at[sub]))
        for (_, _, parts), near in zip(self.labels, near_label):
            sub = near[active]
            if not sub.any():
                continue
            for glyph in parts:
                local = (at[sub] - glyph.centre) @ glyph.frame
                part[sub] = np.minimum(part[sub], glyph.field((local[:, 0], local[:, 1], local[:, 2])))
        # Nothing within its gap of the bone; nothing behind the bone seen from
        # the way it lifts off.
        part = np.maximum(part, inner - d)
        if self.tops is not None:
            rel = at - self.origin
            top = self.tops.at(rel @ self.axis, rel @ self.across)
            under = np.isfinite(top)
            x = rel @ self.lift
            part[under] = np.maximum(part[under], top[under] + gap - x[under])
        for cut in self.cuts:
            sub = cut.near_slot(at)
            if sub.any():
                part[sub] = np.maximum(part[sub], -cut.slot(at[sub]))
        for screw in self.screws:
            sub = np.linalg.norm(at - screw.point, axis=1) < 12.0
            if sub.any():
                part[sub] = np.maximum(part[sub], -screw.hole(at[sub]))
        for drill, near in zip(self.drills, near_drill):
            sub = near[active]
            if sub.any():
                part[sub] = np.maximum(part[sub], -drill.bore(at[sub]))
        solid[active] = part
        return solid

    def top_map(self, cloud: np.ndarray) -> TopMap:
        """How far out the bone ``cloud`` (points of its surface) reaches, seen the
        way it lifts off. Finely, and each cell raised to its neighbours' once:
        over a kept end that lies along the way out, every millimetre of rounding
        up stands the guide off by that times the slope."""
        return TopMap.of(cloud, self.origin, self.axis, self.lift, self.across, step=TOP_STEP_MM, fill=2, grow=1)

    def see(self, bone: Grid) -> None:
        """Carve it against ``bone``, the grid it is to be made and checked on: the
        bone of its own box as that grid has it (a grid's step decides which thin
        bone it holds), and the planning grid's beyond."""
        cloud = _surface_cloud(bone, surface_voxels(bone))
        if self.far_points is not None and len(self.far_points):
            cloud = np.vstack([cloud, self.far_points])
        self.tops = self.top_map(cloud)
        # A sleeve that this bone would now cut away, as the grid will make it, is
        # no longer drilled.
        kept = []
        for drill in self.drills:
            if self._whole_on(bone, drill) < SLEEVE_WHOLE:
                self.skipped_drills.append((drill.hole, CATCHES))
            else:
                kept.append(drill)
        self.drills = kept

    def _whole_on(self, bone: Grid, drill: Drill) -> float:
        """The share of a sleeve's wall the guide made on ``bone``'s grid keeps."""
        wall = _sleeve_wall(drill, self.gap_mm)
        first = np.floor((wall - bone.origin) / bone.step).astype(int).min(axis=0)
        last = np.floor((wall - bone.origin) / bone.step).astype(int).max(axis=0) + 1
        nx, ny, nz = (last - first + 1).tolist()
        k, j, i = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
        points = bone.origin + (first + np.column_stack([i.ravel(), j.ravel(), k.ravel()])) * bone.step
        here = Grid(bone.origin + first * bone.step, bone.step,
                    self.field(points, bone.sample(points)).reshape(nz, ny, nx))
        return float((here.sample(wall) < 0.0).mean())

    def sleeve_whole(self, drill: Drill) -> float:
        """The share of a sleeve's wall that lifting the guide off leaves whole."""
        rel = _sleeve_wall(drill, self.gap_mm) - self.origin
        top = self.tops.at(rel @ self.axis, rel @ self.across)
        clipped = np.isfinite(top) & (top + self.gap_mm - rel @ self.lift > 0.0)
        return 1.0 - float(clipped.mean())

    def _bar(self, s, h, b, d, between) -> np.ndarray:
        """The bar joining the two cuts' guides: a beam beside the jaw's outer face
        over its lower border, from one cut's far wall to the other's, at least
        ``BRIDGE_CLEAR_MM`` off the bone. It follows the arch, not the bone, so a
        lesion that has eaten the bone between the cuts does not break it."""
        low, face = self._bar_line(s)
        off = self.gap_mm + BRIDGE_CLEAR_MM
        bar = np.maximum.reduce((face + off - b, b - (face + off + BAR_MM), low - h, h - (low + BAR_HEIGHT_MM), between))
        return np.maximum(bar, off - d)

    def _bar_line(self, s):
        """The bar's foot along up, and the face it stands off along out, at ``s``:
        the cuts' lower border and outer face carried straight from one to the
        other, and out round any bone that stands further out on the way."""
        prof = self.profile
        first, last = sorted(self.cuts, key=lambda cut: cut.s)
        i, k = int(prof.index(first.s)), int(prof.index(last.s))
        w = np.clip((np.asarray(s, dtype=float) - first.s) / (last.s - first.s), 0.0, 1.0)
        low = (1.0 - w) * prof.border[i] + w * prof.border[k]
        face = np.maximum(np.interp(s, prof.s, prof.outer), (1.0 - w) * prof.outer[i] + w * prof.outer[k])
        return low, face

    def hold_bar(self) -> None:
        """The balls along the bar that make its points part of the guide's field."""
        self.bar_balls = []
        if self.join != "bar" or len(self.cuts) != 2:
            return
        prof = self.profile
        first, last = sorted(self.cuts, key=lambda cut: cut.s)
        s = np.arange(first.s, last.s + 1e-9, 3.0)
        low, face = self._bar_line(s)
        i = prof.index(s)
        off = self.gap_mm + BRIDGE_CLEAR_MM
        centres = (prof.points[i] + (low + 0.5 * BAR_HEIGHT_MM)[:, None] * prof.ups[i]
                   + (face + off + 0.5 * BAR_MM)[:, None] * prof.outs[i])
        apart = np.linalg.norm(np.diff(centres, axis=0), axis=1)
        reach = np.maximum(np.concatenate([apart[:1], apart]), np.concatenate([apart, apart[-1:]]))
        half = float(np.hypot(0.5 * BAR_HEIGHT_MM, 0.5 * BAR_MM))
        self.bar_balls = [(c, float(0.5 * r + half + 2.0)) for c, r in zip(centres, reach)]

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """A box that holds the guide and the bone under it."""
        points = [cut.corners() for cut in self.cuts]
        if self.region is not None:
            points.append(np.vstack(self.region))
        for drill in self.drills:
            ends = drill.point + np.outer([drill.entry, drill.top], drill.direction)
            points.append(np.vstack([ends - drill.sleeve_radius, ends + drill.sleeve_radius]))
        for centre, radius, _ in self.labels:
            points.append(np.vstack([centre - radius, centre + radius]))
        for centre, radius in self.bar_balls:
            points.append(np.vstack([centre - radius, centre + radius]))
        points = np.vstack(points)
        return points.min(axis=0) - 1.0, points.max(axis=0) + 1.0


@dataclass(eq=False)
class JawGuidePlan:
    """The jaw's guide in its pieces, and the plate's holes it does not drill."""

    parts: list[JawGuide]
    cuts: list[JawCut]
    profile: Profile
    refused_drills: list = field(default_factory=list)  # (hole, why), holes it cannot drill
    later_drills: list = field(default_factory=list)  # holes drilled through the plate once it is on


@dataclass
class PlateHoles:
    """The bent plate's holes in the jaw, as the plan has them."""

    centres: np.ndarray
    axes: np.ndarray  # unit, out of the bone
    drill_mm: float
    #: Which holes the plan puts a screw in; None: every one.
    screwed: np.ndarray | None = None
    #: The plate's width, mm: the guide's screws keep off its footprint.
    width_mm: float = 0.0


#: The lift-off map's cells, mm: half the planning grid's step, the printing grid's.
TOP_STEP_MM = 0.25
#: The planning box reaches this far round each point of the arch curve, mm:
#: down its up (the curve may run through the teeth, the lower border 35 mm or
#: more under it), up it, and out either way.
BOX_DOWN_MM = 55.0
BOX_UP_MM = 22.0
BOX_OUT_MM = 38.0


def planning_box(planes: list[CutPlane], frames) -> tuple[np.ndarray, np.ndarray]:
    """A box round the stretch of jaw a guide for ``planes`` can take."""
    positions = [_cut_s(frames, plane) for plane in planes]
    lo = min(s for s, _ in positions) - STUMP_MAX_MM - 12.0
    hi = max(s for s, _ in positions) + STUMP_MAX_MM + 12.0
    s = np.arange(max(lo, float(frames.s[0])), min(hi, float(frames.s[-1])) + 1e-9, 2.0)
    _, points, tangents, ups = _interp_frames(frames, s)
    outs = np.cross(tangents, ups)
    corners = [points + a * ups + c * outs for a in (-BOX_DOWN_MM, BOX_UP_MM) for c in (-BOX_OUT_MM, BOX_OUT_MM)]
    corners = np.vstack(corners)
    return corners.min(axis=0) - 2.0, corners.max(axis=0) + 2.0


def _cut_s(frames, plane: CutPlane) -> tuple[float, float]:
    """Where a cut crosses the arch curve, and the way along it the cut removes."""
    reach = plane.reach
    nearest = float(frames.s[np.argmin(np.linalg.norm(frames.points - plane.origin, axis=1))])
    crossings = curve_crossings(frames, plane)
    s = min(crossings, key=lambda c: abs(c - nearest)) if crossings else nearest
    if reach is not None:
        for cut, side in zip(reach.cuts, reach.sides):
            if abs(cut - s) < 1e-6 or abs(cut - nearest) < 2.0:
                return float(cut), float(side)
    tangent = frames.tangents[frames.index_of(s)]
    return float(s), 1.0 if float(tangent @ plane.normal) >= 0.0 else -1.0


def _make_cut(number, plane, s, side, profile, bone_points, bone_s, gap, tower_mm, slot_mm) -> JawCut:
    n = _unit(plane.normal)
    i = int(profile.index(s))
    out = profile.outs[i]
    out = _unit(out - float(out @ n) * n)
    up = profile.ups[i]
    up = _unit(up - float(up @ n) * n - float(up @ out) * out)
    near = (np.abs(bone_s - s) < CUT_REACH_MM) & (np.abs((bone_points - plane.origin) @ n) < 0.6)
    section = bone_points[near]
    section = section - np.outer((section - plane.origin) @ n, n)
    # Only the jaw's body, not teeth or the ramus the plane also crosses: the
    # piece whose bottom is where the profile has the lower border.
    border = float((profile.points[i] + profile.border[i] * profile.ups[i]) @ up)
    section = section[_body_of(section @ up, section @ out, border)]
    if len(section) < 12:
        raise ValueError(f"Cut {number} does not cross the jaw's bone where it meets the arch curve.")
    centre = section.mean(axis=0)
    y = (section - centre) @ up
    t = (section - centre) @ out
    outer, inner = float(t.max()), float(t.min())
    return JawCut(
        number, centre, n, up, out,
        low=float(y.min()) - SLOT_REACH_MM, high=float(y.max()) + SLOT_REACH_MM,
        outer=outer, inner=inner, top=outer + gap + BASE_MM + float(tower_mm),
        slot_mm=float(slot_mm), s=float(s), side=float(side),
    )


def _gradient(bone: Grid, point: np.ndarray) -> np.ndarray:
    h = bone.step
    offsets = np.vstack([np.eye(3) * h, -np.eye(3) * h])
    values = bone.sample(point + offsets)
    return _unit(values[:3] - values[3:])


def _surface_point(profile: Profile, bone: Grid, s: float, above: float):
    """Where the jaw's outer face is at arc position ``s``, ``above`` mm over its
    lower border, and its outward normal there; None if there is no bone."""
    i = int(profile.index(s))
    station, up, out = profile.points[i], profile.ups[i], profile.outs[i]
    start = station + (profile.border[i] + above) * up + (profile.outer[i] + 6.0) * out
    ts = np.arange(0.0, profile.outer[i] - profile.inner[i] + 12.0, 0.1)
    d = bone.sample(start - np.outer(ts, out))
    hit = np.flatnonzero(d < 0.0)
    if not len(hit) or hit[0] == 0:
        return None
    k = int(hit[0])
    d0, d1 = float(d[k - 1]), float(d[k])
    t = ts[k - 1] + (ts[k] - ts[k - 1]) * d0 / max(d0 - d1, 1e-9)
    point = start - t * out
    normal = _gradient(bone, point)
    if float(normal @ out) < 0.3:
        normal = out.copy()
    return point, normal


def _height_above_border(profile: Profile, point: np.ndarray) -> tuple[float, float]:
    """A point's arc position and its height over the lower border there."""
    i = int(profile.nearest(point[None, :])[0])
    s = float(profile.s[i] + (point - profile.points[i]) @ profile.tangents[i])
    return s, float((point - profile.points[i]) @ profile.ups[i] - profile.border[i])


def _plate_distance(points: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """Distance from each point to the line through the plate's holes."""
    points = np.atleast_2d(points)
    centres = np.asarray(centres, dtype=float)
    if len(centres) == 1:
        return np.linalg.norm(points - centres[0], axis=1)
    best = np.full(len(points), np.inf)
    for a, b in zip(centres[:-1], centres[1:]):
        ab = b - a
        t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(points - (a + np.outer(t, ab)), axis=1))
    return best


def _plate_drills(cuts: list[JawCut], holes: PlateHoles | None, bone: Grid, profile: Profile):
    """The plate's holes in the jaw's kept ends, as drills; and the ones that
    cannot be drilled, and why. Holes over the bone taken out are the graft's."""
    if holes is None:
        return [], [], []
    drills, refused, later = [], [], []
    by_end: dict[int, list] = {cut.number: [] for cut in cuts}
    centres = np.asarray(holes.centres, dtype=float).reshape(-1, 3)
    axes = np.asarray(holes.axes, dtype=float).reshape(-1, 3)
    along = profile.along(centres)
    station = profile.nearest(centres)
    rel = centres - profile.points[station]
    h = np.einsum("ij,ij->i", rel, profile.ups[station])
    b = np.einsum("ij,ij->i", rel, profile.outs[station])
    m = SECTION_REACH_MM
    on_jaw = ((h > profile.border[station] - m) & (h < profile.top[station] + m)
              & (b > profile.inner[station] - m) & (b < profile.outer[station] + m)
              & (along > profile.s[0] + 1.0) & (along < profile.s[-1] - 1.0))
    for index, (centre, axis) in enumerate(zip(centres, axes)):
        number = index + 1
        if holes.screwed is not None and not bool(holes.screwed[index]):
            continue
        if not on_jaw[index]:
            continue  # on bone further round than the guide reaches
        s = float(along[index])
        # On the side a cut keeps; between the two cuts it is over the graft.
        kept = [cut for cut in cuts if cut.side * (s - cut.s) < 0.0]
        if not kept:
            continue
        owner = min(kept, key=lambda c: abs(s - c.s))
        if abs(s - owner.s) > STUMP_MAX_MM - END_MM:
            later.append(number)
            continue
        a = _unit(axis)
        t = np.arange(15.0, -40.0, -0.1)
        inside = bone.sample(centre + np.outer(t, a)) < 0.0
        if not inside.any():
            refused.append((number, "has no bone under it"))
            continue
        first = int(np.flatnonzero(inside)[0])
        entry = float(t[first])
        run = np.flatnonzero(inside & (t > entry - 30.0))
        exit_ = float(t[run[-1]])
        ring = _ring(a, 0.5 * holes.drill_mm)
        path = centre + np.outer(np.arange(exit_, entry + 1e-9, 0.25), a)
        margin = float(owner.kept_depth((path[:, None, :] + ring[None, :, :]).reshape(-1, 3)).min())
        if margin < DRILL_BONE_MM:
            refused.append((
                number,
                f"would come out through cut {owner.number}" if margin < 0.0
                else f"lies {margin:.1f} mm from cut {owner.number}",
            ))
            continue
        by_end[owner.number].append((abs(s - owner.s), Drill(centre, a, owner.number, number, float(holes.drill_mm), entry, exit_)))
    for number, found in by_end.items():
        found.sort(key=lambda item: item[0])
        drills.extend(d for _, d in found[:DRILLS_PER_END])
        later.extend(d.hole for _, d in found[DRILLS_PER_END:])
    return drills, refused, sorted(later)


def _sleeve_samples(drill: Drill, radius: float, start: float, count: int = 12) -> np.ndarray:
    t = np.linspace(start, drill.top - 0.3, 10)
    ring = _ring(drill.direction, radius, count)
    return (drill.point + np.outer(t, drill.direction))[:, None, :] + ring[None, :, :]


def _sleeve_wall(drill: Drill, gap: float) -> np.ndarray:
    """Points in the middle of a sleeve's wall, from over the bone to its top."""
    radius = 0.5 * (drill.bore_radius + drill.sleeve_radius)
    return _sleeve_samples(drill, radius, drill.entry + gap + 0.6).reshape(-1, 3)


def _guided_drills(guide: JawGuide, drills: list[Drill], profile: Profile) -> tuple[list, list]:
    """The drills this piece can hold, and why it cannot hold the others."""
    from dataclasses import replace

    kept, skipped = [], []
    shell = guide.gap_mm + BASE_MM
    for drill in drills:
        drill = replace(drill, shell=shell)
        wall = _sleeve_samples(drill, drill.bore_radius + DRILL_SLOT_WALL_MM, drill.entry).reshape(-1, 3)
        if any(float(cut.slot(wall).min()) < 0.0 for cut in guide.cuts):
            skipped.append((drill.hole, "is too close to its cut's slot to have plastic round it"))
            continue
        if guide.sleeve_whole(drill) < SLEEVE_WHOLE + SLEEVE_PLAN_MARGIN:
            skipped.append((drill.hole, CATCHES))
            continue
        s, above = _height_above_border(profile, drill.point + drill.entry * drill.direction)
        i = int(profile.index(s))
        if above + drill.sleeve_radius > profile.top[i] - profile.border[i] - CREST_CLEAR_MM + 1e-6:
            skipped.append((drill.hole, "is too near the top of the bone for the guide's shell"))
            continue
        kept.append(drill)
    return kept, skipped


def _place_screws(guide: JawGuide, cut: JawCut, bone: Grid, holes: PlateHoles | None, count: int) -> list[JawScrew]:
    """Up to ``count`` screws in ``cut``'s kept end: off the plate's footprint,
    clear of the slot's walls and the sleeves, as low as there is room, apart."""
    if count <= 0:
        return []
    profile = guide.profile
    r = 0.5 * SCREW_HOLE_MM
    shell = max(guide.gap_mm, LIP_GAP_MM) + BASE_MM
    keep_off = 0.5 * holes.width_mm + r + PLATE_CLEAR_MM if holes is not None and holes.width_mm > 0.0 else 0.0
    found = []
    for along in np.arange(WALL_MM + SCREW_CLEAR_MM + r + 0.5, cut.stump - END_MM - r + 1e-9, 1.0):
        s = cut.s - cut.side * along
        i = int(profile.index(s))
        if not profile.valid[i]:
            continue
        # Up to the shell's highest: short of the top of the bone, on the body.
        ceiling = min(profile.top[i] - profile.border[i] - CREST_CLEAR_MM, BODY_MM)
        for above in np.arange(LIP_MM + r + 1.5, ceiling - r - TAB_RIM_MM + 1e-9, 1.0):
            hit = _surface_point(profile, bone, s, float(above))
            if hit is None:
                continue
            point, normal = hit
            path = point - np.outer(np.linspace(0.0, SCREW_DEPTH_MM, 11), normal)
            ring = _ring(normal, r, 8)
            if float(cut.kept_depth((path[:, None, :] + ring[None, :, :]).reshape(-1, 3)).min()) < SCREW_BONE_MM:
                continue
            # Its driver's way out from the guide stays clear of the slot's walls.
            way = point + np.outer(np.linspace(shell, 15.0, 8), normal)
            if float(cut.kept_depth(way).min()) < WALL_MM + SCREW_CLEAR_MM + r:
                continue
            if not np.all(bone.sample(point - np.outer([0.5, 1.0, 1.5, 2.0], normal)) < 0.0):
                continue  # not into the cortex
            if keep_off and float(_plate_distance(point, holes.centres)[0]) < keep_off:
                continue
            line = point + np.outer(np.linspace(-SCREW_DEPTH_MM, 15.0, 16), normal)
            if any(
                float(np.linalg.norm(
                    line - drill.point - np.outer((line - drill.point) @ drill.direction, drill.direction), axis=1
                ).min()) < drill.sleeve_radius + r + 0.5
                for drill in guide.drills
            ):
                continue
            found.append((float(above), float(along), point, normal, float(profile.s[i]),
                          float(profile.border[i] + above)))
    if not found:
        return []
    # Near the cut before low on the jaw: a short guide lifts less periosteum.
    for reach in (16.0, 24.0, np.inf):
        near = [f for f in found if f[1] <= reach]
        if len(near) >= min(count, 2) and (count < 2 or any(
                np.linalg.norm(a[2] - b[2]) >= SCREW_APART_MM for k, a in enumerate(near) for b in near[k + 1:])):
            found = near
            break
    chosen = []
    levels = sorted({f[0] for f in found})
    for level in levels:
        here = [f for f in found if f[0] <= level + 1e-6]
        if count == 1:
            chosen = [min(here, key=lambda f: (f[0], f[1]))]
            break
        # Apart, and as near the cut as that allows: the guide is no longer than it need be.
        pairs = [(max(a[1], b[1]), a, b) for k, a in enumerate(here) for b in here[k + 1:]
                 if np.linalg.norm(a[2] - b[2]) >= SCREW_APART_MM]
        if pairs:
            _, a, b = min(pairs, key=lambda p: p[0])
            chosen = [a, b]
            break
    if not chosen:
        chosen = [min(found, key=lambda f: (f[0], f[1]))]
    return [JawScrew(p, n, cut.number, above, along, s, h) for above, along, p, n, s, h in chosen]


def _place_label(guide: JawGuide, cut: JawCut, bone: Grid):
    """The cut's number, raised on its kept end's shell beside the slot."""
    profile = guide.profile
    shell = guide.gap_mm + BASE_MM
    r = 0.5 * SCREW_HOLE_MM
    for along in np.arange(WALL_MM + 3.0, cut.stump - 2.0 + 1e-9, 0.5):
        s = cut.s - cut.side * along
        i = int(profile.index(s))
        band = guide.band_top[i] - profile.border[i]
        for above in (0.5 * band + 1.0, band - 0.5 * DIGIT_HEIGHT_MM - 1.5, LIP_MM + 0.5 * DIGIT_HEIGHT_MM + 2.0):
            hit = _surface_point(profile, bone, s, float(above))
            if hit is None:
                continue
            point, normal = hit
            centre = point + shell * normal
            if float(cut.kept_depth(centre[None, :])[0]) < WALL_MM + 2.0:
                continue
            if any(np.linalg.norm(centre - screw.point) < r + 3.5 for screw in guide.screws):
                continue
            if any(
                float(np.linalg.norm((centre - d.point) - ((centre - d.point) @ d.direction) * d.direction))
                < d.sleeve_radius + 2.5
                for d in guide.drills
            ):
                continue
            up = profile.ups[i] - float(profile.ups[i] @ normal) * normal
            up = _unit(up)
            ahead = np.cross(up, normal)
            return _word(digit_parts(str(cut.number), centre, ahead, up, normal))
    return None


def plan_jaw_guide(
    planes: list[CutPlane],
    frames,
    bone: Grid,
    blade_cut_mm: float,
    blade_body_mm: float,
    slot_mm: float,
    holes: PlateHoles | None = None,
    join: str = "bar",
    screws_per_end: int = SCREWS_PER_END,
    tower_mm: float = JAW_TOWER_MM,
) -> JawGuidePlan:
    """The guide for the jaw's ``planes``, on the bone ``bone`` (its distance, over
    at least the ``planning_box``), drilling the plate's ``holes`` in the kept ends.

    ``join`` "bar" joins the two cuts' guides by a bar clear of the bone taken out,
    "seated" by the shell seated on it, "apart" makes two pieces."""
    if join not in JOINS:
        raise ValueError(f"unknown way to join the jaw's guide: {join}")
    if not planes or len(planes) > 2:
        raise ValueError("The jaw's guide is made for one or two cuts.")
    if frames is None:
        raise ValueError("The jaw's guide needs the arch curve.")
    if slot_mm <= blade_cut_mm:
        raise ValueError(f"a {slot_mm:.2f} mm slot cannot take a blade cutting {blade_cut_mm:.2f} mm")
    positions = sorted((_cut_s(frames, plane) + (plane,) for plane in planes), key=lambda item: item[0])
    lo = min(s for s, _, _ in positions) - STUMP_MAX_MM - 6.0
    hi = max(s for s, _, _ in positions) + STUMP_MAX_MM + 6.0
    bone_points = surface_voxels(bone)
    if len(bone_points) < 100:
        raise ValueError("There is no bone at this threshold round the cuts.")
    # The sections are of the bone itself, so the canal and the marrow are holes
    # in one piece rather than rings of their own.
    inside = _grid_points_where(bone, bone.values.ravel() < 0.0)
    profile = jaw_profile(frames, (lo, hi), inside)
    inside_s = profile.along(inside)
    bone_s = profile.along(bone_points)
    gap = GAP_MM
    cuts = [
        _make_cut(k + 1, plane, s, side, profile, inside, inside_s, gap, tower_mm, slot_mm)
        for k, (s, side, plane) in enumerate(positions)
    ]
    if len(cuts) == 2 and not (cuts[0].side > 0 > cuts[1].side):
        raise ValueError("The two cuts do not take out the bone between them.")
    drills, refused, later = _plate_drills(cuts, holes, bone, profile)
    groups = [cuts] if len(cuts) == 2 and join != "apart" else [[cut] for cut in cuts]
    parts = []
    for group in groups:
        name = "guide" if len(groups) == 1 else f"guide for cut {group[0].number}"
        parts.append(_assemble(name, group, profile, bone, bone_points, bone_s, inside, inside_s, drills, holes,
                               join, gap, slot_mm, blade_cut_mm, blade_body_mm, screws_per_end))
    return JawGuidePlan(parts, cuts, profile, refused, later)


def _stump_limit(profile: Profile, cut: JawCut) -> float:
    """How far along its kept end a cut's guide may run: to ``STUMP_MAX_MM``, or
    to where the arch curve has turned up into the ramus, or to its end."""
    along = np.arange(0.0, STUMP_MAX_MM + 1e-9, STATION_MM)
    stations = profile.index(cut.s - cut.side * along)
    turned = profile.ups[stations] @ cut.up < np.cos(np.radians(STUMP_TURN_DEG))
    ended = (cut.s - cut.side * along < profile.s[0]) | (cut.s - cut.side * along > profile.s[-1])
    stop = np.flatnonzero(turned | ended)
    return float(along[stop[0]]) if len(stop) else STUMP_MAX_MM


def _on_body(profile: Profile, points: np.ndarray, s: np.ndarray, lo: float, hi: float, band_top: np.ndarray,
             margin: float = 2.0) -> np.ndarray:
    """Which ``points``, at arc positions ``s``, are of the jaw's body between
    ``lo`` and ``hi``: from under its lower border up to the shell's top edge,
    from its inner face to its outer."""
    station = profile.nearest(points)
    rel = points - profile.points[station]
    h = np.einsum("ij,ij->i", rel, profile.ups[station])
    b = np.einsum("ij,ij->i", rel, profile.outs[station])
    return ((s >= lo) & (s <= hi)
            & (h >= profile.border[station] - margin) & (h <= band_top[station] + margin)
            & (b >= profile.inner[station] - margin) & (b <= profile.outer[station] + margin))


def _assemble(name, cuts, profile, bone, bone_points, bone_s, inside, inside_s, drills, holes, join, gap, slot_mm,
              blade_cut_mm, blade_body_mm, screws_per_end) -> JawGuide:
    lift = _unit(sum(cut.out for cut in cuts))
    up = sum(cut.up for cut in cuts)
    axis = _unit(up - float(up @ lift) * lift)
    across = np.cross(axis, lift)
    origin = np.mean([cut.point for cut in cuts], axis=0)
    guide = JawGuide(name, cuts, origin, lift, axis, across, profile, np.zeros(len(profile.s)), join,
                     float(slot_mm), float(blade_cut_mm), float(blade_body_mm), gap)
    # The bone it may take beyond its kept ends: between the cuts, or past the one.
    if len(cuts) == 2:
        spans = [sorted((cuts[0].s, cuts[1].s))]
    else:
        spans = [sorted((cuts[0].s, cuts[0].s + cuts[0].side * (FLANGE_MM + CUT_REACH_MM)))]
    # Any bone may stand in its way out, not only the stretch of jaw it sits on.
    cloud = _surface_cloud(bone, bone_points)
    guide.tops = guide.top_map(cloud)
    mine = [d for d in drills if d.piece in {cut.number for cut in cuts}]
    guide.band_top = _band_top(profile, mine)
    guide.drills, guide.skipped_drills = _guided_drills(guide, mine, profile)
    guide.band_top = _band_top(profile, guide.drills)
    guide.hold_bar()
    for cut in cuts:
        cut.stump = max(STUMP_MIN_MM, _stump_limit(profile, cut))  # the most it may run, for now
        screws = _place_screws(guide, cut, bone, holes, screws_per_end)
        guide.screws.extend(screws)
        if screws_per_end > 0 and not screws:
            guide.unscrewed.append(cut.number)
        reach = [STUMP_MIN_MM - END_MM]
        reach += [abs(_height_above_border(profile, d.point + d.entry * d.direction)[0] - cut.s) + d.sleeve_radius
                  for d in guide.drills if d.piece == cut.number]
        reach += [screw.from_cut_mm + 0.5 * SCREW_HOLE_MM + 1.5 for screw in screws]
        cut.stump = float(np.clip(max(reach) + END_MM, STUMP_MIN_MM, cut.stump))
    for cut in cuts:
        label = _place_label(guide, cut, bone)
        if label is not None:
            guide.labels.append(label)
    used = [sorted((cut.s, cut.s - cut.side * cut.stump)) for cut in cuts] + spans
    u_lo, u_hi = min(a for a, _ in used) - 1.0, max(b for _, b in used) + 1.0
    # Its box: the jaw's body it sits on, not other bone round the same stretch
    # of the arch curve (the teeth above, the ramus, the far side).
    body = bone_points[_on_body(profile, bone_points, bone_s, u_lo, u_hi, guide.band_top)]
    if len(body) < 50:
        raise ValueError(f"No jaw is found under the {name}.")
    margin = guide.reach_mm + 1.5
    guide.region = (body.min(axis=0) - margin, body.max(axis=0) + margin)
    deep = inside[_on_body(profile, inside, inside_s, u_lo, u_hi, guide.band_top, margin=0.0)]
    deep = deep[bone.sample(deep) < -0.5]
    if len(deep):
        guide.anchors = deep[np.linspace(0, len(deep) - 1, min(400, len(deep))).astype(int)]
    lo, hi = guide.bounds()
    guide.coords = arch_coordinates(profile, lo - 2.0, hi + 2.0)
    # The bone beyond its own box, for when it is fitted to a grid of that box
    # (which reaches at least 2 mm past it), thinned to about a point a voxel.
    outside = np.any((cloud < lo - 2.0) | (cloud > hi + 2.0), axis=1)
    guide.far_points = cloud[outside][:: len(_SURFACE_OFFSETS) if bone.step > TOP_STEP_MM + 1e-9 else 1]
    return guide


def _band_top(profile: Profile, drills: list[Drill]) -> np.ndarray:
    """The shell's top edge at each station, along up: high enough for the
    plate's sleeves, short of the top of the bone."""
    height = SHELL_HEIGHT_MM
    for drill in drills:
        s, above = _height_above_border(profile, drill.point + drill.entry * drill.direction)
        height = max(height, above + drill.sleeve_radius + 1.0)
    ceiling = profile.top - CREST_CLEAR_MM
    least = profile.border + LIP_MM + 3.0
    return np.maximum(np.minimum(profile.border + height, ceiling), np.minimum(least, profile.top - 1.0))


# -- following its use ------------------------------------------------------------------


@dataclass
class CutLean:
    """How a slot holds its blade, mm and degrees: a bound from the slot's room
    over its walls' depth, not what a hand does."""

    number: int
    depth_mm: float  # how deep its kept wall holds the blade
    lean_deg: float  # the most the blade's body can lean in it
    into_kept_mm: float  # leaning so, how far into the kept jaw the cut can come at the far cortex
    into_removed_mm: float  # and how far into the bone removed, leaving the kept end long
    span_mm: float  # its length up the jaw
    set_mm: float = 0.0  # the teeth's set beyond the blade's body, each side


@dataclass
class JawGuideCheck:
    """What following one piece's use found, in mm."""

    name: str
    bone_clear_mm: float
    lift_off_mm: float
    seat_area_mm2: float
    blade_clear_mm: float
    uncut_share: float
    kerf_into_kept_mm: float
    leans: list[CutLean]
    screws: int
    screw_margin_mm: float
    screw_heights_mm: tuple[float, float]
    unscrewed: list[int]
    drills: int
    drill_margin_mm: float
    drill_clear_mm: float
    drill_depth_mm: float
    sleeve_whole: float
    skipped_drills: list
    blade_cut_mm: float
    blade_body_mm: float
    slot_mm: float
    play: SeatPlay | None = None
    gap_mm: float = GAP_MM
    join: str = "bar"
    cuts: int = 2

    @property
    def ok(self) -> bool:
        return (
            self.bone_clear_mm >= self.gap_mm - 0.05
            and self.lift_off_mm <= 0.05
            and self.blade_clear_mm > 0.0
            and self.uncut_share <= 0.001
            and self.kerf_into_kept_mm <= 0.05
            and (self.screws == 0 or self.screw_margin_mm >= SCREW_BONE_MM - 0.05)
            and (self.drills == 0 or (self.drill_margin_mm >= 1.0 and self.drill_clear_mm > 0.0
                                      and self.sleeve_whole >= SLEEVE_WHOLE))
        )

    def lines(self) -> list[str]:
        both = "both" if self.cuts == 2 else "its"
        slots = "slots" if self.cuts == 2 else "slot"
        out = [
            f"Seated on the jaw's outer face and under its lower border, it stands {self.bone_clear_mm:.2f} mm "
            f"off the bone at its closest and sits on {self.seat_area_mm2 / 100.0:.1f} cm² of it: "
            "the periosteum to lift for it.",
            "It lifts straight off outwards." if self.lift_off_mm <= 0.05 else
            f"Lifted off outwards it would catch the bone by {self.lift_off_mm:.2f} mm.",
        ]
        if self.play is not None:
            far = f"{self.play.mm:.1f} mm{'+' if self.play.mm >= PLAY_CAP_MM else ''}"
            if self.play.mm <= PLAY_MM:
                out.append(
                    f"Pressed on, it finds its own place: no way it can still move carries a cut more than "
                    f"{self.play.mm:.2f} mm along the arch before it meets bone."
                )
            elif self.cuts == 2:
                out.append(
                    f"Pressed on, it can still move {far} along the arch, {self.play.kind}, before it meets bone: "
                    "the jaw here is too even to hold it in one place, so its cuts can land that far from the "
                    "plan. Both move together, so the gap between them keeps its length and angles."
                )
            else:
                out.append(
                    f"Pressed on, it can still carry its cut {far} along the arch, {self.play.kind}, before it "
                    "meets bone: the jaw here is too even to hold it in one place, so the cut can land that far "
                    "from the plan."
                )
        if self.screws:
            lo, hi = self.screw_heights_mm
            heights = f"{lo:.0f} mm" if abs(hi - lo) < 0.5 else f"{lo:.0f} to {hi:.0f} mm"
            out.append(
                f"{self.screws} screws, 2.0 mm and {SCREW_DEPTH_MM:.0f} mm long (monocortical), hold it to the jaw "
                f"that stays, off the plate's footprint: each {self.screw_margin_mm:.1f} mm or more from its cut "
                f"and {heights} over the lower border."
            )
        if self.unscrewed:
            out.append(
                "Cut " + ", ".join(map(str, self.unscrewed)) + "'s kept end has no room for a screw off the plate "
                "and clear of the sleeves: leave the drill bits in its plate holes while cutting."
            )
        if self.drills:
            out.append(
                f"{self.drills} of the plate's holes are drilled through it before any cut, each "
                f"{self.drill_margin_mm:.1f} mm or more from its cut; the deepest drill goes "
                f"{self.drill_depth_mm:.0f} mm from its sleeve's top out through the far cortex."
                if self.drill_clear_mm > 0.0 and self.sleeve_whole >= SLEEVE_WHOLE else
                f"{self.drills} of the plate's holes are drilled through it, but a sleeve is "
                + ("blocked." if self.drill_clear_mm <= 0.0 else "not whole.")
            )
        for hole, reason in self.skipped_drills:
            out.append(f"Plate hole {hole} is not drilled through it: it {reason}.")
        play = self.slot_mm - self.blade_body_mm
        out.append(
            f"A {self.blade_body_mm:.2f} mm blade runs freely down {both} {self.slot_mm:.2f} mm {slots}, "
            f"with {play:.2f} mm of play over its body." if self.blade_clear_mm > 0.0 else
            f"A {self.blade_body_mm:.2f} mm blade catches on the guide in a slot."
        )
        out.append(
            ("Each slot spans" if self.cuts == 2 else "The slot spans")
            + " the jaw's whole height, from under its lower border, and is open at the top."
            if self.uncut_share <= 0.001 else
            f"{self.uncut_share:.1%} of a cut's bone is out of the blade's reach."
        )
        for lean in self.leans:
            out.append(
                f"Cut {lean.number}: the kept wall holds the blade over {lean.depth_mm:.0f} mm, so it can lean "
                f"{lean.lean_deg:.1f}° at most; leaning so, the cut comes out of the far cortex between "
                f"{lean.into_kept_mm:.2f} mm into the jaw that stays and {lean.into_removed_mm:.2f} mm into the "
                f"bone removed. Held flat on the kept wall, the teeth's set takes {lean.set_mm:.2f} mm of the "
                "kept end."
            )
        out.append(
            "No slot lets the saw into bone that stays." if self.kerf_into_kept_mm <= 0.05 else
            f"A slot lets the saw {self.kerf_into_kept_mm:.2f} mm into bone that stays."
        )
        out.append(
            f"The saw's {self.blade_cut_mm:.2f} mm cut is taken from the bone removed, so that bone's cut face lies "
            f"{self.blade_cut_mm:.2f} mm nearer the lesion than the planned cut: plan the cut at the margin plus "
            "that."
        )
        if self.join == "apart" and self.cuts == 1:
            out.append(
                "Placed on its own: guides joined across the defect landed three times nearer the plan in "
                "cadavers (Weijs 2025)."
            )
        return out


_SURFACE_OFFSETS = np.array([[0.0, 0.0, 0.0]] + [[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)])


def _surface_cloud(bone: Grid, points: np.ndarray, out: float = 0.0) -> np.ndarray:
    """The bone's surface, or ``out`` mm out from it, as points about a quarter of
    the grid's step apart: each of its outermost grid points, and eight round
    it, moved onto it; in that order, point by point."""
    if bone.step <= TOP_STEP_MM + 1e-9:
        return _on_surface(bone, points, out)
    offsets = 0.25 * bone.step * _SURFACE_OFFSETS
    moved = np.stack([_on_surface(bone, points + o, out) for o in offsets], axis=1)
    return moved.reshape(-1, 3)


def _on_surface(bone: Grid, points: np.ndarray, out: float = 0.0) -> np.ndarray:
    """Points near the bone's surface moved onto it, or ``out`` mm out from it,
    along its distance's gradient."""
    h = bone.step
    grads = np.stack([bone.sample(points + h * e) - bone.sample(points - h * e) for e in np.eye(3)], axis=1)
    normals = grads / np.maximum(np.linalg.norm(grads, axis=1, keepdims=True), 1e-9)
    return points - (bone.sample(points) - out)[:, None] * normals


def surface_voxels(bone: Grid) -> np.ndarray:
    """The bone's outermost grid points: inside it, half a step from its surface."""
    values = bone.values.ravel()
    return _grid_points_where(bone, (values < 0.0) & (values >= -0.5 * bone.step - 1e-4))


def _seat_area(guide: JawGuide, bone: Grid, solid: np.ndarray) -> float:
    """The bone under the guide, mm²: the jaw's surface whose way out passes into it.
    The outermost grid points lie as many to an area as the largest part of the
    surface's normal along an axis says, so each counts for a step squared over that."""
    step = bone.step
    surface = surface_voxels(bone)
    if not len(surface):
        return 0.0
    offsets = np.vstack([np.eye(3) * step, -np.eye(3) * step])
    grads = np.stack([bone.sample(surface + o) for o in offsets], axis=1)
    normals = grads[:, :3] - grads[:, 3:]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    shape = Grid(bone.origin, step, solid)
    probe = surface + (0.5 * step + max(guide.gap_mm, LIP_GAP_MM) + 1.0) * normals
    under = shape.sample(probe) < 0.0
    weight = 1.0 / np.maximum(np.abs(normals[under]).max(axis=1), 0.577)
    return float(weight.sum()) * step * step


def _lean(guide: JawGuide, cut: JawCut, bone: Grid) -> CutLean:
    """Its slot's walls, felt for where they hold the blade."""
    y = np.arange(cut.low + 0.25, cut.high - 0.25 + 1e-9, 0.5)
    t = np.arange(cut.inner - 2.0, cut.top + 0.5 + 1e-9, 0.25)
    yy, tt = np.meshgrid(y, t, indexing="ij")
    extent = []
    for n in (-0.15, cut.slot_mm + 0.15):
        samples = cut.point + n * cut.normal + yy.reshape(-1, 1) * cut.up + tt.reshape(-1, 1) * cut.out
        wall = (guide.field(samples, bone.sample(samples)) < 0.0).reshape(yy.shape)
        held = tt[wall]
        extent.append((float(held.min()), float(held.max())) if held.size else (0.0, 0.0))
    (kept_lo, kept_hi), (far_lo, far_hi) = extent
    room = max(cut.slot_mm - guide.blade_body_mm, 0.0)
    set_ = 0.5 * max(guide.blade_cut_mm - guide.blade_body_mm, 0.0)
    # Leaning one way the blade bears on the kept wall's lowest point and the far
    # wall's highest; the other way, the far wall's lowest and the kept wall's highest.
    one = max(far_hi - kept_lo, 1e-6)
    other = max(kept_hi - far_lo, 1e-6)
    into_kept = room * max(kept_lo - cut.inner, 0.0) / one + set_
    into_removed = room * (1.0 + max(far_lo - cut.inner, 0.0) / other) - set_
    lean = float(np.degrees(np.arctan2(room, min(one, other))))
    return CutLean(cut.number, kept_hi - kept_lo, lean, into_kept, into_removed, cut.high - cut.low, set_)


def check_jaw_guide(
    guide: JawGuide, bone: Grid, solid: np.ndarray | None = None, printed_clear_mm: float | None = None
) -> JawGuideCheck:
    """Seat the piece, lift it off, run a blade down each slot, drive each screw
    and drill, on the bone as the scan has it."""
    from .fibula_guide import guide_field_on

    step = bone.step
    if solid is None:
        solid = guide_field_on(guide, bone)
    inside = solid.ravel() < 0.0
    distance = bone.values.ravel()
    clear = float(distance[inside].min()) if inside.any() else float("inf")
    if printed_clear_mm is not None:
        clear = float(printed_clear_mm)
    near = inside & (distance < LIP_GAP_MM + 2.0)
    points = _grid_points_where(bone, near)
    worst = 0.0
    for t in np.arange(step, 6.0 + 1e-9, step):
        worst = max(worst, float(-bone.sample(points + t * guide.lift).min()))
    area = _seat_area(guide, bone, solid)
    blade_clear, uncut, into = float("inf"), 0.0, 0.0
    bone_in = _grid_points_where(bone, distance < 0.0)
    s_in = guide.coords.at(bone_in)[0]
    leans = []
    for cut in guide.cuts:
        n = np.array([0.05, 0.5 * guide.blade_cut_mm, guide.blade_cut_mm - 0.05])
        y = np.arange(cut.low + 0.1, cut.high - SLOT_REACH_MM + 1.0 + 1e-9, 0.25)
        t = np.arange(cut.inner - 2.0, cut.top + 2.0 + 1e-9, 0.25)
        nn, yy, tt = np.meshgrid(n, y, t, indexing="ij")
        samples = (
            cut.point + nn.reshape(-1, 1) * cut.normal + yy.reshape(-1, 1) * cut.up + tt.reshape(-1, 1) * cut.out
        )
        blade_clear = min(blade_clear, float(guide.field(samples, bone.sample(samples)).min()))
        local_n, local_y, _ = cut.local(bone_in)
        here = np.abs(s_in - cut.s) < CUT_REACH_MM
        plane = here & (local_n >= 0.0) & (local_n <= guide.blade_cut_mm)
        if plane.any():
            uncut = max(uncut, float(np.mean(local_y[plane] < cut.low)))
        in_slot = cut.near_slot(bone_in, above=0.0) & (cut.slot(bone_in) < 0.0)
        if in_slot.any():
            found = bone_in[in_slot]
            nearer = np.argmin(np.abs(s_in[in_slot][:, None] - np.array([c.s for c in guide.cuts])[None, :]), axis=1)
            depth = np.array([guide.cuts[k].kept_depth(found[j : j + 1])[0] for j, k in enumerate(nearer)])
            into = max(into, float(depth.max()))
        leans.append(_lean(guide, cut, bone))
    margin, heights = float("inf"), []
    by_number = {cut.number: cut for cut in guide.cuts}
    for screw in guide.screws:
        path = screw.point - np.outer(np.arange(0.0, SCREW_DEPTH_MM + 1e-9, 0.25), screw.direction)
        ring = _ring(screw.direction, 0.5 * SCREW_HOLE_MM, 8)
        samples = (path[:, None, :] + ring[None, :, :]).reshape(-1, 3)
        margin = min(margin, float(by_number[screw.cut].kept_depth(samples).min()))
        heights.append(screw.above_border_mm)
    drill_margin, drill_clear, drill_depth, whole = float("inf"), float("inf"), 0.0, 1.0
    shape = Grid(bone.origin, step, solid)
    for drill in guide.drills:
        t = np.arange(drill.top + 2.0, drill.exit - 15.0, -0.1)
        line = drill.point + np.outer(t, drill.direction)
        in_bone = bone.sample(line) < 0.0
        if not in_bone.any():
            drill_margin = min(drill_margin, -1.0)
            continue
        entry = float(t[np.flatnonzero(in_bone)[0]])
        exit_ = float(t[np.flatnonzero(in_bone & (t > entry - 30.0))[-1]])
        ring = _ring(drill.direction, 0.5 * drill.diameter)
        path = drill.point + np.outer(np.arange(exit_, entry + 1e-9, 0.25), drill.direction)
        drill_margin = min(drill_margin, float(
            by_number[drill.piece].kept_depth((path[:, None, :] + ring[None, :, :]).reshape(-1, 3)).min()
        ))
        way = drill.point + np.outer(np.arange(entry + guide.gap_mm, drill.top + 1e-9, 0.25), drill.direction)
        samples = (way[:, None, :] + ring[None, :, :]).reshape(-1, 3)
        drill_clear = min(drill_clear, float(guide.field(samples, bone.sample(samples)).min()))
        drill_depth = max(drill_depth, drill.top - exit_ + 1.0)
        whole = min(whole, float((shape.sample(_sleeve_wall(drill, guide.gap_mm)) < 0.0).mean()))
    return JawGuideCheck(
        name=guide.name,
        bone_clear_mm=clear,
        lift_off_mm=worst,
        seat_area_mm2=area,
        blade_clear_mm=blade_clear,
        uncut_share=uncut,
        kerf_into_kept_mm=into,
        leans=leans,
        screws=len(guide.screws),
        screw_margin_mm=margin,
        screw_heights_mm=(min(heights), max(heights)) if heights else (0.0, 0.0),
        unscrewed=list(guide.unscrewed),
        drills=len(guide.drills),
        drill_margin_mm=drill_margin,
        drill_clear_mm=drill_clear,
        drill_depth_mm=drill_depth,
        sleeve_whole=whole,
        skipped_drills=list(guide.skipped_drills),
        play=seat_play(guide, bone, solid),
        blade_cut_mm=guide.blade_cut_mm,
        blade_body_mm=guide.blade_body_mm,
        slot_mm=guide.slot_mm,
        gap_mm=guide.gap_mm,
        join=guide.join,
        cuts=len(guide.cuts),
    )


@dataclass
class SeatPlay:
    """How far the guide, pressed on, can still carry a cut's face along the arch
    before its seat meets bone, mm, and the motion that does it."""

    mm: float
    kind: str  # "sliding along the arch", "turning about its up", ...


def seat_play(guide: JawGuide, bone: Grid, solid: np.ndarray, directions: int = 2000, seed: int = 0) -> SeatPlay:
    """How far the guide, pressed on, can carry a cut before it meets bone.

    Its seat is its plastic within a few millimetres of the bone, pressed on at
    the seat's middle, so no motion may carry that outwards. For every rigid
    motion it is moved as far as it goes before the seat meets bone, found from
    the bone's distance and normal at each point of the seat, and what counts is
    how far that carries any point of a cut's face along the cut's normal. The
    motions that carry it furthest are worked further still, then moved for
    real, step by step, against the scan's bone, smoothed by ``PLAY_SMOOTH_MM``."""
    import SimpleITK as sitk

    step = bone.step
    near = (solid.ravel() < 0.0) & (bone.values.ravel() < max(guide.gap_mm, LIP_GAP_MM) + 1.5)
    points = _grid_points_where(bone, near)
    image = sitk.GetImageFromArray(np.ascontiguousarray(bone.values, dtype=np.float32))
    image.SetSpacing((float(step),) * 3)
    bone = Grid(bone.origin, step, sitk.GetArrayFromImage(sitk.SmoothingRecursiveGaussian(image, PLAY_SMOOTH_MM)))
    if len(points) < 10:
        return SeatPlay(PLAY_CAP_MM, "anywhere")
    rng = np.random.default_rng(seed)
    if len(points) > 3000:
        points = points[rng.choice(len(points), 3000, replace=False)]
    start = bone.sample(points)
    clear = np.maximum(start, 0.02)
    floor = np.minimum(start, 0.0) - 0.02  # a point already touching may not go deeper
    offsets = np.vstack([np.eye(3) * step, -np.eye(3) * step])
    grads = np.stack([bone.sample(points + o) for o in offsets], axis=1)
    normals = grads[:, :3] - grads[:, 3:]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    frame = np.column_stack([guide.across, guide.axis, guide.lift])  # along the arch, up, out
    middle = points.mean(axis=0)
    rel = points - middle
    # Where it is held: each kept end's seat pressed into the bone at its middle,
    # along the bone's mean normal there (onto the face and up under the border).
    # No motion may carry any of those points off its seat.
    owner = np.argmin(np.stack([np.linalg.norm(points - cut.point, axis=1) for cut in guide.cuts], axis=1), axis=1)
    presses = []
    for k in range(len(guide.cuts)):
        mine = owner == k
        if int(mine.sum()) >= 5:
            presses.append((points[mine].mean(axis=0) - middle, _unit(normals[mine].mean(axis=0))))
    if not presses:
        presses = [(np.zeros(3), _unit(normals.mean(axis=0)))]
    # Each pressed point's speed along its normal, for a motion (v, w) about the middle.
    held = np.array([np.concatenate([n, np.cross(c, n)]) for c, n in presses])
    free = np.linalg.pinv(held)
    faces, face_normals = [], []
    for cut in guide.cuts:
        for y, b in ((0.0, 0.0), (cut.low + SLOT_REACH_MM, cut.inner), (cut.low + SLOT_REACH_MM, cut.outer),
                     (cut.high - SLOT_REACH_MM, cut.inner), (cut.high - SLOT_REACH_MM, cut.outer)):
            faces.append(cut.point + y * cut.up + b * cut.out - middle)
            face_normals.append(cut.normal)
    faces, face_normals = np.array(faces), np.array(face_normals)

    def motion(m):
        """Each motion, or its reverse, that carries no pressed point off its seat;
        where both would, the nearest that moves none of them along its normal."""
        x = np.hstack([m[:, :3] @ frame.T, m[:, 3:] @ frame.T])
        rates = x @ held.T
        into = np.all(rates <= 0.0, axis=1)[:, None]
        off = np.all(rates >= 0.0, axis=1)[:, None]
        x = np.where(into, x, np.where(off, -x, x - rates @ free.T))
        return x[:, :3], x[:, 3:]

    def carried(m):
        """How far each motion carries a cut's face before the seat meets bone."""
        v, w = motion(m)
        disp = v[:, None, :] + np.cross(w[:, None, :], rel[None, :, :])
        approach = -(disp * normals[None, :, :]).sum(axis=2)
        with np.errstate(divide="ignore", invalid="ignore"):
            amount = np.where(approach > 1e-9, clear[None, :] / approach, np.inf).min(axis=1)
        moved = v[:, None, :] + np.cross(w[:, None, :], faces[None, :, :])
        along = np.abs((moved * face_normals[None, :, :]).sum(axis=2)).max(axis=1)
        with np.errstate(invalid="ignore"):
            carried_mm = np.where(along > 1e-12, amount * along, 0.0)  # a motion that carries no cut, none
        return np.minimum(carried_mm, 4.0 * PLAY_CAP_MM)

    # The softest motions: those that bring no point of the seat nearer the bone,
    # to first order, are the contact matrix's smallest singular directions.
    lever = float(np.sqrt((rel**2).sum(axis=1).mean()))
    contact = np.hstack([-(normals @ frame), -(np.cross(rel, normals) @ frame) / lever]) / clear[:, None]
    soft = np.linalg.svd(contact, full_matrices=False)[2][-3:]
    soft = np.hstack([soft[:, :3], soft[:, 3:] / lever])
    seeds = np.vstack([soft, -soft])
    m = np.vstack([rng.normal(size=(directions, 6)), np.eye(6), -np.eye(6), seeds])
    reach = np.concatenate([carried(m[k : k + 200]) for k in range(0, len(m), 200)])
    refined = []
    starts = list(np.argsort(-reach)[:8]) + list(range(len(m) - len(seeds), len(m)))
    for k in dict.fromkeys(starts):
        value, x, sigma = float(reach[k]), m[k], 0.3
        for _ in range(120):
            trial = x + sigma * rng.normal(size=6)
            got = float(carried(trial[None, :])[0])
            if got > value:
                value, x = got, trial
            else:
                sigma = max(0.02, sigma * 0.97)
        refined.append((value, x))
    refined.sort(key=lambda item: -item[0])
    play, kind = 0.0, "nowhere"
    for _, x in refined[:3]:
        v, w = motion(x[None, :])
        disp = v[0] + np.cross(w[0], rel)
        size = float(np.linalg.norm(disp, axis=1).max())
        per_step = 0.05 / max(size, 1e-9)  # 0.05 mm at the seat's furthest point
        face_rate = float(np.abs(((v[0] + np.cross(w[0], faces)) * face_normals).sum(axis=1)).max())
        a = 0.0
        # Until it meets bone, carries a cut past the cap, or has moved its seat
        # further than any cut could still be carried (a motion that slides it
        # without carrying a cut, so never ends).
        while (a * face_rate < PLAY_CAP_MM and a * size < 4.0 * PLAY_CAP_MM
               and np.all(bone.sample(points + (a + per_step) * disp) >= floor)):
            a += per_step
        if a * face_rate > play:
            play = a * face_rate
            mean = disp.mean(axis=0) / max(size, 1e-9)
            if np.linalg.norm(mean) > 0.5:
                local = frame.T @ mean
                kind = ("sliding along the arch", "sliding up or down", "pressing in")[int(np.argmax(np.abs(local)))]
            else:
                local = frame.T @ w[0]
                kind = ("tipping about the arch", "turning about its up", "turning on the jaw's face")[
                    int(np.argmax(np.abs(local)))]
    return SeatPlay(float(min(play, PLAY_CAP_MM)), kind)


# -- the gap the cuts leave, and the pieces that fill it --------------------------------------


@dataclass
class DefectFit:
    """The gap the jaw's cuts leave, and how the fibula's pieces meet it, mm and degrees."""

    straight_mm: float  # between the cuts, at the middle of the bone
    pieces_mm: list[float] = field(default_factory=list)
    end_offsets_mm: tuple[float, float] = (0.0, 0.0)  # the chain's ends from the cuts
    end_angles_deg: tuple[float, float] = (0.0, 0.0)  # its end faces from the cuts

    @property
    def fits(self) -> bool:
        return not self.pieces_mm or (max(self.end_offsets_mm) <= 0.5 and max(self.end_angles_deg) <= 1.0)

    def lines(self, arc_mm: float | None = None) -> list[str]:
        along = f" ({arc_mm:.1f} mm along the arch)" if arc_mm is not None and np.isfinite(arc_mm) else ""
        out = [f"The cuts leave {self.straight_mm:.1f} mm between the jaw's kept ends at the middle of the bone{along}."]
        if self.pieces_mm:
            many = len(self.pieces_mm) > 1
            lengths = " + ".join(f"{v:.1f}" for v in self.pieces_mm)
            out.append(
                f"The fibula's {len(self.pieces_mm)} piece{'s' if many else ''} planned for it, {lengths} mm, "
                f"lie end to end from cut to cut: {'their' if many else 'its'} ends "
                f"{max(self.end_offsets_mm):.2f} mm and {max(self.end_angles_deg):.1f}° off the cuts at most."
                if self.fits else
                f"The fibula's pieces, {lengths} mm, do not meet the cuts: their ends lie "
                f"{max(self.end_offsets_mm):.1f} mm and {max(self.end_angles_deg):.1f}° off them. "
                "Plan the graft again."
            )
        return out


def defect_fit(cuts: list[JawCut], plan=None) -> DefectFit | None:
    """The gap between the two cuts, and how the planned pieces' ends lie on them."""
    if len(cuts) != 2:
        return None
    fit = DefectFit(float(np.linalg.norm(cuts[1].point - cuts[0].point)))
    if plan is None or not plan.pieces:
        return fit
    fit.pieces_mm = [float(p.length_mm) for p in plan.pieces]
    ends = []
    for piece, cut, at in ((plan.pieces[0], cuts[0], plan.joints[0]), (plan.pieces[-1], cuts[1], plan.joints[-1])):
        faces = []
        for face in (piece.distal_face, piece.proximal_face):
            point = piece.to_jaw.apply(np.asarray(face.point, dtype=float)[None, :])[0]
            normal = piece.to_jaw.rotation @ np.asarray(face.normal, dtype=float)
            faces.append((float(np.linalg.norm(point - at)), point, normal))
        _, point, normal = min(faces, key=lambda f: f[0])
        offset = abs(float((np.asarray(at, dtype=float) - cut.point) @ cut.normal))
        angle = float(np.degrees(np.arccos(np.clip(abs(float(_unit(normal) @ cut.normal)), 0.0, 1.0))))
        ends.append((offset, angle))
    fit.end_offsets_mm = (ends[0][0], ends[1][0])
    fit.end_angles_deg = (ends[0][1], ends[1][1])
    return fit


#: Said with every jaw guide: what the app does not see.
NOT_TRACED = (
    "Not traced by the app: the mandibular canal, the mental foramen and the roots. Check every screw and drill "
    "on the scan, clear of the canal and the roots; the AO puts screws 5 to 6 mm below the mental foramen."
)
