"""The arteries of the calf, followed in a CT angiogram of the legs.

The fibula is taken with the peroneal artery and its veins, and the foot is left
to the other two arteries of the calf, the anterior and the posterior tibial.
Before a leg is chosen its angiogram is read for (see DECISIONS.md, "The calf's
arteries"):

- both tibial arteries running on to the foot: where one is thin or absent the
  peroneal may be what feeds that side of the foot (a dominant peroneal, about
  one leg in twenty), and taking it with the fibula could leave the foot short;
- where the peroneal artery leaves the trunk, 5.5 to 6 cm below the fibula's
  head, and how it runs beside the bone: the pedicle is the artery between its
  origin and the top of the graft;
- where an artery is narrowed or blocked.

In an angiogram contrast fills the arteries' lumens, a few hundred HU, while
muscle is 35 to 55 HU; in a plain CT blood is no brighter than the muscle round
it. So arteries are looked for only where they are brighter than a contrast
threshold, which the user can move: by default 150 HU, the level an angiogram's
bolus is triggered at.

Each axial slice cuts the calf's arteries across, as it cuts the bones: small
bright spots in the soft tissue between and behind the tibia and the fibula.
Slice by slice those spots are found; followed from slice to slice they are the
arteries, named by where they lie round the two bones:

- the anterior tibial in front of the membrane between them;
- the peroneal behind it, beside the fibula;
- the posterior tibial behind it too, nearer the tibia; above the peroneal's
  origin it goes on up as the trunk the two leave.

The skin's perforators, small branches of the peroneal artery, are mostly as fine
as a CT's voxels or finer, and no published method finds them reliably by
itself: they are entered where the radiologist reports them (``Perforator``),
and the plan's cuts are checked against them.

This is a guide to the angiogram, not a reading of it; the radiologist confirms
the runoff. Patient coordinates (LPS, mm). No Qt or VTK here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .fibula_plan import smooth_polyline

#: A lumen with contrast in it is brighter than this, HU: the level a CT
#: angiogram's bolus is triggered at. User-adjustable.
DEFAULT_CONTRAST_HU = 150.0
#: The section of an artery's lumen, mm2: from about 1 mm across to 7 mm, the
#: popliteal. Bone is bigger (a fibula's section is at least 25 mm2).
LUMEN_AREA_MM2 = (0.6, 40.0)
#: Bone at the threshold in pieces at least this big is bone; smaller pieces
#: may be arteries, whose contrast can be above the bone threshold too.
BONE_AREA_MM2 = 25.0
#: The leg is read in slabs this thick, mm, each averaged through.
STEP_MM = 1.0
#: And each slab smoothed this much across, mm, against the noise of thin slices.
SMOOTH_MM = 0.5
#: Bone, and the blur round its edge, is kept out this far past the bone, mm.
BONE_MARGIN_MM = 1.0
#: Arteries are looked for this close to the line between the bones' centres, mm:
#: the calf's three run between and behind the bones, the skin's veins further out.
SEARCH_MM = 35.0
#: And this close to either bone's surface, mm. Towards the ankle the tibia's
#: section is no circle, and the posterior tibial artery runs behind its inner
#: side: on the first real angiogram, up to 37 mm from the tibia's centre but
#: no more than 23 mm from its surface, no further from it than mid-calf.
BONE_REACH_MM = 25.0
#: From one slab to the next an artery's centre moves no more than this beyond
#: where its course was heading, mm, and half the distance between the slabs more.
TRACK_STEP_MM = 2.0
#: An artery lost for no longer than this is still the same artery, mm.
GAP_MM = 10.0
#: Stretches of contrast lost for longer are one artery if they line up across the
#: gap to within this, mm, the gap no longer than ``JOIN_GAP_MM``.
JOIN_GAP_MM = 40.0
JOIN_REACH_MM = 6.0
#: The shortest run of contrast taken for an artery, mm along the leg.
MIN_RUN_MM = 40.0
#: The peroneal runs this close to the fibula, mm from its surface (8.6 mm on
#: average; Knitschke 2021).
PERONEAL_REACH_MM = 20.0
#: Where one of two arteries ends this close to the other, they have joined, mm.
MERGE_REACH_MM = 8.0
#: A tibial artery seen this close to the fibula's distal end reaches the ankle, mm.
ANKLE_REACH_MM = 50.0
#: A stretch at least this long where an artery is not seen is said, mm.
REPORT_GAP_MM = 5.0
#: An angiogram's calf arteries average 250 to 360 HU (Rubin 2001): an artery
#: found dimmer than this is said, for it may be a tendon or a vein. Only said:
#: what is looked for is set by the contrast threshold.
ANGIOGRAM_LUMEN_HU = 200.0
#: How far a perforator may be from where CT angiography puts it, mm: 3 mm (the
#: median, Ettinger 2022) to 8.7 mm (the mean, Garvey 2012) at surgery.
PERFORATOR_SPREAD_MM = 10.0

NAMES = ("peroneal", "anterior tibial", "posterior tibial")


@dataclass
class Artery:
    """One artery of the calf, as followed up the leg."""

    name: str  # one of NAMES; or "" for a run of contrast not named
    points: np.ndarray  # (N, 3) its centre in each slab it is seen in, up the leg
    s: np.ndarray  # how high each point is, mm up the fibula from its distal end
    radius_mm: np.ndarray  # its lumen's equivalent radius at each point
    hu: np.ndarray  # its lumen's brightest value at each point
    from_fibula_mm: np.ndarray  # its lumen's edge from the fibula's surface
    from_tibia_mm: np.ndarray  # and from the tibia's
    #: Stretches it is not seen along, (from, to) mm up the fibula.
    gaps: list[tuple[float, float]] = field(default_factory=list)

    @property
    def low_s(self) -> float:
        return float(self.s[0])

    @property
    def high_s(self) -> float:
        return float(self.s[-1])

    @property
    def extent_mm(self) -> float:
        return self.high_s - self.low_s

    @property
    def diameter_mm(self) -> float:
        return 2.0 * float(np.median(self.radius_mm))

    @property
    def lumen_hu(self) -> float:
        return float(np.median(self.hu))

    def point_at(self, s: float) -> np.ndarray:
        """Its centre at height ``s`` up the fibula, straight across a gap."""
        return np.array([np.interp(s, self.s, self.points[:, c]) for c in range(3)])

    def length_between(self, s_low: float, s_high: float) -> float:
        """Its length along its line between two heights up the fibula, mm."""
        s_low, s_high = max(float(s_low), self.low_s), min(float(s_high), self.high_s)
        if s_high <= s_low:
            return 0.0
        inside = self.s[(self.s > s_low) & (self.s < s_high)]
        heights = np.concatenate([[s_low], inside, [s_high]])
        line = np.array([self.point_at(h) for h in heights])
        return float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())


@dataclass
class LegArteries:
    """What a leg's CT shows of its arteries."""

    side: str
    contrast_hu: float
    arteries: dict[str, Artery]  # by name, those found
    others: list[Artery]  # runs of contrast not taken for one of the three
    #: Where the peroneal artery leaves the trunk, mm up the fibula; None if not seen.
    origin_s: float | None
    #: The stretch of the fibula looked along, mm up from its distal end; its
    #: head, as found, at the top.
    looked_s: tuple[float, float]

    @property
    def enhanced(self) -> bool:
        """Contrast is seen in the leg's arteries: an angiogram."""
        return bool(self.arteries) or bool(self.others)


@dataclass
class Perforator:
    """A skin perforator, where the radiologist reports it."""

    #: How far below the tip of the fibula's head it leaves the septum behind
    #: the fibula, mm: as reports give it.
    below_head_mm: float
    spread_mm: float = PERFORATOR_SPREAD_MM


# -- finding them ----------------------------------------------------------------


def find_leg_arteries(volume, fibula, bone_threshold: float, contrast_hu: float = DEFAULT_CONTRAST_HU) -> LegArteries:
    """The arteries beside ``fibula`` in ``volume``, a CT of the legs in HU."""
    levels = _levels(volume, fibula)
    filters = _Filters(volume)
    rows = [_spots(volume, fibula, z, float(bone_threshold), float(contrast_hu), filters) for z in levels]
    step = float(levels[1] - levels[0]) if len(levels) > 1 else STEP_MM
    runs = _join(_follow(levels, rows))
    runs = [run for run in runs if run[-1][0] - run[0][0] >= MIN_RUN_MM]
    found = [_artery(fibula, run, step) for run in runs]
    named, others = _name(fibula, found)
    origin = _origin(fibula, named, float(levels[-1]) if len(levels) else 0.0)
    return LegArteries(
        side=fibula.side,
        contrast_hu=float(contrast_hu),
        arteries=named,
        others=others,
        origin_s=origin,
        looked_s=(0.0, float(fibula.length_mm)),
    )


def _levels(volume, fibula) -> np.ndarray:
    """The heights the leg is read at: the fibula's run, a slab apart."""
    z = fibula.points[:, 2]
    step = max(STEP_MM, abs(float(volume.spacing[2])))
    return np.arange(float(z.min()), float(z.max()) + 1e-6, step)


def _at_z(line: np.ndarray, z: float) -> np.ndarray:
    """A line given slice by slice, (N, 3) rising in z, at height ``z``."""
    order = np.argsort(line[:, 2])
    line = line[order]
    return np.array([np.interp(z, line[:, 2], line[:, c]) for c in range(3)])


class _Filters:
    """The image filters a slab is read with, one thread each: the slabs are
    small, and an app short of memory may be refused threads."""

    def __init__(self, volume):
        import SimpleITK as sitk

        self.sitk = sitk
        pixel = float(min(volume.spacing[0], volume.spacing[1]))
        self.smooth = sitk.SmoothingRecursiveGaussianImageFilter()
        self.smooth.SetSigma(SMOOTH_MM)
        self.label = sitk.ConnectedComponentImageFilter()
        self.fill = sitk.BinaryFillholeImageFilter()
        self.dilate = sitk.BinaryDilateImageFilter()
        self.dilate.SetKernelRadius(max(1, int(round(BONE_MARGIN_MM / pixel))))
        self.dilate.SetForegroundValue(1)
        self.distance_map = sitk.SignedMaurerDistanceMapImageFilter()
        self.distance_map.SetUseImageSpacing(True)
        self.distance_map.SetSquaredDistance(False)
        self.distance_map.SetInsideIsPositive(False)
        for f in (self.smooth, self.label, self.fill, self.dilate, self.distance_map):
            f.SetNumberOfThreads(1)

    def image(self, array, spacing, origin):
        image = self.sitk.GetImageFromArray(array)
        image.SetSpacing((float(spacing[0]), float(spacing[1])))
        image.SetOrigin((float(origin[0]), float(origin[1])))
        return image

    def labels(self, mask, spacing, origin) -> np.ndarray:
        image = self.image(mask.astype(np.uint8), spacing, origin)
        return self.sitk.GetArrayFromImage(self.label.Execute(image))

    def distance(self, mask, spacing, origin) -> np.ndarray:
        """Each pixel's distance from ``mask``, mm: below 0 inside it."""
        image = self.image(mask.astype(np.uint8), spacing, origin)
        return self.sitk.GetArrayFromImage(self.distance_map.Execute(image))


@dataclass
class _Spot:
    """A bright spot in one slab: a lumen, it may be."""

    x: float
    y: float
    area_mm2: float
    peak_hu: float
    from_fibula_mm: float
    from_tibia_mm: float


def _spots(volume, fibula, z: float, bone_threshold: float, contrast_hu: float, filters: _Filters) -> list[_Spot]:
    """The bright spots round the fibula and tibia in the slab at height ``z``."""
    array = volume.array
    sx, sy, sz = (float(v) for v in volume.spacing)
    ox, oy, oz = (float(v) for v in volume.origin)
    nz, ny, nx = array.shape
    f = _at_z(fibula.points, z)[:2]
    t = _at_z(fibula.tibia_points, z)[:2] if len(fibula.tibia_points) else f
    fibula_radius = _radius_at(fibula.points, fibula.radius_mm, z)
    tibia_radius = _radius_at(fibula.tibia_points, fibula.tibia_radius_mm, z)
    # Wide enough for the reach past a bone whose section is half as long again
    # as a circle's of its area.
    margin = max(SEARCH_MM, BONE_REACH_MM + 1.5 * max(fibula_radius, tibia_radius, 10.0)) + 5.0
    lo = np.minimum(f, t) - margin
    hi = np.maximum(f, t) + margin
    c0, c1 = max(int(np.floor((lo[0] - ox) / sx)), 0), min(int(np.ceil((hi[0] - ox) / sx)) + 1, nx)
    r0, r1 = max(int(np.floor((lo[1] - oy) / sy)), 0), min(int(np.ceil((hi[1] - oy) / sy)) + 1, ny)
    if c1 - c0 < 4 or r1 - r0 < 4:
        return []
    heights = oz + np.arange(nz) * sz
    half = 0.5 * max(STEP_MM, abs(sz))
    ks = np.flatnonzero(np.abs(heights - z) <= half + 1e-6)
    if len(ks) == 0:
        ks = [int(np.argmin(np.abs(heights - z)))]
    slab = array[ks[0] : ks[-1] + 1, r0:r1, c0:c1].astype(np.float32).mean(axis=0)
    corner = (ox + c0 * sx, oy + r0 * sy)
    smooth = filters.sitk.GetArrayFromImage(filters.smooth.Execute(filters.image(slab, (sx, sy), corner)))
    cols, rows = np.meshgrid(corner[0] + np.arange(c1 - c0) * sx, corner[1] + np.arange(r1 - r0) * sy)
    pixel = sx * sy

    # The bones, whole: their pieces at the bone threshold, marrow filled in.
    pieces = filters.labels(smooth > bone_threshold, (sx, sy), corner)
    areas = np.bincount(pieces.ravel()) * pixel
    big = np.flatnonzero(areas >= BONE_AREA_MM2)
    big = big[big > 0]
    bone = np.isin(pieces, big)
    bone = filters.sitk.GetArrayFromImage(filters.fill.Execute(filters.image(bone.astype(np.uint8), (sx, sy), corner)))
    bones = filters.labels(bone > 0, (sx, sy), corner)
    keep_out = filters.sitk.GetArrayFromImage(
        filters.dilate.Execute(filters.image((bone > 0).astype(np.uint8), (sx, sy), corner))
    ) > 0
    fibula_label = _label_at(bones, cols, rows, f)
    tibia_label = _label_at(bones, cols, rows, t)
    fibula_px = _pixels(bones, cols, rows, fibula_label)
    tibia_px = _pixels(bones, cols, rows, tibia_label)

    # The bright spots outside them, near the line between the bones or near
    # either bone's surface.
    near = _from_segment(cols, rows, t, f) <= SEARCH_MM
    own = [label for label in (fibula_label, tibia_label) if label > 0]
    if own:
        near |= filters.distance(np.isin(bones, own), (sx, sy), corner) <= BONE_REACH_MM
    lumen = (smooth > contrast_hu) & ~keep_out & near
    if not lumen.any():
        return []
    labels = filters.labels(lumen, (sx, sy), corner)
    flat = labels.ravel()
    count = np.bincount(flat)
    # The muscle and fat round the arteries: a lumen's edge is half way from it
    # to the lumen's brightest, where a blurred edge is half up.
    soft = (smooth > -200.0) & (smooth < contrast_hu) & ~keep_out & near
    soft_hu = float(np.median(smooth[soft])) if soft.any() else 0.0
    sum_x = np.bincount(flat, weights=cols.ravel())
    sum_y = np.bincount(flat, weights=rows.ravel())
    peak = np.full(len(count), -np.inf)
    np.maximum.at(peak, flat, smooth.ravel())
    spots = []
    for label in range(1, len(count)):
        area = count[label] * pixel
        if not LUMEN_AREA_MM2[0] <= area <= LUMEN_AREA_MM2[1]:
            continue
        x, y = sum_x[label] / count[label], sum_y[label] / count[label]
        half_up = 0.5 * (peak[label] + soft_hu)
        if half_up > contrast_hu:
            area = max(int(np.count_nonzero(smooth[labels == label] >= half_up)), 1) * pixel
        radius = float(np.sqrt(area / np.pi))
        spots.append(
            _Spot(
                x=float(x),
                y=float(y),
                area_mm2=float(area),
                peak_hu=float(peak[label]),
                from_fibula_mm=_edge_gap(fibula_px, x, y, radius, f, fibula_radius),
                from_tibia_mm=_edge_gap(tibia_px, x, y, radius, t, tibia_radius),
            )
        )
    return spots


def _label_at(bones: np.ndarray, cols: np.ndarray, rows: np.ndarray, centre) -> int:
    """The piece of bone the centre ``centre`` is in or nearest, within 10 mm:
    its label, or 0."""
    if not bones.any():
        return 0
    d = np.hypot(cols - centre[0], rows - centre[1])
    nearest = np.unravel_index(np.argmin(np.where(bones > 0, d, np.inf)), d.shape)
    return int(bones[nearest]) if d[nearest] <= 10.0 else 0


def _pixels(bones: np.ndarray, cols: np.ndarray, rows: np.ndarray, label: int) -> np.ndarray:
    """The pixels, (M, 2) in mm, of the piece of bone ``label``."""
    if label <= 0:
        return np.zeros((0, 2))
    mine = bones == label
    return np.column_stack([cols[mine], rows[mine]])


def _radius_at(line: np.ndarray, radii: np.ndarray, z: float) -> float:
    """A bone's equivalent radius at height ``z``, from its slice-by-slice line."""
    if not len(line) or len(radii) != len(line):
        return 0.0
    order = np.argsort(line[:, 2])
    return float(np.interp(z, line[order, 2], radii[order]))


def _edge_gap(pixels: np.ndarray, x: float, y: float, radius: float, centre, bone_radius: float) -> float:
    """From a lumen's edge to a bone's surface, mm."""
    if len(pixels):
        return max(float(np.min(np.hypot(pixels[:, 0] - x, pixels[:, 1] - y))) - radius, 0.0)
    # The bone is not a piece of its own here (it meets another): go by its centre.
    return max(float(np.hypot(x - centre[0], y - centre[1])) - bone_radius - radius, 0.0)


def _from_segment(cols, rows, a, b) -> np.ndarray:
    """Each pixel's distance from the segment ``a``–``b``, mm."""
    ab = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    length2 = max(float(ab @ ab), 1e-9)
    t = np.clip(((cols - a[0]) * ab[0] + (rows - a[1]) * ab[1]) / length2, 0.0, 1.0)
    return np.hypot(cols - (a[0] + t * ab[0]), rows - (a[1] + t * ab[1]))


# -- following them --------------------------------------------------------------


def _predict(run, z: float) -> np.ndarray:
    """Where a run is heading at height ``z``: on along its last few millimetres."""
    last_z, last = run[-1][0], run[-1][1]
    here = np.array([last.x, last.y])
    back = [(rz, spot) for rz, spot in run if last_z - rz <= 6.0]
    if len(back) < 2 or last_z - back[0][0] < 2.0:
        return here
    first_z, first = back[0]
    slope = (here - np.array([first.x, first.y])) / (last_z - first_z)
    return here + slope * (z - last_z)


def _follow(levels, rows) -> list[list]:
    """Spots followed from slab to slab: each run a list of (z, spot), up the leg."""
    done, active = [], []
    for z, spots in zip(levels, rows):
        pairs = []
        for i, run in enumerate(active):
            heading = _predict(run, z)
            reach = TRACK_STEP_MM + 0.5 * (z - run[-1][0])
            for j, spot in enumerate(spots):
                d = float(np.hypot(spot.x - heading[0], spot.y - heading[1]))
                if d <= reach:
                    pairs.append((d, i, j))
        matched, taken = set(), set()
        # A run already followed as far as an artery is taken for keeps its
        # spot against a newer one heading for it: where a branch meets an
        # artery, the artery goes on.
        followed = [run[-1][0] - run[0][0] >= MIN_RUN_MM for run in active]
        for _, i, j in sorted(pairs, key=lambda pair: (not followed[pair[1]], pair[0])):
            if i in matched or j in taken:
                continue
            active[i].append((float(z), spots[j]))
            matched.add(i)
            taken.add(j)
        still = []
        for i, run in enumerate(active):
            if i not in matched and z - run[-1][0] > GAP_MM:
                done.append(run)
            else:
                still.append(run)
        still.extend([(float(z), spot)] for j, spot in enumerate(spots) if j not in taken)
        active = still
    return done + active


def _join(runs: list[list]) -> list[list]:
    """Runs of one artery lost for longer than ``GAP_MM``, joined across the gap."""
    runs = sorted((run for run in runs if len(run) >= 3), key=lambda run: run[0][0])
    joined = True
    while joined:
        joined = False
        for a in sorted(runs, key=lambda run: run[-1][0]):
            best = None
            for b in runs:
                if b is a:
                    continue
                gap = b[0][0] - a[-1][0]
                if not 0.0 < gap <= JOIN_GAP_MM or _meets(a, runs, b[0][0]):
                    continue
                heading = _predict(a, b[0][0])
                d = float(np.hypot(b[0][1].x - heading[0], b[0][1].y - heading[1]))
                if d <= JOIN_REACH_MM and (best is None or d < best[0]):
                    best = (d, b)
            if best is not None:
                runs.remove(best[1])
                a.extend(best[1])
                joined = True
                break
    return runs


def _meets(a: list, runs: list[list], until_z: float) -> bool:
    """Whether run ``a``, carried on along its course up to height ``until_z``,
    runs into another run that goes on past its end: a branch that ends where
    it leaves its artery (the anterior tibial, followed up the leg, where it
    leaves the popliteal) has not been lost there, and is not joined across
    the gap."""
    end_z = a[-1][0]
    for c in runs:
        if c is a or c[0][0] > end_z or c[-1][0] < end_z + GAP_MM:
            continue
        for z, spot in c:
            if z <= end_z:
                continue
            if z > until_z:
                break
            heading = _predict(a, z)
            if np.hypot(spot.x - heading[0], spot.y - heading[1]) <= MERGE_REACH_MM:
                return True
    return False


def _s_of_z(fibula, z) -> np.ndarray:
    order = np.argsort(fibula.points[:, 2])
    return np.interp(z, fibula.points[order, 2], fibula.s[order])


def _artery(fibula, run, step: float, name: str = "") -> Artery:
    z = np.array([r[0] for r in run])
    xy = np.array([[r[1].x, r[1].y] for r in run])
    # A light smoothing along the run, against the jitter of the spots' centres.
    xy = smooth_polyline(xy, max(2.0 / step, 0.5))
    s = _s_of_z(fibula, z)
    gaps = [
        (float(s[k]), float(s[k + 1]))
        for k in range(len(z) - 1)
        if z[k + 1] - z[k] > max(REPORT_GAP_MM, 1.5 * step)
    ]
    return Artery(
        name=name,
        points=np.column_stack([xy, z]),
        s=s,
        radius_mm=np.sqrt(np.array([r[1].area_mm2 for r in run]) / np.pi),
        hu=np.array([r[1].peak_hu for r in run]),
        from_fibula_mm=np.array([r[1].from_fibula_mm for r in run]),
        from_tibia_mm=np.array([r[1].from_tibia_mm for r in run]),
        gaps=gaps,
    )


def _round_bones(fibula, artery: Artery) -> tuple[float, float]:
    """Where an artery lies round the two bones, at its middle: along the line
    from the tibia's centre (0) to the fibula's (1), and how far behind that
    line, mm (in front is negative)."""
    us, vs = [], []
    for p in artery.points:
        f = _at_z(fibula.points, p[2])[:2]
        t = _at_z(fibula.tibia_points, p[2])[:2] if len(fibula.tibia_points) else f
        d = f - t
        length = max(float(np.linalg.norm(d)), 1e-9)
        along = d / length
        behind = np.array([-along[1], along[0]])
        behind = behind if behind[1] > 0 else -behind  # patient posterior is +y
        rel = p[:2] - t
        us.append(float(rel @ along) / length)
        vs.append(float(rel @ behind))
    return float(np.median(us)), float(np.median(vs))


def _name(fibula, found: list[Artery]) -> tuple[dict[str, Artery], list[Artery]]:
    """The three arteries among the runs of contrast, by where they lie."""
    if not len(fibula.tibia_points):
        return {}, found
    where = {id(a): _round_bones(fibula, a) for a in found}
    behind = [a for a in found if where[id(a)][1] > 0.0]
    in_front = [a for a in found if where[id(a)][1] <= 0.0]
    named: dict[str, Artery] = {}

    def longest(candidates):
        return max(candidates, key=lambda a: a.extent_mm) if candidates else None

    near_fibula = [
        a for a in behind
        if np.median(a.from_fibula_mm) <= PERONEAL_REACH_MM
        and np.median(a.from_fibula_mm) < np.median(a.from_tibia_mm)
    ]
    peroneal = longest(near_fibula)
    if peroneal is not None:
        named["peroneal"] = peroneal
    posterior = longest(
        [a for a in behind if a is not peroneal and np.median(a.from_tibia_mm) <= np.median(a.from_fibula_mm)]
    )
    if posterior is not None:
        named["posterior tibial"] = posterior
    anterior = longest([a for a in in_front if 0.1 <= where[id(a)][0] <= 1.1])
    if anterior is not None:
        named["anterior tibial"] = anterior
    for name, artery in named.items():
        artery.name = name
    chosen = {id(a) for a in named.values()}
    return named, [a for a in found if id(a) not in chosen]


def _origin(fibula, named: dict[str, Artery], top_z: float) -> float | None:
    """Where the peroneal artery leaves the trunk, mm up the fibula.

    Below it the peroneal and the posterior tibial are two; above it, one: the
    trunk. Followed up the leg, one of the two ends there beside the other.
    Whichever of them took the trunk on, the trunk is the posterior tibial's.
    """
    peroneal, posterior = named.get("peroneal"), named.get("posterior tibial")
    if peroneal is None or posterior is None:
        return None
    top = float(_s_of_z(fibula, top_z))

    def ends_beside(a: Artery, b: Artery) -> bool:
        if a.high_s >= b.high_s - GAP_MM or a.high_s >= top - GAP_MM:
            return False
        gap = float(np.linalg.norm(a.points[-1][:2] - b.point_at(a.high_s)[:2]))
        return gap <= MERGE_REACH_MM

    if not (ends_beside(peroneal, posterior) or ends_beside(posterior, peroneal)):
        return None
    # The origin is just above where the two are last seen apart, in one slab.
    both = np.intersect1d(np.round(peroneal.points[:, 2], 3), np.round(posterior.points[:, 2], 3))
    if not len(both):
        return None
    origin = float(_s_of_z(fibula, both.max()))
    # Above it is the trunk, whichever run took it on: the posterior tibial's.
    above = peroneal.s > origin
    if above.any():
        named["peroneal"] = _part(peroneal, ~above)
        named["posterior tibial"] = _concat(posterior, _part(peroneal, above))
    return origin


def _part(a: Artery, keep: np.ndarray) -> Artery:
    """The points ``keep`` of an artery, with the gaps between them."""
    kept = a.s[keep]
    gaps = [(lo, hi) for lo, hi in a.gaps if len(kept) and kept.min() <= lo and hi <= kept.max()]
    return Artery(
        name=a.name, points=a.points[keep], s=a.s[keep], radius_mm=a.radius_mm[keep], hu=a.hu[keep],
        from_fibula_mm=a.from_fibula_mm[keep], from_tibia_mm=a.from_tibia_mm[keep], gaps=gaps,
    )


def _concat(a: Artery, b: Artery) -> Artery:
    """Two runs of one artery as one, up the leg; a gap between them is said."""
    if not len(b.s):
        return a
    order = np.argsort(np.concatenate([a.s, b.s]), kind="stable")
    s = np.concatenate([a.s, b.s])[order]
    gaps = list(a.gaps) + list(b.gaps)
    lower, upper = (a, b) if a.high_s <= b.low_s else (b, a)
    if upper.low_s - lower.high_s > REPORT_GAP_MM:
        gaps.append((lower.high_s, upper.low_s))
    return Artery(
        name=a.name,
        points=np.vstack([a.points, b.points])[order],
        s=s,
        radius_mm=np.concatenate([a.radius_mm, b.radius_mm])[order],
        hu=np.concatenate([a.hu, b.hu])[order],
        from_fibula_mm=np.concatenate([a.from_fibula_mm, b.from_fibula_mm])[order],
        from_tibia_mm=np.concatenate([a.from_tibia_mm, b.from_tibia_mm])[order],
        gaps=sorted(gaps),
    )


# -- what they mean for the plan -----------------------------------------------------


def pedicle_mm(found: LegArteries | None, plan) -> tuple[float, bool] | None:
    """The peroneal artery from its origin down to the top of the graft, mm, and
    whether its origin was seen (if not, it is at least that long)."""
    if found is None or "peroneal" not in found.arteries or plan is None:
        return None
    artery = found.arteries["peroneal"]
    seen = found.origin_s is not None
    origin = found.origin_s if seen else artery.high_s
    top = float(plan.harvest_mm[1])
    if top >= origin:
        return 0.0, seen
    return artery.length_between(max(top, artery.low_s), origin), seen


def arteries_report(found: LegArteries | None, plan=None) -> tuple[list[str], list[str]]:
    """What the leg's CT shows of its arteries, in words: findings, and warnings."""
    if found is None:
        return [], []
    lines: list[str] = []
    warnings: list[str] = []
    if not found.enhanced:
        warnings.append(
            f"No contrast is seen in this leg's arteries: nothing brighter than {found.contrast_hu:.0f} HU "
            f"runs {MIN_RUN_MM:.0f} mm up the calf. If this is a plain CT its arteries and their "
            "perforators cannot be seen on it; check them on a CT or MR angiogram, or by Doppler, "
            "before this leg is used."
        )
        return lines, warnings
    head = found.looked_s[1]
    for name in NAMES:
        artery = found.arteries.get(name)
        if artery is None:
            continue
        line = (
            f"{name.capitalize()} artery: seen from {artery.low_s:.0f} to {artery.high_s:.0f} mm up "
            f"from the ankle tip, about {artery.diameter_mm:.1f} mm across, {artery.lumen_hu:.0f} HU."
        )
        if name == "peroneal":
            line += (
                f" It runs {np.median(artery.from_fibula_mm):.0f} mm from the fibula "
                f"({np.min(artery.from_fibula_mm):.0f} mm at its closest)."
            )
            if found.origin_s is not None:
                line += f" It leaves the trunk {head - found.origin_s:.0f} mm below the fibula's head."
            else:
                line += " Where it leaves the trunk is not seen."
        lines.append(line)
        for low, high in artery.gaps:
            warnings.append(
                f"The {name} artery is not seen for {high - low:.0f} mm, from {low:.0f} to {high:.0f} mm "
                "up from the ankle tip: narrowed or blocked there, or lying against bone. Look at it on the scan."
            )
    dim = [name for name in NAMES if name in found.arteries and found.arteries[name].lumen_hu < ANGIOGRAM_LUMEN_HU]
    if dim:
        many = len(dim) > 1
        warnings.append(
            f"The {' and '.join(dim)} {'arteries are' if many else 'artery is'} only "
            f"{max(found.arteries[n].lumen_hu for n in dim):.0f} HU at the brightest: an angiogram's calf "
            f"arteries are 250 to 360 HU on average. {'They' if many else 'It'} may be tendons or veins, "
            "not arteries with contrast in them: look at the scan, or raise the contrast threshold."
        )
    feeds = {"anterior tibial": "the top of the foot", "posterior tibial": "the sole of the foot"}
    for name, part in feeds.items():
        artery = found.arteries.get(name)
        if artery is not None and artery.low_s <= ANKLE_REACH_MM:
            continue
        where = (
            "is not found"
            if artery is None
            else f"is not seen below {artery.low_s:.0f} mm up from the ankle tip"
        )
        warnings.append(
            f"The {name} artery {where}. If it is thin or absent there, the peroneal artery may be what "
            f"feeds {part}, and taking it with this fibula could leave the foot short of blood: have the "
            "angiogram's runoff confirmed before using this leg."
        )
    if "peroneal" not in found.arteries:
        warnings.append(
            "No peroneal artery is found beside this fibula: it may be thin, blocked or absent, or lie "
            "too close to the bone to tell apart. Look at the scan before planning a graft on it."
        )
    if plan is not None:
        pedicle = pedicle_mm(found, plan)
        if pedicle is not None:
            length, seen = pedicle
            if length <= 0.0:
                warnings.append(
                    "The graft reaches up to where the peroneal artery leaves the trunk: no pedicle "
                    "is left above it. Lower the graft."
                )
            else:
                lines.append(
                    f"Pedicle: {'about' if seen else 'at least'} {length:.0f} mm of peroneal artery from "
                    f"{'its origin' if seen else 'the top of the scan'} down to the graft's top cut, before "
                    "any freed from the bone below that."
                )
    lines.append(
        "Followed by the contrast in each slice: a guide to the angiogram, not a reading of it. "
        "The radiologist confirms the runoff."
    )
    return lines, warnings


def perforator_s(fibula, perforator: Perforator) -> float:
    """A perforator's height up the fibula from its distal end, mm."""
    return float(fibula.length_mm) - float(perforator.below_head_mm)


def perforator_report(plan, fibula, perforators: list[Perforator]) -> tuple[list[str], list[str]]:
    """Where each perforator is against the plan's cuts: findings, and warnings."""
    lines: list[str] = []
    warnings: list[str] = []
    if plan is None or fibula is None:
        return lines, warnings
    pieces = plan.pieces_up_the_leg()
    cuts = sorted({round(h, 3) for p in pieces for h in (p.s_distal, p.s_proximal)})
    low, high = plan.harvest_mm
    for n, perforator in enumerate(perforators, 1):
        s = perforator_s(fibula, perforator)
        name = f"Perforator {n}, {perforator.below_head_mm:.0f} mm below the head"
        if not 0.0 <= s <= fibula.length_mm:
            warnings.append(f"{name}, is off the fibula as found ({fibula.length_mm:.0f} mm long).")
            continue
        nearest = min(abs(s - c) for c in cuts) if cuts else np.inf
        on = next((p for p in pieces if p.s_distal <= s <= p.s_proximal), None)
        lower = max((p for p in pieces if p.s_proximal < s), key=lambda p: p.s_proximal, default=None)
        upper = min((p for p in pieces if p.s_distal > s), key=lambda p: p.s_distal, default=None)
        if on is not None:
            lines.append(f"{name}: on piece {on.number}, {nearest:.0f} mm from its nearest cut.")
        elif low <= s <= high and lower is not None and upper is not None:
            warnings.append(
                f"{name}: in the bone taken out between pieces {lower.number} and {upper.number}."
            )
        elif low <= s <= high:
            lines.append(f"{name}: at the end of the graft, where its end cut leans.")
        elif s > high:
            lines.append(f"{name}: {s - high:.0f} mm above the graft's top cut.")
        else:
            lines.append(f"{name}: {low - s:.0f} mm below the graft's lowest cut.")
        if nearest < perforator.spread_mm and low - perforator.spread_mm <= s <= high + perforator.spread_mm:
            warnings.append(
                f"A cut is {nearest:.0f} mm from perforator {n}, within the {perforator.spread_mm:.0f} mm "
                "it may be off: slide the graft, or the cut may meet it."
            )
    return lines, warnings


def perforator_point(fibula, perforator: Perforator) -> np.ndarray:
    """Where a perforator leaves the septum: behind the fibula, on its outer side."""
    s = float(np.clip(perforator_s(fibula, perforator), 0.0, fibula.length_mm))
    axis = fibula.axis_at(s)
    back = np.array([0.0, 1.0, 0.0])  # patient posterior
    back = back - float(back @ axis) * axis
    back = back / max(float(np.linalg.norm(back)), 1e-9)
    out = back + fibula.lateral_at(s)
    out = out / max(float(np.linalg.norm(out)), 1e-9)
    radius = float(np.interp(s, fibula.s, fibula.radius_mm)) if len(fibula.radius_mm) else 7.0
    return fibula.point_at(s) + (radius + 4.0) * out
