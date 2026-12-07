"""Putting a plate on the jaw without being told where, and saying if it will do.

Given only the jaw, the arch curve, any planned resection and a plate, this
works out where that plate belongs, which holes to put screws in, and whether
the plate is applicable at all.

**The route.** A reconstruction plate runs along the outer face of the jaw, its edge
flush with the lower border, clear of the tooth roots and the nerve above it, and up
the posterior border of the ramus to the condylar neck. At each station of the
arch curve the bone's section is read for its lower border and its outer face at
that height. The route stops at each neck: a plate does not lie on a condylar head.
Round the angle of the jaw it turns no tighter than the plate can be bent in its own
plane, so there, and only there, it leaves the border by as little as that allows.

**The course.** With a resection, the plate starts at the neck nearer the resection
and runs along the route, across the gap, to a few holes past the far cut: enough
screws in sound bone there and no more. What is left of the stock is cut off. A
plate that cannot reach that far is centred on the resection instead, and says so.

**The position.** With no resection, or if asked for, the plate's holes are walked
along the route at the plate's own spacing, sliding it along the jaw and trying it
each way round. A position is scored on how evenly it holds the bone either side
of the resection, on how little bending in the plane of the plate it asks for
(which is what finds the angle of the jaw for a preformed angle plate, and the
right side for a left or right one), and on keeping every hole on the jaw.

**Dragged or slid.** The operator can take the plate and drag it along the jaw, or
slide it with a slider: it is then centred where it was left, on the same route, the
same way round, and stays there when the cuts or the jaw change, until it is placed
automatically again. The slider runs between the two places where the plate's end hole
reaches an end of the route, and reads in millimetres along the bone from the midline.

**The screws.** Next to a cut, a screw needs bone round it: holes too close to
the cut, over the gap, off the bone or facing it badly get none. Of the rest,
the nearest few on each side of the resection are the ones recommended.

**The verdict.** Good, caution or not applicable, with the reasons in words.

Everything is in millimetres on patient coordinates. No Qt or VTK here: the
surface is given as its vertices, and the projector as an object.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .plate_bend import _gaussian, _walk_chain

#: The plate's lower edge stands this far above the jaw's lower border, mm: flush with
#: it, as the AO describes a load-bearing plate, short of overhanging its rounded edge.
LOWER_BORDER_MARGIN_MM = 0.5
#: Stations of the route along the curve, and half the slice each reads, mm.
ROUTE_STEP_MM = 1.0
SECTION_HALF_MM = 1.2
#: Within this of the curve in the section's plane, the bone is this part of the
#: jaw and not the far side of the arch, mm.
SECTION_REACH_MM = (28.0, 50.0)
#: Smoothing of the route, mm: a plate does not follow a bump this short.
ROUTE_SMOOTH_MM = 5.0
#: Rounding off a turn sharper than the plate can take: passes at most, and the length
#: either side of a point the turn is measured over, mm: about half a bridge's spacing.
TURN_CAP_PASSES = 400
TURN_SPAN_MM = 4.0
#: A gap this wide in a section of the jaw parts two pieces of bone, as the notch
#: parts the neck from the coronoid process, mm.
SECTION_GAP_MM = 3.0
#: How deep into the ramus from each end of the curve the search for the neck
#: starts, and how near the end it stops, mm.
NECK_SEARCH_MM = (36.0, 3.0)
#: Smoothing of the sections read for the neck, mm.
NECK_SMOOTH_MM = 1.5
#: The neck is narrower than the ramus below it by at least this share, and the head
#: above it wider by at least this share.
NECK_NARROWING = 0.25
NECK_HEAD_RISE = 0.08
#: Where no neck can be read, the route stops this far from the end of the curve, mm.
NECK_FALLBACK_MM = 14.0
#: How far below the neck a plate wider than it may have to stop, mm.
NECK_WALK_MM = 14.0
#: A screw needs this much bone between it and a cut, along the jaw, mm.
MIN_CUT_MARGIN_MM = 5.0
#: Screws recommended on each side of a resection, and the fewest acceptable.
SCREWS_PER_SIDE = 4
MIN_SCREWS_PER_SIDE = 3
#: With no resection, screws recommended at each end.
SCREWS_AT_END = 3
#: Beyond this from the bone a hole holds nothing, mm.
OFF_BONE_MM = 3.0
#: A gap this large under a hole is worth saying, mm.
GAP_CAUTION_MM = 1.5
#: A screw this far off the bone's normal is poor, degrees.
SCREW_ANGLE_MAX_DEG = 35.0
#: A hole with less bone than this under it takes no screw, mm.
MIN_BONE_DEPTH_MM = 4.0
#: The in-plane bending a position asks for is forgiven up to this, degrees.
TURN_FORGIVEN_DEG = 4.0
#: How strongly a position is scored against sliding the plate off centre, per
#: mm squared, against one degree squared of in-plane bending per hole.
OFF_CENTRE_WEIGHT = 0.02
#: In-plane bending above this per hole on a preformed plate means it was made
#: for somewhere else, degrees.
PREFORM_MISMATCH_DEG = 25.0
#: The bone must be at least this share of the plate's width where it lies.
MIN_BONE_HEIGHT_SHARE = 0.9
#: With no resection, the length recommended is at least this, mm.
DEFAULT_LENGTH_MM = 60.0
#: Dragging off the jaw: of the route's stations about this near the line of sight,
#: those of the run nearest the eye (as deep as the first, give or take a jaw's
#: thickness) are meant, and of them the nearest the line, mm.
RAY_SLACK_MM = 3.0
RAY_DEPTH_MM = 12.0
#: A plate turning more than this in its own plane has a preformed shape, degrees.
PREFORM_MIN_DEG = 8.0
#: How far along the route, and how, a preformed plate is tried from the neck, mm.
PREFORM_SLIDE_MM = 30.0

GOOD, CAUTION, BAD = "good", "caution", "bad"
SCREW, SPARE, SKIP, NO_BONE = "screw", "spare", "skip", "no bone"


@dataclass
class JawRoute:
    """Where a plate of a given width lies along the jaw."""

    s: np.ndarray  # arc positions on the arch curve, mm
    points: np.ndarray  # on the outer face of the bone
    outward: np.ndarray  # away from the bone
    bone_height_mm: np.ndarray  # lower border to top of that run of bone there
    valid: np.ndarray  # whether the section at this station was read
    #: Arc positions of the narrowest part of each condylar neck, where they could
    #: be read: the route itself stops at or below them.
    necks_mm: tuple[float | None, float | None] = (None, None)


@dataclass
class Placement:
    """Where along the route a plate's holes land."""

    positions: np.ndarray  # route sample position of each hole
    arcs_mm: np.ndarray  # arc position on the curve of each hole
    points: np.ndarray  # route point at each hole
    outward: np.ndarray
    reversed: bool
    holes_before: int  # sound holes before the resection
    holes_after: int
    turn_needed_deg: float  # worst in-plane bend this position asks for
    off_route: int  # holes past the ends of the route
    score: float


@dataclass
class Course:
    """A plate's run from the neck: which holes of the stock stay, and where they land."""

    placement: Placement
    first: int  # the first hole of the stock kept, from 0
    count: int  # how many holes are kept
    holes_past: int  # sound holes past the far cut
    neck_at_route_end: bool  # the neck it starts from is at the end of the route


@dataclass
class HoleAdvice:
    index: int  # 0-based, in the plate's own hole order
    state: str  # SCREW, SPARE, SKIP or NO_BONE
    why: str = ""
    bone_depth_mm: float = float("nan")  # along the screw's line, first bone to last
    gap_mm: float = float("nan")


@dataclass
class PlateVerdict:
    level: str
    headline: str
    reasons: list[str] = field(default_factory=list)
    holes: list[HoleAdvice] = field(default_factory=list)
    #: Suggested other length, in holes, when that would answer it.
    suggested_holes: int | None = None
    #: What was done with the plate that is worth knowing, good or bad.
    notes: list[str] = field(default_factory=list)


def jaw_route(
    vertices: np.ndarray, frames, plate_width_mm: float, max_turn_deg_per_mm: float | None = None
) -> JawRoute | None:
    """The line along the jaw a plate of this width lies on; None if there is none.

    ``max_turn_deg_per_mm`` is how sharply the plate may turn in its own plane: where
    the border turns faster, at the angle of the jaw, the route rounds it off.
    """
    vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
    if len(vertices) < 100:
        return None
    stations = np.arange(float(frames.s[0]), float(frames.s[-1]) + 1e-9, ROUTE_STEP_MM)
    centre = frames.points.mean(axis=0)
    points = np.zeros((len(stations), 3))
    outward = np.zeros((len(stations), 3))
    height = np.zeros(len(stations))
    breadth = np.zeros(len(stations))
    valid = np.zeros(len(stations), dtype=bool)
    previous = None
    for i, s in enumerate(stations):
        tangent, up, binormal = frames.frame_at(float(s))
        at = frames.point_at(float(s))
        side = binormal if float((at - centre) @ binormal) >= 0.0 else -binormal
        if previous is not None and float(side @ previous) < 0.0:
            side = -side
        previous = side
        rel = vertices - at
        slab = np.abs(rel @ tangent) < SECTION_HALF_MM
        if slab.sum() < 12:
            continue
        rel = rel[slab]
        u = rel @ up
        b = rel @ side
        near = (np.abs(b) < SECTION_REACH_MM[0]) & (np.abs(u) < SECTION_REACH_MM[1])
        if near.sum() < 12:
            continue
        u, b = u[near], b[near]
        low, high = float(np.percentile(u, 1.0)), float(np.percentile(u, 99.0))
        # The run of bone up from the lower border. Above the notch the coronoid
        # process is in the same slab, across a gap, and is no part of it.
        ordered = np.sort(u[u >= low])
        gaps = np.flatnonzero(np.diff(ordered) > SECTION_GAP_MM)
        if len(gaps):
            high = min(high, float(ordered[gaps[0]]))
        level = low + LOWER_BORDER_MARGIN_MM + 0.5 * float(plate_width_mm)
        level = min(level, 0.5 * (low + high) if high - low < float(plate_width_mm) else level)
        band = np.abs(u - level) < 1.5
        if band.sum() < 3:
            continue
        face = float(b[band].max())
        points[i] = at + level * up + face * side
        outward[i] = side
        height[i] = high - low
        inside = (u >= low) & (u <= high)
        breadth[i] = float(np.ptp(b[inside])) if inside.any() else 0.0
        valid[i] = True
    if valid.sum() < 10:
        return None
    # Where a section could not be read the neighbours carry the line across.
    known = np.flatnonzero(valid)
    keep = np.arange(known[0], known[-1] + 1)
    for c in range(3):
        points[:, c] = np.interp(np.arange(len(stations)), known, points[known, c])
        outward[:, c] = np.interp(np.arange(len(stations)), known, outward[known, c])
    height = np.interp(np.arange(len(stations)), known, height[known])
    breadth = np.interp(np.arange(len(stations)), known, breadth[known])
    sigma = ROUTE_SMOOTH_MM / ROUTE_STEP_MM
    smooth = _gaussian(points[keep], sigma)
    faces = _gaussian(outward[keep], sigma)
    faces = faces / np.maximum(np.linalg.norm(faces, axis=1, keepdims=True), 1e-9)
    if max_turn_deg_per_mm is not None and max_turn_deg_per_mm > 0.0:
        smooth = capped_turning(smooth, faces, float(max_turn_deg_per_mm))
    s_kept, height_kept = stations[keep], height[keep]
    size = _gaussian((height_kept * breadth[keep])[:, None], NECK_SMOOTH_MM / ROUTE_STEP_MM).ravel()
    lo, neck_lo = _neck_end(s_kept, height_kept, size, float(plate_width_mm), False)
    hi, neck_hi = _neck_end(s_kept, height_kept, size, float(plate_width_mm), True)
    if hi - lo < 10:
        # A jaw too short to read: it is all route.
        lo, hi, neck_lo, neck_hi = 0, len(s_kept) - 1, None, None
    span = np.arange(lo, hi + 1)
    return JawRoute(s_kept[span], smooth[span], faces[span], height_kept[span], valid[keep][span], (neck_lo, neck_hi))


def in_plane_turning(points: np.ndarray, outward: np.ndarray, span: int = 1) -> np.ndarray:
    """How fast a line turns in the plane its faces lie in, degrees per mm: the turn a
    plate laid along it would need in its own plane. Measured over ``span`` samples
    either side of each point, from the ``span``-th to the ``span``-th from the end."""
    points = np.asarray(points, dtype=float)
    k = max(int(span), 1)
    if len(points) < 2 * k + 1:
        return np.zeros(0)
    a = points[k:-k] - points[: -2 * k]
    b = points[2 * k :] - points[k:-k]
    n = np.asarray(outward, dtype=float)[k:-k]
    a = a - np.einsum("ij,ij->i", a, n)[:, None] * n
    b = b - np.einsum("ij,ij->i", b, n)[:, None] * n
    turn = np.arctan2(np.einsum("ij,ij->i", np.cross(a, b), n), np.einsum("ij,ij->i", a, b))
    length = 0.5 * (np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1))
    return np.degrees(np.abs(turn)) / np.maximum(length, 1e-9)


def capped_turning(points: np.ndarray, outward: np.ndarray, max_turn_deg_per_mm: float) -> np.ndarray:
    """``points`` rounded off only where they turn faster than a plate can, in its own
    plane, over the length a plate's bridge has to turn in. Elsewhere they are left
    exactly as they were."""
    p = np.asarray(points, dtype=float).copy()
    n = np.asarray(outward, dtype=float)
    k = max(int(round(TURN_SPAN_MM / ROUTE_STEP_MM)), 1)
    if len(p) < 2 * k + 3:
        return p
    for _ in range(TURN_CAP_PASSES):
        rate = in_plane_turning(p, n, k)
        over = np.zeros(len(p))
        over[k:-k] = rate > max_turn_deg_per_mm
        if not over.any():
            break
        # Eased in and out over a little more than the sharp turn, so the rounding
        # leaves no kink of its own where it starts and stops.
        weight = np.clip(3.0 * _gaussian(over[:, None], k)[:, 0], 0.0, 1.0)
        weight[0] = weight[-1] = 0.0
        moved = _gaussian(p, 0.5 * k) - p
        # Within the plane of the plate only: off it the plate is seated on the bone.
        moved -= np.einsum("ij,ij->i", moved, n)[:, None] * n
        p += weight[:, None] * moved
    return p


def _neck_end(s: np.ndarray, height: np.ndarray, size: np.ndarray, plate_width: float, at_high_end: bool):
    """Where the route stops at one end, ``(index, arc of the neck or None)``.

    Coming up the ramus the section narrows to the neck and widens again into the
    head: the neck is the first narrowest place on that way up. A plate wider than
    the neck stops a little below it, where the bone is as wide as the plate.
    """
    count = len(s)
    index = np.arange(count)
    # Station numbers from deep in the ramus towards the end of the curve.
    distance = (s[-1] - s) if at_high_end else (s - s[0])
    way = index[(distance <= NECK_SEARCH_MM[0]) & (distance >= NECK_SEARCH_MM[1])]
    way = way if at_high_end else way[::-1]
    neck = None
    if len(way):
        best = int(way[0])
        for k in way:
            k = int(k)
            if size[k] < size[best]:
                best = k
            elif size[k] > (1.0 + NECK_HEAD_RISE) * size[best]:
                if size[way[0]] > (1.0 + NECK_NARROWING) * size[best]:
                    neck = best
                    break
    if neck is None:
        fallback = int(np.argmin(np.abs(distance - NECK_FALLBACK_MM)))
        return fallback, None
    stop = neck
    inward = -1 if at_high_end else 1
    for _ in range(int(round(NECK_WALK_MM / ROUTE_STEP_MM))):
        if height[stop] >= plate_width:
            break
        if not 0 <= stop + inward < count:
            break
        stop += inward
    return stop, float(s[neck])


def plate_turns(centres: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """A plate's own bend in its plane at each inner hole, degrees, signed."""
    centres = np.asarray(centres, dtype=float).reshape(-1, 3)
    axes = np.asarray(axes, dtype=float).reshape(-1, 3)
    return _signed_turns(centres, axes)


def _signed_turns(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return np.zeros(0)
    chords = np.diff(points, axis=0)
    chords = chords / np.maximum(np.linalg.norm(chords, axis=1, keepdims=True), 1e-9)
    a, b = chords[:-1], chords[1:]
    n = normals[1:-1]
    return np.degrees(np.arctan2(np.einsum("ij,ij->i", np.cross(a, b), n), np.einsum("ij,ij->i", a, b)))


def place_chain(
    route: JawRoute,
    spacings: np.ndarray,
    own_turns: np.ndarray,
    defect: tuple[float, float] | None = None,
    min_holes: int = MIN_SCREWS_PER_SIDE,
    centre_at: float | None = None,
    reverse: bool | None = None,
) -> Placement | None:
    """The best place on ``route`` for a plate with these holes.

    ``defect`` is the arc span of the resection on the same curve as
    ``route.s``. A plate's hole order is kept: walking backwards along the route
    is the plate turned end for end, with its face still outward.

    ``centre_at``, an arc position on the same curve, is where the operator dragged
    the plate's middle to: it is centred there, or as near as it can be with every hole
    on the route, and ``reverse``, if given, keeps it the way round it was.
    """
    spacings = np.asarray(spacings, dtype=float).ravel()
    samples = len(route.s)
    if samples < 2:
        return None
    index = np.arange(samples)
    if centre_at is not None:
        wanted = float(np.interp(float(centre_at), route.s, index))
    elif defect is not None:
        wanted = float(np.interp(0.5 * (defect[0] + defect[1]), route.s, index))
    else:
        wanted = 0.5 * (samples - 1)
    length = float(spacings.sum())
    best = None
    for way in (False, True) if reverse is None else (bool(reverse),):
        points = route.points[::-1] if way else route.points
        centre_wanted = samples - 1 - wanted if way else wanted
        along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        room = float(along[-1]) - length
        if room <= 0:
            # Longer than the jaw: centred, its ends running straight on past the route's.
            starts = [0.5 * room]
        elif centre_at is not None:
            starts = [_start_centred(points, spacings, centre_wanted)]
        else:
            # Slide through everywhere the plate lies wholly on the route.
            last_start = _last_start(points, spacings)
            starts = np.arange(0.0, last_start + 1e-9, 2.0)
        for start in starts:
            placed = _chain_at(route, way, float(start), spacings, own_turns, defect, min_holes, centre_wanted)
            if best is None or placed.score < best.score:
                best = placed
    return best


def slide_range(route: JawRoute, spacings: np.ndarray, reverse: bool = False) -> tuple[float, float] | None:
    """How far a plate with its holes ``spacings`` apart can slide along ``route``, every
    hole on it, ``reverse`` round: the arc positions, on the same curve as ``route.s``,
    of its middle at either end. None if it is as long as the route, and cannot slide."""
    spacings = np.asarray(spacings, dtype=float).ravel()
    samples = len(route.s)
    if samples < 2 or not len(spacings):
        return None
    points = route.points[::-1] if reverse else route.points
    arcs = route.s[::-1] if reverse else route.s
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    room = float(along[-1]) - float(spacings.sum())
    if room <= 0:
        return None
    index = np.arange(samples)
    ends = []
    for start in (0.0, _last_start(points, spacings)):
        positions = _walk_chain(points, start, spacings, ROUTE_STEP_MM)
        ends.append(float(np.interp(0.5 * (positions[0] + positions[-1]), index, arcs)))
    return min(ends), max(ends)


def end_for_end(route: JawRoute, placement: Placement) -> Placement:
    """The same placement with the plate turned end for end: its holes numbered from
    the other end, on the same places. Only a plate the same both ways round, straight
    and evenly spaced, lies the same turned, so only such a plate should be."""
    last = len(route.s) - 1
    return replace(
        placement,
        positions=last - np.asarray(placement.positions, dtype=float)[::-1],
        arcs_mm=np.asarray(placement.arcs_mm)[::-1].copy(),
        points=np.asarray(placement.points)[::-1].copy(),
        outward=np.asarray(placement.outward)[::-1].copy(),
        reversed=not placement.reversed,
    )


def placement_centre(route: JawRoute, placement: Placement) -> float:
    """Where a placed plate's middle is: the arc position, on the same curve as
    ``route.s``, that ``place_chain`` is given as ``centre_at`` to put it there again."""
    arcs = route.s[::-1] if placement.reversed else route.s
    middle = 0.5 * (float(placement.positions[0]) + float(placement.positions[-1]))
    return float(np.interp(middle, np.arange(len(arcs)), arcs))


def route_along(route: JawRoute) -> np.ndarray:
    """How far along the bone each station of ``route`` is from its first, mm: the way a
    plate on it travels, longer than the arch curve's own round the outside of a bend."""
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(route.points, axis=0), axis=1))])


def route_midline(route: JawRoute, point, normal) -> float:
    """The arc position where ``route`` crosses the midline, the plane through ``point``
    square to ``normal``: between its stations, the crossing nearest its middle; its
    middle if it does not cross."""
    side = (route.points - np.asarray(point, dtype=float)) @ np.asarray(normal, dtype=float)
    middle = len(side) // 2
    crossings = np.flatnonzero(np.sign(side[:-1]) * np.sign(side[1:]) <= 0)
    if not len(crossings):
        return float(route.s[middle])
    i = int(crossings[np.argmin(np.abs(crossings - middle))])
    step = float(side[i + 1] - side[i])
    t = 0.5 if abs(step) < 1e-12 else float(np.clip(-side[i] / step, 0.0, 1.0))
    return float(route.s[i] + t * (route.s[i + 1] - route.s[i]))


def route_position(route: JawRoute, point=None, ray=None) -> float | None:
    """The arc position on ``route`` that the operator points at, dragging the plate:
    of the station nearest ``point``, the jaw under the cursor; or, when the cursor is
    off the jaw, of the station nearest the line of sight ``ray`` = ``(eye, direction)``,
    the nearest the eye of those about as near it. None if there is nothing to go on."""
    if len(route.s) == 0:
        return None
    if point is not None:
        point = np.asarray(point, dtype=float)
        return float(route.s[int(np.argmin(np.linalg.norm(route.points - point, axis=1)))])
    if ray is None:
        return None
    eye, direction = (np.asarray(v, dtype=float) for v in ray)
    direction = direction / max(float(np.linalg.norm(direction)), 1e-12)
    rel = route.points - eye
    depth = rel @ direction
    off = np.linalg.norm(rel - depth[:, None] * direction, axis=1)
    near = np.flatnonzero(off <= float(off.min()) + RAY_SLACK_MM)
    front = near[depth[near] <= float(depth[near].min()) + RAY_DEPTH_MM]
    return float(route.s[front[int(np.argmin(off[front]))]])


def _last_start(points: np.ndarray, spacings: np.ndarray) -> float:
    """The furthest route sample a chain of holes can start at with its last hole still
    on the route. Its holes are straight ``spacings`` apart, chords of a route that
    curves: the chain takes a little more of the route than its spacings add up to."""
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    end = len(points) - 1
    start = float(np.interp(float(along[-1]) - float(np.sum(spacings)), along, np.arange(len(points))))
    for _ in range(8):
        over = float(_walk_chain(points, start, spacings, ROUTE_STEP_MM)[-1]) - end
        if over <= 0.0:
            break
        start = max(start - over - 1e-3, 0.0)
    return start


def _start_centred(points: np.ndarray, spacings: np.ndarray, centre: float) -> float:
    """The route sample a chain of holes starts at, for its middle to be at sample
    ``centre``, or as near as it can be with the chain on the route."""
    last_start = _last_start(points, spacings)
    start = float(np.clip(centre - 0.5 * float(spacings.sum()) / ROUTE_STEP_MM, 0.0, last_start))
    for _ in range(6):
        positions = _walk_chain(points, start, spacings, ROUTE_STEP_MM)
        moved = float(np.clip(start + centre - 0.5 * (positions[0] + positions[-1]), 0.0, last_start))
        if abs(moved - start) < 0.02:
            break
        start = moved
    return start


def _chain_at(route, way: bool, start: float, spacings, own_turns, defect, min_holes, centre_wanted) -> Placement:
    """The plate's holes walked along the route from sample ``start``, ``way`` round,
    and what that position costs."""
    samples = len(route.s)
    points = route.points[::-1] if way else route.points
    faces = route.outward[::-1] if way else route.outward
    arcs = route.s[::-1] if way else route.s
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    if float(along[-1]) - float(spacings.sum()) > 0:
        positions = _walk_chain(points, start, spacings, ROUTE_STEP_MM)
    else:
        wanted_along = np.concatenate([[0.0], np.cumsum(spacings)]) + start
        positions = np.interp(wanted_along, along, np.arange(samples))
        positions[wanted_along < 0.0] = wanted_along[wanted_along < 0.0] / ROUTE_STEP_MM
        beyond = wanted_along > along[-1]
        positions[beyond] = samples - 1 + (wanted_along[beyond] - along[-1]) / ROUTE_STEP_MM
    index = np.arange(samples)
    hole_points = np.column_stack([np.interp(positions, index, points[:, c]) for c in range(3)])
    before_route, after_route = positions < 0.0, positions > samples - 1
    step_back = (points[0] - points[1]) / max(float(np.linalg.norm(points[0] - points[1])), 1e-9)
    step_on = (points[-1] - points[-2]) / max(float(np.linalg.norm(points[-1] - points[-2])), 1e-9)
    hole_points[before_route] += -positions[before_route, None] * ROUTE_STEP_MM * step_back
    hole_points[after_route] += (positions[after_route, None] - (samples - 1)) * ROUTE_STEP_MM * step_on
    hole_faces = np.column_stack([np.interp(positions, index, faces[:, c]) for c in range(3)])
    hole_faces = hole_faces / np.maximum(np.linalg.norm(hole_faces, axis=1, keepdims=True), 1e-9)
    hole_arcs = np.interp(positions, index, arcs)
    off = int(np.count_nonzero((positions < 0.0) | (positions > samples - 1)))
    turns = _signed_turns(hole_points, hole_faces)
    excess = np.abs(turns - own_turns[: len(turns)]) if len(turns) == len(own_turns) else np.abs(turns)
    worst = float(excess.max()) if len(excess) else 0.0
    cost = float((np.maximum(excess - TURN_FORGIVEN_DEG, 0.0) ** 2).sum())
    cost += 500.0 * off
    before, after = 0, 0
    if defect is not None:
        before = int(np.count_nonzero(hole_arcs < defect[0] - MIN_CUT_MARGIN_MM))
        after = int(np.count_nonzero(hole_arcs > defect[1] + MIN_CUT_MARGIN_MM))
        short = max(min_holes - before, 0) + max(min_holes - after, 0)
        cost += 2000.0 * short + 8.0 * float(before - after) ** 2
    centre = 0.5 * (positions[0] + positions[-1])
    cost += OFF_CENTRE_WEIGHT * float(centre - centre_wanted) ** 2
    return Placement(
        positions=positions,
        arcs_mm=hole_arcs,
        points=hole_points,
        outward=hole_faces,
        reversed=way,
        holes_before=before,
        holes_after=after,
        turn_needed_deg=worst,
        off_route=off,
        score=cost,
    )


def _is_preformed(own_turns: np.ndarray) -> bool:
    return bool(len(own_turns) and float(np.abs(own_turns).max()) > PREFORM_MIN_DEG)


def course_from_neck(
    route: JawRoute,
    spacings: np.ndarray,
    own_turns: np.ndarray,
    defect: tuple[float, float],
    min_holes: int = MIN_SCREWS_PER_SIDE,
    keep_all: bool = False,
) -> Course | None:
    """The plate from the neck nearer ``defect`` to a little past its far cut.

    Holes are kept up to the ``SCREWS_PER_SIDE``th sound hole past the far cut; the
    rest of the stock is for cutting off, unless ``keep_all``. A straight plate just
    starts at the neck. A preformed one is tried either way round, starting at any of
    its holes and sliding up to ``PREFORM_SLIDE_MM`` along the route, so its shape
    lands where the jaw has that shape. None if the plate cannot get past the cut.
    """
    spacings = np.asarray(spacings, dtype=float).ravel()
    own_turns = np.asarray(own_turns, dtype=float).ravel()
    holes = len(spacings) + 1
    samples = len(route.s)
    neck_at_end = float(route.s[-1]) - float(defect[1]) < float(defect[0]) - float(route.s[0])
    points = route.points[::-1] if neck_at_end else route.points
    faces = route.outward[::-1] if neck_at_end else route.outward
    arcs = route.s[::-1] if neck_at_end else route.s
    index = np.arange(samples)
    preformed = _is_preformed(own_turns)
    if neck_at_end:
        past_cut = lambda a: a < float(defect[0]) - MIN_CUT_MARGIN_MM  # noqa: E731
    else:
        past_cut = lambda a: a > float(defect[1]) + MIN_CUT_MARGIN_MM  # noqa: E731

    best = None
    slides = np.arange(0.0, PREFORM_SLIDE_MM + 1e-6, 2.0) / ROUTE_STEP_MM if preformed else np.zeros(1)
    # (the hole at the neck, and which way round the holes run from it)
    starts = [(i, 1) for i in range(holes)] + [(i, -1) for i in range(holes)] if preformed else [(0, 1)]
    for at_neck, way in starts:
        chain = spacings[at_neck:] if way > 0 else spacings[:at_neck][::-1]
        if len(chain) < 1:
            continue
        if keep_all and at_neck != (0 if way > 0 else holes - 1):
            continue
        for slide in slides:
            if slide >= samples - 1:
                continue
            walked = _walk_chain(points, float(slide), chain, ROUTE_STEP_MM)
            on_route = int(np.count_nonzero(walked < samples - 1 - 1e-3)) if len(walked) else 0
            walked = walked[: max(on_route, 1)]
            hole_arcs = np.interp(walked, index, arcs)
            past = np.flatnonzero(past_cut(hole_arcs))
            if len(past) < min_holes:
                continue
            if keep_all:
                if on_route < len(chain) + 1:
                    continue
                count, reached = len(walked), len(past)
            else:
                reached = min(len(past), SCREWS_PER_SIDE)
                count = int(past[reached - 1]) + 1
            walked = walked[:count]
            hole_points = np.column_stack([np.interp(walked, index, points[:, c]) for c in range(3)])
            hole_faces = np.column_stack([np.interp(walked, index, faces[:, c]) for c in range(3)])
            hole_faces = hole_faces / np.maximum(np.linalg.norm(hole_faces, axis=1, keepdims=True), 1e-9)
            hole_arcs = hole_arcs[:count]
            if way < 0:
                # The holes in the plate's own order, the last one at the neck.
                walked, hole_points, hole_faces, hole_arcs = (a[::-1] for a in (walked, hole_points, hole_faces, hole_arcs))
                first = at_neck - count + 1
            else:
                first = at_neck
            turns = _signed_turns(hole_points, hole_faces)
            wanted = own_turns[first : first + len(turns)] if len(turns) else own_turns[:0]
            excess = np.abs(turns - wanted) if len(wanted) == len(turns) else np.abs(turns)
            worst = float(excess.max()) if len(excess) else 0.0
            cost = float((np.maximum(excess - TURN_FORGIVEN_DEG, 0.0) ** 2).sum())
            cost += 2000.0 * (SCREWS_PER_SIDE - reached) + 0.2 * float(slide) ** 2 + (float(holes - count) if preformed else 0.0)
            if best is None or cost < best.placement.score:
                before = int(np.count_nonzero(hole_arcs < float(defect[0]) - MIN_CUT_MARGIN_MM))
                after = int(np.count_nonzero(hole_arcs > float(defect[1]) + MIN_CUT_MARGIN_MM))
                best = Course(
                    Placement(walked, hole_arcs, hole_points, hole_faces, neck_at_end != (way < 0), before, after, worst, 0, cost),
                    first,
                    count,
                    reached,
                    neck_at_end,
                )
    return best


def recommend_length(route, plates, defect, min_holes: int = MIN_SCREWS_PER_SIDE, from_neck: bool = False):
    """The plate to use of ``plates``: ``(spacings, own_turns, key)`` triples, shortest first.

    The shortest with ``SCREWS_PER_SIDE`` sound holes on each side of a
    resection, else the shortest with the minimum, else the longest. With no
    resection, the shortest of at least ``DEFAULT_LENGTH_MM``. Returns its key.
    With ``from_neck``, those holes are counted past the far cut on a plate running
    from the neck, and what lies beyond them is for cutting off.
    """
    if not plates:
        return None
    if defect is None:
        for spacings, _, key in plates:
            if float(np.sum(spacings)) >= DEFAULT_LENGTH_MM:
                return key
        return plates[-1][2]
    fallback = None
    if from_neck:
        for spacings, own, key in plates:
            course = course_from_neck(route, spacings, own, defect, min_holes)
            if course is None:
                continue
            if course.holes_past >= SCREWS_PER_SIDE:
                return key
            if fallback is None:
                fallback = key
        if fallback is not None:
            return fallback
    for spacings, own, key in plates:
        placed = place_chain(route, spacings, own, defect, min_holes)
        if placed is None or placed.off_route:
            continue
        sides = min(placed.holes_before, placed.holes_after)
        if sides >= SCREWS_PER_SIDE:
            return key
        if sides >= min_holes and fallback is None:
            fallback = key
    return fallback if fallback is not None else plates[-1][2]


def advise_holes(
    arcs_mm,
    gaps_mm,
    screw_angles_deg,
    depths_mm,
    defect: tuple[float, float] | None,
) -> list[HoleAdvice]:
    """What each hole of a seated plate is for."""
    arcs = np.asarray(arcs_mm, dtype=float)
    holes: list[HoleAdvice] = []
    for i, arc in enumerate(arcs):
        gap = float(gaps_mm[i])
        angle = float(screw_angles_deg[i])
        depth = float(depths_mm[i])
        state, why = SPARE, ""
        if defect is not None and defect[0] <= arc <= defect[1]:
            state, why = NO_BONE, "over the resection"
            depth = float("nan")
        elif gap > OFF_BONE_MM or not np.isfinite(gap):
            state, why = NO_BONE, f"stands {gap:.1f} mm off the bone" if np.isfinite(gap) else "no bone under it"
            depth = float("nan")
        elif defect is not None and min(abs(arc - defect[0]), abs(arc - defect[1])) < MIN_CUT_MARGIN_MM:
            state, why = SKIP, f"under {MIN_CUT_MARGIN_MM:.0f} mm from the cut"
        elif not depth >= MIN_BONE_DEPTH_MM:
            state, why = SKIP, "too little bone under it" if np.isfinite(depth) else "no bone under it"
        elif angle > SCREW_ANGLE_MAX_DEG:
            state, why = SKIP, f"screw would run {angle:.0f}° off the bone"
        holes.append(HoleAdvice(i, state, why, depth, gap))

    def choose(indices, count):
        chosen = 0
        for i in indices:
            if holes[i].state == SPARE:
                holes[i].state = SCREW
                chosen += 1
                if chosen == count:
                    break

    n = len(holes)
    order = np.argsort(arcs)
    if defect is None:
        choose(order, SCREWS_AT_END)
        choose(order[::-1], SCREWS_AT_END)
    else:
        before = [int(i) for i in order if arcs[i] < defect[0]]
        after = [int(i) for i in order if arcs[i] > defect[1]]
        # Outward from each cut.
        choose(before[::-1], SCREWS_PER_SIDE)
        choose(after, SCREWS_PER_SIDE)
    assert len(holes) == n
    return holes


def _plural(count: int, word: str = "hole") -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def judge_plate(
    holes: list[HoleAdvice],
    arcs_mm,
    defect: tuple[float, float] | None,
    jaw_arc: tuple[float, float] | None,
    placement: Placement | None = None,
    route: JawRoute | None = None,
    plate_width_mm: float = 0.0,
    bend_problems=(),
    other_cautions=(),
    is_preformed: bool = False,
    hole_count: int = 0,
    longer_holes: int | None = None,
    notes=(),
) -> PlateVerdict:
    """Whether this plate will do here, in plain words."""
    arcs = np.asarray(arcs_mm, dtype=float)
    fatal: list[str] = []
    caution: list[str] = []
    suggested = None
    screws = [h for h in holes if h.state == SCREW]
    if defect is not None:
        order = {h.index: arcs[h.index] for h in holes}
        before = [h for h in screws if order[h.index] < defect[0]]
        after = [h for h in screws if order[h.index] > defect[1]]
        if jaw_arc is not None and (defect[0] <= jaw_arc[0] + 1.0 or defect[1] >= jaw_arc[1] - 1.0):
            fatal.append(
                "The resection runs through to the condyle: there is no bone beyond it to "
                "fix this plate to. It needs a second cut, or a plate with a condylar head."
            )
        fewest = min(len(before), len(after))
        if not fatal and fewest < MIN_SCREWS_PER_SIDE:
            held = "No screw" if fewest == 0 else f"Only {_plural(fewest, 'screw')}"
            fatal.append(
                f"{held} can hold on the bone on one side of the resection; "
                f"at least {MIN_SCREWS_PER_SIDE} are needed on each side."
            )
            suggested = longer_holes
        elif not fatal and fewest < SCREWS_PER_SIDE:
            caution.append(
                f"{_plural(fewest, 'screw')} on the bone on one side of the resection; "
                f"{SCREWS_PER_SIDE} are better."
            )
            suggested = longer_holes
    elif len(screws) < 2 * MIN_SCREWS_PER_SIDE:
        fatal.append(
            f"Only {_plural(len(screws), 'screw')} can hold on the bone along this plate's route."
        )

    fatal.extend(bend_problems)

    if placement is not None:
        if placement.off_route:
            fatal.append(
                f"This plate is longer than the jaw: {_plural(placement.off_route)} would run past its ends."
            )
        elif is_preformed and placement.turn_needed_deg > PREFORM_MISMATCH_DEG:
            fatal.append(
                f"This plate's preformed shape does not suit this site: it would need "
                f"{placement.turn_needed_deg:.0f}° of bending in its own plane. Try the other side's "
                "plate, or a straight one."
            )
        if route is not None and plate_width_mm > 0.0:
            heights = np.interp(placement.arcs_mm, route.s, route.bone_height_mm)
            sound = [
                heights[h.index]
                for h in holes
                if h.state in (SCREW, SPARE) and h.index < len(heights)
            ]
            if sound and min(sound) < MIN_BONE_HEIGHT_SHARE * plate_width_mm:
                fatal.append(
                    f"The jaw is only {min(sound):.0f} mm tall where this {plate_width_mm:.0f} mm "
                    "wide plate lies; the plate would hang over it."
                )

    off_bone = [h for h in holes if h.state == NO_BONE and "off the bone" in h.why]
    if off_bone:
        caution.append(
            f"{_plural(len(off_bone))} stand clear of the bone: cut the plate shorter if they are at its end."
        )
    gaps = [h for h in holes if h.state in (SCREW, SPARE) and h.gap_mm > GAP_CAUTION_MM]
    if gaps:
        caution.append(
            f"{_plural(len(gaps))} sit over {GAP_CAUTION_MM:.1f} mm off the bone, "
            f"worst {max(h.gap_mm for h in gaps):.1f} mm."
        )
    caution.extend(other_cautions)

    if fatal:
        headline = "Not applicable"
        level = BAD
    elif caution:
        headline = "Usable, with care"
        level = CAUTION
    else:
        headline = "Applicable"
        level = GOOD
    return PlateVerdict(level, headline, fatal + caution, holes, suggested, list(notes))
