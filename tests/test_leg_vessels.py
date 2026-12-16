"""Following the calf's arteries in a CT angiogram of the legs, on the leg phantom."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from make_leg_phantom import LegSpec, _section_distance, fibula_radius, make_leg_phantom
from mandiplan.geometry.fibula import find_fibulae
from mandiplan.geometry.leg_vessels import (
    BONE_REACH_MM,
    MIN_RUN_MM,
    SEARCH_MM,
    Perforator,
    _follow,
    _join,
    _Spot,
    arteries_report,
    find_leg_arteries,
    pedicle_mm,
    perforator_point,
    perforator_report,
)
from mandiplan.geometry.volume import Volume

ANGIOGRAM = dict(artery_hu=320.0, noise_hu=30.0)


def _found(spec: LegSpec, contrast_hu: float = 150.0):
    volume = make_leg_phantom(spec)
    (fibula,) = find_fibulae(volume)
    return fibula, find_leg_arteries(volume, fibula, 200.0, contrast_hu)


def _off_line_mm(spec: LegSpec, fibula, artery, name: str) -> np.ndarray:
    """How far the artery as followed strays from the phantom's, where it has one."""
    off = []
    for p in artery.points:
        truth = spec.artery_centre(name, fibula.side, p[2])
        if truth is None and name == "posterior tibial":
            truth = spec.artery_centre("trunk", fibula.side, p[2])
        if truth is not None:
            off.append(float(np.hypot(*(p[:2] - truth))))
    return np.array(off)


def _s(fibula, z: float) -> float:
    """Height ``z`` as a distance up the fibula as found."""
    return float(np.interp(z, fibula.points[:, 2], fibula.s))


def test_a_plain_ct_shows_no_artery_and_says_so():
    fibula, found = _found(LegSpec(side="right", noise_hu=30.0))
    assert not found.enhanced and not found.arteries and not found.others
    lines, warnings = arteries_report(found)
    assert not lines
    assert any("No contrast is seen" in w and "plain CT" in w for w in warnings)


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_three_arteries_are_followed_and_named_by_where_they_lie(side):
    spec = LegSpec(side=side, **ANGIOGRAM)
    fibula, found = _found(spec)
    assert found.enhanced
    assert set(found.arteries) == {"peroneal", "anterior tibial", "posterior tibial"}
    assert not found.others
    for name, artery in found.arteries.items():
        off = _off_line_mm(spec, fibula, artery, name)
        assert len(off) > 0.9 * len(artery.points), name
        assert np.median(off) < 0.5 and np.percentile(off, 95) < 1.5, name
        # As wide as its lumen, to within the blur of a millimetre's voxels.
        assert abs(artery.diameter_mm - 2.0 * spec.artery_radius(name)) < 0.6, name
        assert 250.0 < artery.lumen_hu < 360.0
        assert not artery.gaps, name
    # The tibial arteries run on down to the ankle; the peroneal ends above it.
    assert found.arteries["anterior tibial"].low_s < 10.0
    assert found.arteries["posterior tibial"].low_s < 10.0
    assert abs(found.arteries["peroneal"].low_s - _s(fibula, spec.peroneal_end_mm)) < 5.0
    lines, warnings = arteries_report(found)
    assert not warnings, warnings
    assert any(line.startswith("Peroneal artery: seen from") for line in lines)


def test_the_peroneal_is_measured_from_the_bone_and_its_origin_found():
    spec = LegSpec(side="right", **ANGIOGRAM)
    fibula, found = _found(spec)
    peroneal = found.arteries["peroneal"]
    # Its lumen's edge from the fibula's surface, where the phantom puts both,
    # up the middle of the leg.
    middle = (peroneal.s > 60.0) & (peroneal.s < 240.0)
    truth = []
    for p in peroneal.points[middle]:
        centre = spec.fibula_centre("right", p[2])
        line = spec.artery_centre("peroneal", "right", p[2])
        radius = float(fibula_radius(spec, np.array([p[2]]))[0])
        gap = _section_distance(line[0] - centre[0], line[1] - centre[1], radius, 0.6)
        truth.append(float(gap) - spec.peroneal_radius_mm)
    assert abs(np.median(peroneal.from_fibula_mm[middle]) - np.median(truth)) < 1.0
    # It leaves the trunk 60 mm below the head: found within CT angiography's
    # own error at surgery (6 mm), the arteries' blur where they meet besides.
    origin = _s(fibula, spec.fibula_tip_z()[1] - spec.peroneal_origin_mm)
    assert found.origin_s is not None and abs(found.origin_s - origin) < 10.0
    # The trunk above it is the posterior tibial's, not the peroneal's.
    assert peroneal.high_s <= found.origin_s + 1e-6
    assert found.arteries["posterior tibial"].high_s > found.origin_s + 30.0
    lines, _ = arteries_report(found)
    below = fibula.length_mm - found.origin_s
    assert any(f"leaves the trunk {below:.0f} mm below the fibula's head" in line for line in lines)


def test_a_tibial_artery_that_stops_short_of_the_foot_is_warned_of():
    # The anterior tibial thin or absent below 180 mm: the peroneal feeds the top of the foot.
    fibula, found = _found(LegSpec(side="right", anterior_tibial_ends_mm=180.0, **ANGIOGRAM))
    assert found.arteries["anterior tibial"].low_s > 150.0
    _, warnings = arteries_report(found)
    (warning,) = warnings
    assert "anterior tibial artery is not seen below" in warning and "top of the foot" in warning
    # Both short: both said.
    fibula, found = _found(
        LegSpec(side="right", anterior_tibial_ends_mm=180.0, posterior_tibial_ends_mm=200.0, **ANGIOGRAM)
    )
    _, warnings = arteries_report(found)
    assert any("top of the foot" in w for w in warnings) and any("sole of the foot" in w for w in warnings)
    assert found.arteries["peroneal"].low_s < 40.0


def test_a_blocked_stretch_is_said_and_the_artery_followed_on_past_it():
    fibula, found = _found(LegSpec(side="right", peroneal_blocked_mm=(150.0, 175.0), **ANGIOGRAM))
    peroneal = found.arteries["peroneal"]
    (gap,) = peroneal.gaps
    low, high = _s(fibula, 150.0), _s(fibula, 175.0)
    assert gap[0] <= low + 2.0 and gap[1] >= high - 2.0 and gap[1] - gap[0] < high - low + 8.0
    assert peroneal.low_s < 40.0 and peroneal.high_s > 250.0
    _, warnings = arteries_report(found)
    assert any(w.startswith("The peroneal artery is not seen for") for w in warnings)


def _leg_with_a_long_tibia(artery_xy, length_mm: float = 200.0) -> Volume:
    """A straight right leg (patient right is -x, the back +y) whose tibia's
    section is long, as it is towards the ankle: an ellipse 38 mm by 18,
    its long axis inwards and back; the fibula behind it on its outer side;
    and one artery with contrast in it at ``artery_xy``, 1.5 mm in radius."""
    x = np.arange(-40.0, 76.0)
    y = np.arange(-35.0, 71.0)
    xx, yy = np.meshgrid(x, y)
    long_way = np.array([0.888, 0.459])
    along, across = xx * long_way[0] + yy * long_way[1], -xx * long_way[1] + yy * long_way[0]
    tibia = np.hypot(along / 19.0, across / 9.0)
    fibula = np.hypot(xx + 15.0, yy - 29.0)
    artery = np.hypot(xx - artery_xy[0], yy - artery_xy[1])
    section = np.full(xx.shape, -1000.0)
    section[np.hypot((xx - 10.0) / 62.0, (yy - 15.0) / 52.0) < 1.0] = 40.0
    section[artery <= 1.5] = 320.0
    section[(tibia <= 1.0) | (fibula <= 7.0)] = 1200.0
    nz = int(length_mm / 2.0) + 1
    rng = np.random.default_rng(3)
    array = (section[None] + rng.normal(0.0, 30.0, size=(nz,) + section.shape)).astype(np.float32)
    return Volume(array=array, spacing=np.array([1.0, 1.0, 2.0]), origin=np.array([x[0], y[0], 0.0]))


def test_an_artery_far_from_the_tibias_centre_but_near_its_surface_is_followed():
    # Towards the ankle the posterior tibial artery runs behind the tibia's
    # inner side, further from its centre than from the line between the bones'
    # centres arteries are looked for within, but as near its surface as higher
    # up. On a real angiogram it was up to 37 mm from the tibia's centre and 23 mm
    # from its surface; here 39 mm and 20 mm.
    artery_xy = 39.0 * np.array([0.888, 0.459])
    volume = _leg_with_a_long_tibia(artery_xy)
    (fibula,) = find_fibulae(volume)
    assert fibula.side == "right"
    t, f = fibula.tibia_points[len(fibula.tibia_points) // 2][:2], fibula.point_at(0.5 * fibula.length_mm)[:2]
    d = f - t
    along = float(np.clip((artery_xy - t) @ d / (d @ d), 0.0, 1.0))
    assert np.linalg.norm(artery_xy - (t + along * d)) > SEARCH_MM + 1.5 + 1.0
    found = find_leg_arteries(volume, fibula, 200.0, 150.0)
    artery = found.arteries["posterior tibial"]
    assert artery.extent_mm > 0.9 * fibula.length_mm and not artery.gaps
    assert np.max(np.hypot(*(artery.points[:, :2] - artery_xy).T)) < 1.0
    assert np.median(artery.from_tibia_mm) < BONE_REACH_MM - 1.5 - 1.0


def test_a_branch_meeting_an_artery_does_not_take_it_over():
    # The spots of a posterior tibial artery and of a branch meeting it from
    # inside, as a real angiogram gave them, 2 mm apart up the leg (mm, from the
    # tibia's centre). Where the branch meets the artery the two are one spot,
    # wider and off the artery's line; above it, the artery's spot is nearer
    # where the branch was heading than where the artery was.
    def spot(x, y):
        return _Spot(x=x, y=y, area_mm2=5.0, peak_hu=320.0, from_fibula_mm=20.0, from_tibia_mm=12.0)

    levels = np.arange(0.0, 131.0, 2.0)
    artery = {z: (5.5, 22.2) for z in levels if z <= 106.0}
    artery.update({108.0: (6.7, 22.2), 110.0: (5.0, 22.0), 112.0: (4.4, 22.0)})
    artery.update({z: (4.0, 22.1) for z in levels if z >= 114.0})
    branch = {102.0: (24.5, 19.7), 104.0: (14.3, 20.0), 106.0: (11.8, 20.6)}
    rows = [[spot(*artery[z])] + ([spot(*branch[z])] if z in branch else []) for z in levels]
    runs = _follow(levels, rows)
    longest = max(runs, key=lambda run: run[-1][0] - run[0][0])
    assert longest[0][0] == 0.0 and longest[-1][0] == 130.0
    assert [(s.x, s.y) for _, s in longest] == [artery[z] for z in levels]
    # The branch ends where it meets the artery, too short to be taken for one.
    assert all(run[-1][0] - run[0][0] < MIN_RUN_MM for run in runs if run is not longest)


def test_a_branch_is_not_joined_on_past_where_it_leaves_its_artery():
    # Followed up the leg, the anterior tibial curves back into the artery it
    # leaves, as on a real angiogram, and its spot is lost in that one's. A
    # short stretch of something else lies on along its course, 26 mm on: as
    # close a gap as a blocked stretch's, but the artery has ended, not been lost.
    def spot(x, y):
        return _Spot(x=x, y=y, area_mm2=5.0, peak_hu=320.0, from_fibula_mm=10.0, from_tibia_mm=10.0)

    levels = np.arange(0.0, 131.0, 2.0)
    branch = {z: (12.0, 0.0) for z in levels if z <= 84.0}
    branch.update({86.0: (10.0, 0.0), 88.0: (8.0, 0.0), 90.0: (6.0, 0.0)})
    beyond = {z: (-20.0, 0.0) for z in levels if 116.0 <= z <= 124.0}
    rows = [[spot(0.0, 0.0)] + [spot(*at[z]) for at in (branch, beyond) if z in at] for z in levels]
    runs = _join(_follow(levels, rows))
    (followed,) = [run for run in runs if run[0][1].x == 12.0]
    assert followed[-1][0] == 90.0
    trunk = max(runs, key=lambda run: run[-1][0] - run[0][0])
    assert trunk[0][0] == 0.0 and trunk[-1][0] == 130.0 and all(s.x == 0.0 for _, s in trunk)


def test_what_is_followed_below_what_contrast_makes_is_said_to_be_dim():
    # Tubes as dim as a tendon, followed at a threshold lowered to 100 HU: too
    # dim to be arteries with contrast in them, which average 250 to 360 HU.
    spec = LegSpec(side="right", artery_hu=170.0, noise_hu=10.0)
    fibula, found = _found(spec, contrast_hu=100.0)
    assert found.arteries
    _, warnings = arteries_report(found)
    assert any("may be tendons or veins" in w for w in warnings)


def test_the_pedicle_is_the_peroneal_from_its_origin_down_to_the_graft():
    fibula, found = _found(LegSpec(side="right", **ANGIOGRAM))
    plan = SimpleNamespace(harvest_mm=(80.0, 180.0))
    length, seen = pedicle_mm(found, plan)
    assert seen and abs(length - (found.origin_s - 180.0)) < 3.0
    # A graft taken 30 mm lower leaves 30 mm more.
    lower, _ = pedicle_mm(found, SimpleNamespace(harvest_mm=(50.0, 150.0)))
    assert abs(lower - length - 30.0) < 1.0
    lines, _ = arteries_report(found, plan)
    assert any(line.startswith(f"Pedicle: about {length:.0f} mm") for line in lines)
    # A graft up to the origin leaves none, and is warned of.
    high = SimpleNamespace(harvest_mm=(200.0, found.origin_s + 5.0))
    assert pedicle_mm(found, high)[0] == 0.0
    _, warnings = arteries_report(found, high)
    assert any("no pedicle" in w for w in warnings)


class _Plan:
    """Two pieces up the fibula, as a plan gives them."""

    def __init__(self, *spans):
        self.pieces = [SimpleNamespace(number=n, s_distal=a, s_proximal=b) for n, (a, b) in enumerate(spans, 1)]
        self.harvest_mm = (spans[0][0], spans[-1][1])

    def pieces_up_the_leg(self):
        return sorted(self.pieces, key=lambda p: p.s_distal)


def test_perforators_are_checked_against_the_cuts():
    fibula = find_fibulae(make_leg_phantom(LegSpec(side="right")))[0]
    plan = _Plan((100.0, 140.0), (142.0, 180.0))
    head = fibula.length_mm

    def at(s, spread=10.0):
        return Perforator(below_head_mm=head - s, spread_mm=spread)

    lines, warnings = perforator_report(plan, fibula, [at(120.0)])
    assert lines == [f"Perforator 1, {head - 120.0:.0f} mm below the head: on piece 1, 20 mm from its nearest cut."]
    assert not warnings
    # Near a cut: within the distance it may be off.
    _, warnings = perforator_report(plan, fibula, [at(134.0)])
    assert warnings == ["A cut is 6 mm from perforator 1, within the 10 mm it may be off: slide the graft, or the cut may meet it."]
    _, warnings = perforator_report(plan, fibula, [at(134.0, spread=5.0)])
    assert not warnings
    # In the bone taken out between two pieces.
    _, warnings = perforator_report(plan, fibula, [at(141.0)])
    assert any("between pieces 1 and 2" in w for w in warnings)
    # Above the graft, well clear.
    lines, warnings = perforator_report(plan, fibula, [at(230.0)])
    assert "50 mm above the graft's top cut" in lines[0] and not warnings
    # Off the fibula altogether.
    _, warnings = perforator_report(plan, fibula, [Perforator(head + 20.0)])
    assert "off the fibula" in warnings[0]


def test_a_perforator_is_drawn_behind_the_fibula_on_its_outer_side():
    spec = LegSpec(side="left")
    fibula = find_fibulae(make_leg_phantom(spec))[0]
    perforator = Perforator(below_head_mm=150.0)
    point = perforator_point(fibula, perforator)
    s = fibula.length_mm - 150.0
    centre = fibula.point_at(s)
    assert abs(point[2] - centre[2]) < 1.0
    assert point[1] > centre[1] + 3.0  # behind: patient posterior is +y
    assert (point - centre) @ spec.lateral("left") > 3.0
    assert 8.0 < np.linalg.norm((point - centre)[:2]) < 16.0
