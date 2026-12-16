"""Following the calf's arteries in a CT angiogram of the legs, on the leg phantom."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from make_leg_phantom import LegSpec, _section_distance, fibula_radius, make_leg_phantom
from mandiplan.geometry.fibula import find_fibulae
from mandiplan.geometry.leg_vessels import (
    Perforator,
    arteries_report,
    find_leg_arteries,
    pedicle_mm,
    perforator_point,
    perforator_report,
)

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
