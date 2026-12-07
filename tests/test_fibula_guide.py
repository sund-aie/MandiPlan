"""The fibula cutting guide, made for a plan on the leg phantom and followed in use."""

from __future__ import annotations

import numpy as np
import pytest
from vtkmodules.util.numpy_support import vtk_to_numpy

from make_leg_phantom import LegSpec, make_leg_phantom
from mandiplan.geometry.fibula import find_fibulae
from mandiplan.geometry.fibula_guide import (
    CAGE_GAP_MM,
    CAGE_PINS,
    DRILL_BONE_MM,
    GAP_MM,
    REACH_MM,
    SLOT_MM,
    SLOT_PLAY_MM,
    SLOT_REACH_MM,
    WINDOW_CLEAR_MM,
    Cut,
    Opening,
    check_guide,
    guide_field_on,
    plan_guide,
    plate_drills,
    slot_width,
)
from mandiplan.geometry.fibula_plan import choose_joints, defect_course, plan_fibula, section_rim, with_guide
from mandiplan.geometry.volume import Volume
from mandiplan.render.bending_guide_mesh import _is_closed
from mandiplan.render.fibula_guide_mesh import clearance_to_bone, guide_grid, guide_polydata
from mandiplan.render.fibula_mesh import fibula_surface
from test_fibula_plan import _cuts, _horseshoe


@pytest.fixture(scope="module")
def leg():
    volume = make_leg_phantom(LegSpec(side="right", spacing=(0.8, 0.8, 1.0)))
    (fibula,) = find_fibulae(volume)
    surface = fibula_surface(volume, fibula, 200.0)
    points = vtk_to_numpy(surface.GetPoints().GetData()).astype(float)
    return volume, fibula, surface, points


def _plan(leg, face: str | None):
    """Three pieces round the horseshoe's arch; spaced for a guide on ``face``,
    or, with None, for the bone alone."""
    _, fibula, _, points = leg
    frames, vertices = _horseshoe()
    course = defect_course(vertices, frames, _cuts(frames, 40.0, 120.0), 7.0)
    joints, deviation = choose_joints(course.points)

    def rim_at(s, frame):
        rim = section_rim(points, fibula, s, frame)
        if face is None:
            return rim
        return with_guide(rim, fibula.side_at(s, face), frame[:, 0], REACH_MM, SLOT_REACH_MM + 0.5)

    return plan_fibula(course, fibula, joints, deviation, rim_at=rim_at)


def _made(leg, plan, face: str):
    volume, fibula, surface, points = leg
    guide = plan_guide(plan, fibula, points, face)
    grid = guide_grid(guide, volume, fibula, 200.0)
    solid = guide_field_on(guide, grid)
    mesh = guide_polydata(guide, grid, solid)
    check = check_guide(guide, plan, grid, solid, clearance_to_bone(mesh, surface))
    return guide, grid, mesh, check


@pytest.fixture(scope="module")
def lateral(leg):
    plan = _plan(leg, "lateral")
    return (plan, *_made(leg, plan, "lateral"))


@pytest.fixture(scope="module")
def anterior(leg):
    plan = _plan(leg, "anterior")
    return (plan, *_made(leg, plan, "anterior"))


def test_a_guide_on_the_lateral_face_works_in_use(lateral):
    plan, guide, _, mesh, check = lateral
    assert check.ok, check.lines()
    # Seated, it stands off the bone by the gap it was made with, at its closest.
    assert GAP_MM - 0.05 <= check.bone_clear_mm <= GAP_MM + 0.2
    assert check.lift_off_mm == 0.0
    assert check.kerf_into_piece_mm == 0.0 and check.uncut_share == 0.0
    # One closed solid, every piece screwed down and numbered.
    assert _is_closed(mesh)
    assert {s.piece for s in guide.screws} == {p.number for p in plan.pieces}
    assert len(guide.labels) == len(plan.pieces) + 1  # and the P
    # The two ends of the graft are slots; each joint a window or two slots.
    assert not guide.openings[0].is_window and not guide.openings[-1].is_window
    assert sum(len(o.cuts) for o in guide.openings) == 2 * len(plan.pieces)


def test_a_guide_on_the_anterior_face_works_and_takes_less_fibula(lateral, anterior):
    plan, _, _, mesh, check = anterior
    assert check.ok, check.lines()
    assert _is_closed(mesh)
    # Each wedge narrows towards the lateral side, the side that faces out of the
    # jaw: a guide there needs its cuts further apart than one in front.
    assert plan.harvest_length_mm < lateral[0].harvest_length_mm - 10.0


def test_every_slot_has_its_kept_wall_on_the_planned_cut(lateral):
    plan, guide, grid, _, _ = lateral
    faces = {id(f) for p in plan.pieces for f in (p.distal_face, p.proximal_face)}
    assert len(guide.cuts) == len(faces)
    for cut in guide.cuts:
        if not any(o.cuts == (cut,) for o in guide.openings):
            continue
        # Just on the kept piece's side of the cut, no slot; just past it, the slot.
        across = cut.point + (cut.centre * cut.across) + 0.5 * cut.top * cut.travel
        kept = across - 0.1 * cut.normal
        thrown = across + 0.5 * SLOT_MM * cut.normal
        assert cut.slot(kept[None, :])[0] > 0.0
        assert cut.slot(thrown[None, :])[0] < 0.0


def test_the_check_finds_cuts_that_would_cross_in_the_guide(leg):
    # Spaced for the bone alone, the wedges narrow into a lateral guide and the
    # two cuts of a joint come together inside it: a blade no longer fits.
    plan = _plan(leg, None)
    *_, check = _made(leg, plan, "lateral")
    assert not check.ok
    assert check.blade_clear_mm < 0.0


def test_the_bone_distance_agrees_with_the_bone_surface(lateral, leg):
    _, _, grid, _, _ = lateral
    points = leg[3]
    lo = grid.origin + 1.0
    hi = grid.origin + np.array(grid.shape_xyz) * grid.step - 1.0
    inside = points[np.all((points > lo) & (points < hi), axis=1)]
    distance = grid.sample(inside)
    assert abs(float(np.median(distance))) < 0.05
    assert float(np.percentile(np.abs(distance), 95)) < 0.15


def _oblique(leg, a: float, b: float, degrees: float, face: str = "lateral"):
    """A plan for a defect whose cuts are turned ``degrees`` from square, as on a real jaw."""
    from mandiplan.geometry.resection import CutPlane

    _, fibula, _, points = leg
    frames, vertices = _horseshoe()

    def turned(s, into, angle):
        tangent, up, _ = frames.frame_at(s)
        r = np.radians(angle)
        return CutPlane(frames.point_at(s), into * (tangent * np.cos(r) + np.cross(up, tangent) * np.sin(r)))

    course = defect_course(vertices, frames, [turned(a, 1.0, degrees), turned(b, -1.0, -degrees)], 7.0)
    joints, deviation = choose_joints(course.points, max_pieces=2)

    def rim_at(s, frame):
        rim = section_rim(points, fibula, s, frame)
        return with_guide(rim, fibula.side_at(s, face), frame[:, 0], REACH_MM, SLOT_REACH_MM + 0.5)

    return plan_fibula(course, fibula, joints, deviation, rim_at=rim_at)


def test_oblique_cuts_still_give_a_guide_that_works(leg):
    # The resection's cuts turned 45 degrees from square: the graft's ends lean
    # by some 33 degrees, the pieces are short, and a joint stands between them.
    plan = _oblique(leg, 45.0, 88.0, 45.0)
    assert len(plan.pieces) == 2
    assert min(f.lean_deg for f in (plan.pieces[0].distal_face, plan.pieces[-1].proximal_face)) > 30.0
    *_, check = _made(leg, plan, "lateral")
    assert check.ok, check.lines()


def test_a_screw_stays_in_its_piece_however_steep_the_ends(leg):
    # Turned the other way, the cuts leave one piece whose ends lean 77 degrees:
    # the plan says so, and each screw's whole path is still inside the piece,
    # though placed only by where the guide's surface is, it would graze a cut.
    plan = _oblique(leg, 50.0, 92.0, -50.0)
    assert len(plan.pieces) == 1 and plan.pieces[0].distal_face.lean_deg > 70.0
    assert any("leans" in w for w in plan.warnings)
    *_, check = _made(leg, plan, "lateral")
    assert check.ok, check.lines()
    assert check.screw_margin_mm >= 2.0


# -- the blade, the plate's holes, the harvest guide and the cage ---------------


def _made_with(leg, plan, **kwargs):
    volume, fibula, surface, points = leg
    guide = plan_guide(plan, fibula, points, "lateral", **kwargs)
    grid = guide_grid(guide, volume, fibula, 200.0)
    solid = guide_field_on(guide, grid)
    mesh = guide_polydata(guide, grid, solid)
    check = check_guide(guide, plan, grid, solid, clearance_to_bone(mesh, surface))
    return guide, grid, mesh, check


def _plate_in_the_jaw(leg, plan, lift=1.5):
    """A plate along the graft's lateral face as it lies in the jaw: two holes in
    each piece, a third and two thirds along it, each centre ``lift`` off the bone
    and its axis out of it."""
    _, fibula, _, points = leg
    centres, axes = [], []
    for piece in plan.pieces:
        lo, hi = sorted((piece.s_distal, piece.s_proximal))
        for s_mm in (lo + (hi - lo) / 3.0, lo + 2.0 * (hi - lo) / 3.0):
            line = fibula.point_at(float(s_mm))
            side = fibula.side_at(float(s_mm), "lateral")
            rel = points - line
            near = np.abs(rel @ (fibula.point_at(float(s_mm) + 1.0) - line)) < 1.0
            near &= np.linalg.norm(rel - np.outer(rel @ side, side), axis=1) < 3.0
            out = float((rel[near] @ side).max())
            centres.append(piece.to_jaw.apply(line + (out + lift) * side))
            axes.append(piece.to_jaw.rotation @ side)
    return np.array(centres), np.array(axes)


@pytest.fixture(scope="module")
def drilled(leg, lateral):
    plan = lateral[0]
    centres, axes = _plate_in_the_jaw(leg, plan)
    drills, refused = plate_drills(plan, leg[3], centres, axes, 1.5)
    return plan, drills, refused, len(centres)


def test_the_slots_are_set_by_the_blade(leg, lateral):
    plan = lateral[0]
    _, fibula, _, points = leg
    assert slot_width(0.38) == pytest.approx(0.38 + 2.0 * SLOT_PLAY_MM)
    thin = plan_guide(plan, fibula, points, "lateral", blade_mm=0.38)
    assert thin.slot_mm == pytest.approx(slot_width(0.38))
    assert all(c.slot_mm == pytest.approx(thin.slot_mm) for c in thin.cuts)
    # A slot given outright is taken as given; one no wider than the blade is refused.
    assert plan_guide(plan, fibula, points, "lateral", blade_mm=0.6, slot_mm=0.9).slot_mm == pytest.approx(0.9)
    with pytest.raises(ValueError):
        plan_guide(plan, fibula, points, "lateral", blade_mm=0.6, slot_mm=0.6)


def test_the_plates_holes_come_back_to_the_leg_on_their_pieces(drilled):
    plan, drills, refused, holes = drilled
    # Every hole lands on its own piece, its whole path through the bone clear of the cuts.
    assert not refused and len(drills) == holes == 2 * len(plan.pieces)
    assert sorted(d.piece for d in drills) == sorted(2 * [p.number for p in plan.pieces])
    for drill in drills:
        assert drill.entry > -4.0 and drill.exit < drill.entry - 5.0  # through both cortices
        assert abs(float(np.linalg.norm(drill.direction)) - 1.0) < 1e-9


def test_a_hole_whose_drill_would_come_out_through_a_cut_is_not_drilled(leg, lateral):
    plan = lateral[0]
    _, fibula, _, points = leg
    piece = max(plan.pieces, key=lambda p: p.length_mm)
    lo, hi = sorted((piece.s_distal, piece.s_proximal))
    s_mm = lo + (hi - lo) / 3.0
    line = fibula.point_at(s_mm)
    side = fibula.side_at(s_mm, "lateral")
    up = fibula.point_at(s_mm + 1.0) - line
    up = up / np.linalg.norm(up)
    rel = points - line
    near = (np.abs(rel @ up) < 1.0) & (np.linalg.norm(rel - np.outer(rel @ side, side), axis=1) < 3.0)
    out = float((rel[near] @ side).max())
    holes = []
    for lean in (0.0, 60.0):  # straight in, and leaning so it goes down through the bone
        a = np.radians(lean)
        axis = np.cos(a) * side + np.sin(a) * up
        holes.append((piece.to_jaw.apply(line + out * side + 1.5 * axis), piece.to_jaw.rotation @ axis))
    centres, axes = (np.array(x) for x in zip(*holes))
    drills, refused = plate_drills(plan, points, centres, axes, 1.5)
    # Straight in it stays in its piece; leaning, it would come out through the cut below.
    assert [d.hole for d in drills] == [1]
    assert [hole for hole, _ in refused] == [2] and "would come out through a cut" in refused[0][1]


def test_a_guide_drills_the_plates_holes_in_use(leg, lateral, drilled):
    plan, drills, _, _ = drilled
    guide, _, mesh, check = _made_with(leg, plan, drills=drills)
    assert check.ok, check.lines()
    assert _is_closed(mesh)
    assert guide.drills and check.drills == len(guide.drills)
    # A drill run down every sleeve stays in its own piece, clear of its cuts,
    # through both cortices, and its bore is open all the way.
    assert check.drill_margin_mm >= DRILL_BONE_MM
    assert check.drill_clear_mm > 0.0
    assert any("drilled through it" in line for line in check.lines())
    # The guide's own screws keep clear of the drills' sleeves.
    for screw in guide.screws:
        for drill in guide.drills:
            rel = screw.point - drill.point
            off = rel - (rel @ drill.direction) * drill.direction
            assert np.linalg.norm(off) > drill.sleeve_radius or abs(float(rel @ guide.axis)) > drill.sleeve_radius


def test_a_harvest_guide_cuts_the_graft_out_and_drills_it(leg, drilled):
    plan, drills, _, _ = drilled
    guide, _, mesh, check = _made_with(leg, plan, drills=drills, kind="harvest")
    assert check.ok, check.lines()
    assert _is_closed(mesh)
    # Only the graft's two ends; the joints are left for the cage.
    assert len(guide.cuts) == 2 and len(guide.openings) == 2
    ends = {plan.pieces_up_the_leg()[0].number, plan.pieces_up_the_leg()[-1].number}
    assert {s.piece for s in guide.screws} <= ends
    assert guide.drills
    assert any("left for the cage" in line for line in check.lines())


def test_the_cage_holds_the_graft_by_its_drilled_holes_while_the_joints_are_cut(leg, lateral, drilled):
    plan, drills, _, _ = drilled
    harvest = _made_with(leg, plan, drills=drills, kind="harvest")[0]
    cage, _, mesh, check = _made_with(leg, plan, drills=drills, kind="cage")
    assert check.ok, check.lines()
    assert _is_closed(mesh)
    # The joints' cuts, two to a joint, and none at the graft's ends.
    assert len(cage.cuts) == 2 * (len(plan.pieces) - 1)
    assert sum(len(o.cuts) for o in cage.openings) == len(cage.cuts)
    # Room for the muscle cuff, and a deeper guide for the blade than in the leg.
    assert cage.gap_mm == pytest.approx(CAGE_GAP_MM)
    assert check.bone_clear_mm >= CAGE_GAP_MM - 0.05
    in_situ = lateral[1]
    assert min(c.top for c in cage.cuts) > max(c.top for c in in_situ.cuts)
    # Pinned through the very holes the harvest guide drilled: the same axes.
    for pin in cage.drills:
        twin = next(d for d in harvest.drills if d.hole == pin.hole)
        assert np.allclose(pin.point, twin.point) and np.allclose(pin.direction, twin.direction)
    # Every piece held by two pins or more, or a screw as well.
    for piece in plan.pieces:
        pins = cage.pins[piece.number]
        assert pins >= CAGE_PINS or any(s.piece == piece.number for s in cage.screws), piece.number
    assert check.lift_off_mm == 0.0 and check.kerf_into_piece_mm == 0.0


def test_a_cage_needs_the_plates_holes_drilled_at_harvest(leg, lateral):
    plan = lateral[0]
    _, fibula, _, points = leg
    with pytest.raises(ValueError, match="drilled"):
        plan_guide(plan, fibula, points, "lateral", kind="cage")


def _specked(leg, guide, out_mm: float = 9.0):
    """The leg with specks just over the bone threshold beside the fibula, out
    from the guide's face midway along each piece, where only its shell is: a
    vessel's contrast or noise, as a real leg CT has."""
    volume, _, _, points = leg
    outer = float(((points - guide.origin) @ guide.side).max())
    cuts = sorted(float((c.point - guide.origin) @ guide.axis) for c in guide.cuts)
    centres = np.array([
        guide.origin + 0.5 * (lo + hi) * guide.axis + (outer + out_mm) * guide.side
        for lo, hi in zip(cuts[:-1], cuts[1:])
        if hi - lo > 15.0
    ])
    array = volume.array.copy()
    for centre in centres:
        i, j, k = np.rint((centre - volume.origin) / volume.spacing).astype(int)
        array[k - 1 : k + 2, j - 1 : j + 2, i - 1 : i + 2] = 300.0
    return Volume(array=array, spacing=volume.spacing.copy(), origin=volume.origin.copy()), centres


def test_specks_beside_the_fibula_are_not_bone_to_its_surface_or_its_guide(leg, lateral):
    """The fibula's surface and its guide take the fibula alone. A guide that
    wrapped each speck would come apart; one shaped to their points would not
    seat."""
    plan, clean = lateral[0], lateral[1]
    _, fibula, _, _ = leg
    specked, specks = _specked(leg, clean)
    assert len(specks) == len(plan.pieces)
    surface = fibula_surface(specked, fibula, 200.0)
    points = vtk_to_numpy(surface.GetPoints().GetData()).astype(float)
    assert np.linalg.norm(points[:, None, :] - specks[None, :, :], axis=2).min() > 5.0
    guide, grid, mesh, check = _made((specked, fibula, surface, points), plan, "lateral")
    assert np.all(grid.sample(specks) > 0.0)
    assert check.ok, check.lines()
    assert _is_closed(mesh)


def _leaning_cut(u: float, normal, piece: int, top: float) -> Cut:
    """A cut on a guide whose axis is z, face x and across y."""
    side = np.array([1.0, 0.0, 0.0])
    normal = np.asarray(normal, dtype=float) / np.linalg.norm(normal)
    across = np.cross(normal, side)
    travel = side - float(side @ normal) * normal
    return Cut(np.array([0.0, 0.0, u]), normal, piece, across / np.linalg.norm(across),
               travel / np.linalg.norm(travel), 0.0, 8.0, top, SLOT_MM)


def test_a_window_whose_cuts_lean_across_the_bone_takes_the_blade_all_the_way_up():
    """A big closing wedge, its two cuts leaning across the bone as well as
    along it: each cut's way out drifts across as it rises, and the two cross
    lower at one end of the window than in its middle. The window's ends stand
    square to both ways out and its walls stop below the crossing, so a blade
    pressed to either cut's wall runs free from the bone to above the walls."""
    a = _leaning_cut(40.0, [-0.613, -0.226, 0.758], 1, 25.0)
    b = _leaning_cut(75.0, [-0.609, -0.227, -0.760], 2, 25.0)
    window = Opening((a, b))
    across, _, _ = window._frame()
    assert abs(float(across @ a.travel)) < 1e-9 and abs(float(across @ b.travel)) < 1e-9
    window.stop_below_crossing(WINDOW_CLEAR_MM)
    assert min(a.top, b.top) > 18.0  # still walls to guide the blade
    for cut in (a, b):
        n = np.array([0.05, 0.3, 0.55])
        y = np.linspace(-cut.half_span + 0.1, cut.half_span - 0.1, 61)
        t = np.arange(0.0, cut.top + 2.0, 0.25)
        nn, yy, tt = np.meshgrid(n, y, t, indexing="ij")
        blade = (
            cut.point
            + nn.reshape(-1, 1) * cut.normal
            + yy.reshape(-1, 1) * cut.across
            + tt.reshape(-1, 1) * cut.travel
        )
        in_a_wall = (window.tower(blade) < 0.0) & (window.field(blade) > 0.0)
        assert not in_a_wall.any(), cut.piece
