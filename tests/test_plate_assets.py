"""The plate asset catalogue, its loaders, and rigid placement.

The load-bearing assertion in this file is the genus check. A watertight
solid's genus counts its handles, and a through-hole is a handle — so
``genus == hole_count`` is proof that the holes are real geometry and not
painted markers or a stand-in rectangle. A swept ribbon has genus 0 whatever
it is decorated with.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from mandiplan import plate_assets
from mandiplan.geometry.mesh_io import (
    Mesh,
    MeshLoadError,
    check_scale,
    load_mesh,
    scale_for_units,
)
from mandiplan.geometry.plate_fit import (
    hole_spacings_mm,
    kabsch,
    plate_targets,
    rigid_fit,
)
from mandiplan.plate_assets import (
    PlateAssetError,
    asset_by_id,
    assets_by_ref,
    assets_in_family,
    best_asset_for,
    families,
    load_asset_mesh,
    load_assets,
    marked_ends,
    same_both_ways,
)

#: KLS Martin 50-794-20-09, photographed in hand.
RECON_20 = "levelone-reconstruction-plate-2-7-3-straight-n-0-20h"


@pytest.fixture(scope="module")
def catalogue():
    assets = load_assets()
    assert assets, "no plate assets installed; run tools/make_plate_assets.py"
    return assets


# -- the catalogue --------------------------------------------------------


def test_every_asset_declares_provenance_and_licence(catalogue):
    for asset in catalogue:
        assert asset.provenance.strip(), asset.id
        assert asset.licence.strip(), asset.id


def test_every_shipped_asset_says_what_it_is(catalogue):
    """Nothing shipped in this repository may claim to be a manufacturer's CAD:
    each plate is modelled on one maker's plate from its published drawings,
    or measured from the plate in hand, and says which, and where its
    dimensions came from."""
    for asset in catalogue:
        assert not asset.exact, asset.id
        assert asset.brand != "Generic", asset.id
        expected = (
            plate_assets.MEASURED_LABEL if "in hand" in asset.brand
            else plate_assets.MODELLED_LABEL
        )
        assert asset.status_label == expected, asset.id
        text = "\n".join(asset.summary_lines())
        assert expected in text and asset.notice in text, asset.id
        assert asset.dimension_sources, asset.id


def test_an_exact_claim_without_provenance_is_refused():
    entry = {
        "id": "pretend-exact",
        "name": "Pretend exact plate",
        "mesh": "nothing.stl",
        "thickness_mm": 2.4,
        "hole_centres_mm": [[0, 0, 0], [9, 0, 0]],
        "exact": True,
    }
    with pytest.raises(PlateAssetError, match="provenance"):
        plate_assets._asset_from_entry(entry, Path("."))


def test_an_exact_claim_with_provenance_is_accepted():
    entry = {
        "id": "licensed-example",
        "name": "Licensed example plate",
        "mesh": "example.stl",
        "thickness_mm": 2.4,
        "hole_centres_mm": [[0, 0, 0], [9, 0, 0]],
        "exact": True,
        "provenance": "Vendor CAD supplied under agreement 1234",
        "licence": "Proprietary, licensed to this site",
    }
    asset = plate_assets._asset_from_entry(entry, Path("."))
    assert asset.exact
    assert asset.status_label == plate_assets.EXACT_LABEL


def test_a_miscounted_hole_list_is_refused():
    entry = {
        "id": "bad-count",
        "name": "Bad",
        "mesh": "x.stl",
        "thickness_mm": 2.0,
        "hole_count": 5,
        "hole_centres_mm": [[0, 0, 0], [9, 0, 0]],
    }
    with pytest.raises(PlateAssetError, match="hole centres"):
        plate_assets._asset_from_entry(entry, Path("."))


def test_families_and_lookup(catalogue):
    assert families()
    for family_id, _ in families():
        assert assets_in_family(family_id)
    assert asset_by_id(catalogue[0].id) is catalogue[0]
    with pytest.raises(KeyError):
        asset_by_id("no-such-plate")


def test_best_asset_covers_the_required_length():
    asset = best_asset_for(80.0)
    assert asset is not None and asset.length_mm >= 80.0
    assert best_asset_for(10_000.0) is None


# -- the meshes are real plates ------------------------------------------


def test_every_asset_mesh_is_watertight(catalogue):
    for asset in catalogue:
        mesh = load_asset_mesh(asset)
        assert mesh.is_watertight(), asset.id


def test_every_asset_mesh_is_wound_outward(catalogue):
    """Watertight is not enough: inconsistent winding makes the volume depend
    on where the plate sits, and a slicer sees faces inside out."""
    for asset in catalogue:
        mesh = load_asset_mesh(asset)
        assert mesh.is_consistently_oriented(), asset.id
        assert mesh.signed_volume_mm3() > 0, asset.id
        moved = Mesh(mesh.points + 37.0, mesh.triangles)
        assert moved.signed_volume_mm3() == pytest.approx(mesh.signed_volume_mm3(), rel=1e-9)


def test_genus_equals_the_hole_count(catalogue):
    """The proof the holes are real: one topological handle per through-hole."""
    for asset in catalogue:
        mesh = load_asset_mesh(asset)
        assert mesh.genus() == asset.hole_count, (
            f"{asset.id}: genus {mesh.genus()} for {asset.hole_count} holes"
        )


def _entry(asset_id):
    return next(e for e in json.loads((plate_assets.DATA_DIR / "plates.json").read_text())["plates"]
                if e["id"] == asset_id)


def _width_at(points, x):
    near = np.abs(points[:, 0] - x) < 0.25
    return float(np.ptp(points[near, 1]))


def test_a_plate_is_not_a_rectangle(catalogue):
    """Round lobes about each hole and a waist between them, as the maker
    draws them; or, on a bar of square segments, full width at every hole and
    two notches' depth less between them, where it is meant to bend."""
    asset = asset_by_id("levelone-reconstruction-plate-2-7-3-straight-n-0-12h")
    mesh = load_asset_mesh(asset)
    xs = np.asarray(asset.hole_centres_mm)[:, 0]
    waist = _entry(asset.id)["lobe_waist_mm"]
    for x in xs:
        assert _width_at(mesh.points, x) == pytest.approx(asset.width_mm, abs=0.1), x
    for a, b in zip(xs[:-1], xs[1:]):
        assert _width_at(mesh.points, (a + b) / 2) == pytest.approx(waist, abs=0.12)

    square = asset_by_id("synthes-angled-square-left-24h")
    mesh = load_asset_mesh(square)
    centres = np.asarray(square.hole_centres_mm)
    notch = _entry(square.id)["notch"]["depth_mm"]
    # The body's run, along x in the asset's frame: the holes on its axis.
    run = np.flatnonzero(np.abs(centres[:, 1]) < 0.05)
    assert len(run) >= 10
    xs = centres[run, 0]
    inside = (mesh.points[:, 0] > xs.min() - 1.0) & (mesh.points[:, 0] < xs.max() + 1.0)
    body = mesh.points[inside]
    for x in xs[1:-1]:
        assert _width_at(body, x) == pytest.approx(square.width_mm, abs=0.15), x
    for a, b in zip(xs[1:-2], xs[2:-1]):
        assert _width_at(body, (a + b) / 2) == pytest.approx(square.width_mm - 2 * notch, abs=0.15)


def _printed(length_mm):
    """A length as a catalogue prints it: to the millimetre, a half up."""
    return int(np.floor(length_mm + 0.5 + 1e-9))


def _box_in_plane(asset, printed):
    """The plate's bounding box in its own plane, turned to come nearest the
    box the page prints for it (the drawing's own orientation), mm."""
    points = load_asset_mesh(asset).points[:, :2]
    best = None
    for angle in np.radians(np.arange(0.0, 180.0, 0.25)):
        c, s_ = np.cos(angle), np.sin(angle)
        q = points @ np.array([[c, -s_], [s_, c]]).T
        size = q.max(axis=0) - q.min(axis=0)
        if best is None or np.abs(size - printed).sum() < np.abs(best - printed).sum():
            best = size
    return best


def test_published_dimensions_are_what_is_built(catalogue):
    """The figures the makers print, checked against the meshes."""
    # Medartis MODUS 2, p. 18: overall lengths of the straight 1.5 mm plates.
    printed = {
        "straight-4h": 34, "straight-6h": 52, "straight-16h": 142, "straight-21h": 187,
        "straight-bar-12-4h": 37, "straight-bar-18-4h": 43, "straight-bar-12-6h": 55, "straight-bar-18-6h": 61,
    }
    for suffix, length in printed.items():
        asset = asset_by_id(f"medartis-modus2-1-5-{suffix}")
        assert _printed(asset.length_mm) == length, suffix
        assert asset.thickness_mm == pytest.approx(1.5)
        assert asset.hole_pitch_mm == pytest.approx(9.0)
    # p. 19: the anatomical plates' outlines, in their own plane.
    for suffix, (long, short) in {
        "anatomical-lc-5-15-left-20h": (150, 60), "anatomical-lc-5-15-right-20h": (150, 60),
        "anatomical-lcl-6-19-6-31h": (221, 60), "anatomical-3-6-left-9h": (61, 42),
        "anatomical-3-6-right-9h": (61, 42),
    }.items():
        size = _box_in_plane(asset_by_id(f"medartis-modus2-1-5-{suffix}"), np.array([long, short]))
        assert np.all(np.abs(size - [long, short]) < 1.0), (suffix, size)
    # KLS Martin LevelOne 2.7 reconstruction plate, off its 1:1 drawing at the
    # middle of the drawn line: lobe 7.8, waist 4.85, bore 2.95 mm, 3.0 mm thick.
    recon = asset_by_id("levelone-reconstruction-plate-2-7-3-straight-n-0-12h")
    assert recon.width_mm == pytest.approx(7.8, abs=0.06)
    assert _entry(recon.id)["lobe_waist_mm"] == pytest.approx(4.85, abs=0.06)
    assert recon.hole_diameter_mm == pytest.approx(2.95, abs=0.05)
    assert recon.thickness_mm == pytest.approx(3.0)
    # The angled plate in hand: 3.2 mm segments by caliper, 8.4 mm pitch, 7.4 mm wide.
    square = asset_by_id("synthes-angled-square-left-24h")
    assert square.thickness_mm == pytest.approx(3.2)
    assert square.hole_pitch_mm == pytest.approx(8.4)
    assert square.width_mm == pytest.approx(7.4)
    for asset in catalogue:
        assert asset.dimension_sources, asset.id


def test_the_photographed_plate_is_marked_where_the_plate_in_hand_is():
    """50-794-20-09 is marked L over the bridge between holes 3 and 4, 3.0 between holes 10
    and 11 and R between 17 and 18, on its outer face, reading along it with the L to the
    left. So its L is at its first hole's end, and turned end for end it lies the same."""
    from mandiplan.render.instructions_pdf import _mark_centre

    asset = asset_by_id(RECON_20)
    x = np.asarray(asset.hole_centres_mm)[:, 0]
    marks = {m["text"]: m for m in asset.marking}
    assert sorted(marks) == ["3.0", "L", "R"]
    for text, bridge in (("L", 2), ("3.0", 9), ("R", 16)):
        mark = marks[text]
        cx, cy = _mark_centre(mark)
        assert cx == pytest.approx(0.5 * (x[bridge] + x[bridge + 1]), abs=0.05), text
        assert cy == pytest.approx(0.0, abs=0.05), text
        assert mark["along"] == [1.0, 0.0, 0.0] and mark["outward"] == [0.0, 0.0, 1.0]
        assert mark["origin"][2] == pytest.approx(0.5 * asset.thickness_mm)
    assert marks["L"]["height_mm"] > 3.5 and marks["3.0"]["height_mm"] < 2.0
    assert marked_ends(asset) == "L first" and same_both_ways(asset)
    angled = asset_by_id("levelone-reconstruction-plate-2-7-3-angled-n-n-60-8h")
    assert marked_ends(angled) is None and not same_both_ways(angled)
    # Only the plate photographed carries marks; its shorter lengths are not guessed at.
    assert not asset_by_id("levelone-reconstruction-plate-2-7-3-straight-n-0-12h").marking


def test_the_photographed_plate_is_grooved_under_its_bridges_and_falls_away_at_its_lobes():
    """The bone face has a groove right across each bridge; the outer face is flat over a
    band as wide as the waist, each lobe falling away from it to its rim."""
    asset = asset_by_id(RECON_20)
    mesh = load_asset_mesh(asset)
    p = mesh.points
    half = 0.5 * asset.thickness_mm
    x = np.asarray(asset.hole_centres_mm)[:, 0]
    assert asset.bone_groove_depth_mm == pytest.approx(0.4) and asset.bone_groove_length_mm == pytest.approx(2.4)
    assert asset.bridge_width_mm == pytest.approx(4.89, abs=0.01)
    assert asset.bridge_thickness_mm == pytest.approx(asset.thickness_mm - 0.4)
    for bridge in range(len(x) - 1):
        middle = 0.5 * (x[bridge] + x[bridge + 1])
        under = p[(np.abs(p[:, 0] - middle) < 0.2) & (np.abs(p[:, 1]) < 2.0) & (p[:, 2] < 0.0)]
        assert under[:, 2].min() == pytest.approx(-half + 0.4, abs=0.03), bridge
    # Under the lobes, either side of each hole, the bone face is untouched.
    lobes = p[(np.min(np.abs(p[:, 0, None] - x[None, :]), axis=1) < 2.2) & (p[:, 2] < 0.0)]
    assert lobes[:, 2].min() == pytest.approx(-half, abs=1e-6)
    band = p[(np.abs(p[:, 1]) < 2.3) & (p[:, 2] > 0.0)]
    assert band[:, 2].max() == pytest.approx(half, abs=1e-6)
    rims = p[(np.abs(p[:, 1]) > 3.7) & (p[:, 2] > 0.0)]
    assert rims[:, 2].max() < half - 0.35
    # Still 3.0 mm through, where it is not grooved or falling away.
    assert mesh.extent_mm[2] == pytest.approx(asset.thickness_mm, abs=1e-3)


def test_a_plate_is_found_by_the_number_on_its_packet():
    asset = asset_by_id(RECON_20)
    assert asset.ref == "50-794-20-09" and "REF 50-794-20-09" in asset.summary_lines()
    for typed in ("50-794-20-09", " 50 794 20 09 ", "50794-2009", "50.794.20.09"):
        assert [a.id for a in assets_by_ref(typed)] == [RECON_20], typed
    lengths = assets_by_ref("50-794")
    assert RECON_20 in [a.id for a in lengths] and all(a.ref.startswith("50-794") for a in lengths)
    assert assets_by_ref("99-999-99-99") == [] and assets_by_ref("") == []
    # Every KLS Martin plate modelled has its maker's number.
    for item in load_assets():
        if item.brand == "KLS Martin LevelOne":
            assert item.ref.endswith("-09"), item.id


def test_miniplates_and_primary_plates_are_not_load_bearing(catalogue):
    thin = ("levelone-miniplate", "levelone-fracture-plate", "levelone-primary-reconstruction", "medartis-")
    for asset in catalogue:
        if asset.family.startswith(thin):
            assert not asset.load_bearing, asset.id
            assert any("NOT load-bearing" in line for line in asset.summary_lines())
        elif asset.family.startswith(("levelone-reconstruction-plate-2-7", "synthes-angled")):
            assert asset.load_bearing, asset.id


def test_the_mesh_has_the_thickness_it_claims(catalogue):
    for asset in catalogue:
        if not np.allclose(asset.hole_axes, [0.0, 0.0, 1.0], atol=1e-6):
            continue  # preformed: thickness is not its z extent
        mesh = load_asset_mesh(asset)
        assert mesh.extent_mm[2] == pytest.approx(asset.thickness_mm, abs=1e-3), asset.id


def test_hole_centres_are_a_pitch_apart(catalogue):
    """Each pair of holes as far apart as on the flat plate: the pitch, or a
    longer gap where the plate has one (a bar between holes, or the corner
    of an angled plate as its maker draws it)."""
    for asset in catalogue:
        if asset.hole_count < 3:
            continue
        spacing = hole_spacings_mm(asset.hole_centres_mm)
        flat = np.diff(np.asarray(asset.flat_hole_x_mm, dtype=float))
        if not len(flat):
            flat = np.full(len(spacing), asset.hole_pitch_mm)
        # Every gap is the pitch, or longer: a bar, or the corner of an angled plate.
        assert np.all(flat > 0.85 * asset.hole_pitch_mm), asset.id
        if asset.brand == "Medartis MODUS 2":
            assert np.all(np.min(np.abs(flat[:, None] - np.array([9.0, 12.0, 18.0])), axis=1) < 1e-6), asset.id
        # Preformed plates measure a chord across each pitch of arc, so the
        # straight-line spacing is a shade under the flat one. Holes land on
        # their stations exactly, so the only slack is the stored centres'
        # rounding to a micron in each axis.
        assert np.all(spacing <= flat + 1e-5), asset.id
        assert np.all(spacing > flat * 0.99), asset.id


# -- units ----------------------------------------------------------------


def _write_binary_stl(path: Path, mesh: Mesh, scale: float = 1.0) -> Path:
    points = mesh.points * scale
    with path.open("wb") as handle:
        handle.write(b" " * 80)
        handle.write(struct.pack("<I", len(mesh.triangles)))
        for triangle in mesh.triangles:
            handle.write(struct.pack("<3f", 0.0, 0.0, 0.0))
            for index in triangle:
                handle.write(struct.pack("<3f", *points[index]))
            handle.write(struct.pack("<H", 0))
    return path


def test_unit_names_convert_to_millimetres():
    assert scale_for_units("mm") == 1.0
    assert scale_for_units("m") == 1000.0
    assert scale_for_units("in") == 25.4
    with pytest.raises(MeshLoadError):
        scale_for_units("furlong")


def test_a_metre_authored_asset_loads_at_the_right_size(tmp_path, catalogue):
    """The fixture the units guard exists for."""
    asset = asset_by_id("levelone-reconstruction-plate-2-7-3-straight-n-0-8h")
    original = load_asset_mesh(asset)
    in_metres = _write_binary_stl(tmp_path / "metres.stl", original, scale=0.001)

    # Loaded as if it were millimetres, it is a thousand times too small.
    naive = load_mesh(in_metres)
    assert naive.extent_mm.max() < 0.2
    with pytest.raises(MeshLoadError, match="unit scale"):
        check_scale(naive, asset.length_mm)

    # Loaded with the scale its metadata should declare, it is correct.
    converted = load_mesh(in_metres, unit_scale=scale_for_units("m"))
    assert converted.extent_mm.max() == pytest.approx(
        original.extent_mm.max(), rel=1e-4
    )
    check_scale(converted, asset.length_mm)


def test_an_unsupported_format_is_refused(tmp_path):
    path = tmp_path / "plate.step"
    path.write_text("not a mesh")
    with pytest.raises(MeshLoadError, match="unsupported mesh format"):
        load_mesh(path)


def test_obj_and_ply_round_trip(tmp_path, catalogue):
    mesh = load_asset_mesh(asset_by_id("levelone-reconstruction-plate-2-7-3-straight-n-0-8h"))

    obj = tmp_path / "plate.obj"
    with obj.open("w") as handle:
        for point in mesh.points:
            handle.write(f"v {point[0]} {point[1]} {point[2]}\n")
        for triangle in mesh.triangles:
            handle.write(f"f {triangle[0] + 1} {triangle[1] + 1} {triangle[2] + 1}\n")
    from_obj = load_mesh(obj)
    assert len(from_obj.triangles) == len(mesh.triangles)
    assert from_obj.genus() == mesh.genus()

    ply = tmp_path / "plate.ply"
    with ply.open("w") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {len(mesh.points)}\n")
        handle.write("property float x\nproperty float y\nproperty float z\n")
        handle.write(f"element face {len(mesh.triangles)}\n")
        handle.write("property list uchar int vertex_indices\nend_header\n")
        for point in mesh.points:
            handle.write(f"{point[0]} {point[1]} {point[2]}\n")
        for triangle in mesh.triangles:
            handle.write(f"3 {triangle[0]} {triangle[1]} {triangle[2]}\n")
    from_ply = load_mesh(ply)
    assert len(from_ply.triangles) == len(mesh.triangles)
    assert from_ply.genus() == mesh.genus()


# -- rigid placement ------------------------------------------------------


def _rigid_case(asset_id: str, seed: int = 3):
    """Move an asset by a known rigid transform and build targets from it."""
    asset = asset_by_id(asset_id)
    mesh = load_asset_mesh(asset)
    rng = np.random.default_rng(seed)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    rotation *= np.sign(np.linalg.det(rotation))
    translation = np.array([12.0, -7.0, 3.0])

    moved_holes = asset.hole_centres_mm @ rotation.T + translation
    axes = asset.hole_axes @ rotation.T
    plate_axis = asset.hole_centres_mm[-1] - asset.hole_centres_mm[0]
    plate_axis /= np.linalg.norm(plate_axis)
    binormals = np.cross(plate_axis @ rotation.T, axes)
    binormals /= np.linalg.norm(binormals, axis=1, keepdims=True)

    clearance = 0.5
    nodes = moved_holes - axes * (clearance + asset.thickness_mm / 2.0)
    targets = plate_targets(nodes, axes, binormals, clearance, asset.thickness_mm)
    fitted = rigid_fit(
        mesh.points,
        mesh.triangles,
        asset.hole_centres_mm,
        asset.hole_axes,
        targets,
        axes,
        binormals,
    )
    return asset, mesh, fitted, rotation, translation


@pytest.mark.parametrize(
    "asset_id",
    ["levelone-reconstruction-plate-2-7-3-straight-n-0-12h", "levelone-reconstruction-plate-2-7-3-angled-n-n-60-8h", "medartis-modus2-1-5-anatomical-3-6-left-9h"],
)
def test_rigid_fit_recovers_a_known_transform(asset_id):
    _, _, fitted, rotation, translation = _rigid_case(asset_id)
    assert np.allclose(fitted.rotation, rotation, atol=1e-9)
    assert np.allclose(fitted.translation, translation, atol=1e-9)
    assert fitted.max_residual_mm < 1e-9


def test_rigid_placement_preserves_the_plate_exactly():
    asset, mesh, fitted, _, _ = _rigid_case("levelone-reconstruction-plate-2-7-3-straight-n-0-12h")

    before = hole_spacings_mm(asset.hole_centres_mm)
    after = hole_spacings_mm(fitted.hole_centres)
    assert np.allclose(before, after, atol=1e-9)

    placed = Mesh(fitted.points, fitted.triangles)
    assert placed.volume_mm3() == pytest.approx(mesh.volume_mm3(), rel=1e-9)
    assert placed.genus() == asset.hole_count
    assert placed.is_watertight()

    # Every internal distance survives, which is what "rigid" means. The
    # axis-aligned bounding box does not, because the plate has been rotated.
    sample = np.linspace(0, len(mesh.points) - 1, 200).astype(int)
    before = np.linalg.norm(
        mesh.points[sample][:, None] - mesh.points[sample][None], axis=-1
    )
    after = np.linalg.norm(
        placed.points[sample][:, None] - placed.points[sample][None], axis=-1
    )
    assert np.abs(before - after).max() < 1e-9


def test_the_placement_is_a_rotation_not_a_reflection():
    _, _, fitted, _, _ = _rigid_case("levelone-reconstruction-plate-2-7-3-straight-n-0-12h")
    assert np.allclose(fitted.rotation @ fitted.rotation.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(fitted.rotation) == pytest.approx(1.0, abs=1e-12)


def test_screw_trajectories_start_at_the_fitted_hole_centres():
    asset, _, fitted, _, _ = _rigid_case("levelone-reconstruction-plate-2-7-3-straight-n-0-12h")
    segments = fitted.screw_trajectories(length_mm=14.0)
    assert segments.shape == (asset.hole_count, 2, 3)
    assert np.allclose(segments[:, 0], fitted.hole_centres)
    # They run into bone, i.e. against the outward hole axis.
    direction = segments[:, 1] - segments[:, 0]
    assert np.allclose(np.linalg.norm(direction, axis=1), 14.0)
    assert np.all(np.einsum("ij,ij->i", direction, fitted.hole_axes) < 0)


def test_the_clearance_lifts_the_plate_off_the_bone():
    nodes = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0]])
    normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    binormals = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    targets = plate_targets(nodes, normals, binormals, 0.8, 2.4)
    assert np.allclose(targets[:, 2], 0.8 + 1.2)
    with pytest.raises(ValueError):
        plate_targets(nodes, normals, binormals, -1.0, 2.4)


def test_kabsch_refuses_too_few_points():
    with pytest.raises(ValueError):
        kabsch(np.zeros((2, 3)), np.zeros((2, 3)))
    with pytest.raises(ValueError):
        kabsch(np.zeros((4, 3)), np.zeros((3, 3)))
