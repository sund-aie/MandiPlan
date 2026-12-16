"""The written guide to the bend keys: every piece once, in the order it is used, in plain
words, and the plate drawn at its real size."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

from mandiplan.bending_instructions import build_instructions
from mandiplan.constants import ATTRIBUTION, DISCLAIMER
from mandiplan.exporting import plate_drawing, step_pictures, write_bending_instructions
from mandiplan.geometry import bending_guide as guide_module
from mandiplan.geometry.bending_guide import KeyStrength, _rotation, plan_bending_guide
from mandiplan.plate_assets import asset_by_id
from mandiplan.plate_catalog import kit_by_id
from mandiplan.render.plate_trim import trim_stock

RECON_20 = "levelone-reconstruction-plate-2-7-3-straight-n-0-20h"
FLOW_MPA = 516.5


def curl(degrees):
    return _rotation([0, 1, 0], np.radians(degrees))


def turn(degrees):
    return _rotation([0, 0, 1], np.radians(degrees))


def twist(degrees):
    return _rotation([1, 0, 0], np.radians(degrees))


def _solved_as(seated, edge):
    """Stand-in for the finite elements: every press key with these tensions, MPa."""

    def solved(guide, key, step=None):
        if key.check or getattr(key.parts[0], "lever_floor", None) is not None:
            return None
        return KeyStrength(seated, edge, "inner", 2.0 * seated, 25.0, guide.strength_mpa(), np.zeros(3))

    return solved


@pytest.fixture(autouse=True)
def quick_strength(monkeypatch):
    monkeypatch.setattr(guide_module, "key_strength", _solved_as(12.0, 20.0))


def _planned(asset, bends):
    """Keys for ``asset`` as supplied, bent at some of its bridges."""
    centres = np.asarray(asset.hole_centres_mm, dtype=float)
    axes = np.asarray(asset.hole_axes, dtype=float)
    frames, places = [np.eye(3)], [centres[0].copy()]
    for j in range(len(centres) - 1):
        half = 0.5 * np.linalg.norm(centres[j + 1] - centres[j])
        bend = bends.get(j, np.eye(3))
        places.append(places[j] + frames[j] @ (np.array([half, 0, 0]) + bend @ np.array([half, 0, 0])))
        frames.append(frames[-1] @ bend)
    return plan_bending_guide(
        centres, axes, np.array(places), np.array([f[:, 2] for f in frames]), np.array([f[:, 0] for f in frames]),
        asset.width_mm, asset.thickness_mm, asset.hole_diameter_mm, kit_by_id("synthes-329-142"),
        bridge_section=(asset.bridge_width_mm, asset.bridge_thickness_mm, FLOW_MPA),
    )


#: Round a jaw, with a turn in the plate's plane, one either way, and a twist too big to press.
BENDS = {1: curl(12.0), 3: turn(10.0), 5: curl(16.0), 6: turn(-8.0) @ curl(9.0), 8: curl(10.0) @ twist(14.0)}


@pytest.fixture(scope="module")
def cut():
    """The 20-hole plate cut to holes 4 to 15, as the plan keeps it."""
    stock = asset_by_id(RECON_20)
    asset, _ = trim_stock(stock, 12, 3)
    return stock, asset


def test_every_piece_is_used_once_in_the_order_the_keys_are_made(cut):
    stock, asset = cut
    guide = _planned(asset, BENDS)
    guide.strengths()
    words = build_instructions(guide, asset, stock, first=3)
    assert words.pieces == [key.name for key in guide.keys]
    assert words.steps[0].kind == "cut" and words.steps[-1].kind == "finish"
    assert [s.number for s in words.steps] == list(range(1, len(words.steps) + 1))
    kinds = [s.kind for s in words.steps[1:-1]]
    # The trays first, as the plate's maker bends in its plane first; the gauge last.
    assert kinds == sorted(kinds, key=["tray", "press", "twist"].index) and kinds[-1] == "twist"
    for step in words.steps[1:-1]:
        key = guide.keys[step.key_index]
        assert step.piece == key.name and step.holes == (key.bridge + 1, key.bridge + 2)
        assert f"holes {key.bridge + 1} and {key.bridge + 2}" in step.does
        assert step.actions[0].endswith(f"{key.name}.")
    # Cutting: holes 4 to 15 of the whole plate are kept, counted 1 to 12 after.
    cutting = words.steps[0]
    assert cutting.whole_plate and cutting.holes == tuple(range(4, 16))
    assert "between holes 3 and 4" in cutting.actions[1] and "between holes 15 and 16" in cutting.actions[1]
    assert "holes 1 to 12" in cutting.actions[3]
    assert any("A plate cutter" in line for line in words.you_need)
    assert words.disclaimer == DISCLAIMER


def test_the_plate_is_described_by_what_is_on_it(cut):
    stock, asset = cut
    words = build_instructions(_planned(asset, BENDS), asset, stock, first=3)
    assert "REF 50-794-20-09" in words.plate and "12 of its 20 holes" in words.plate
    outer, bone = words.faces
    assert "L, 3.0 and R" in outer and "threaded" in outer and "groove" in bone
    hole_one = " ".join(words.hole_one)
    assert "L mark on your left" in hole_one and "hole 1 is the first hole at the L end" in hole_one
    assert "patient's left" in hole_one
    # The L, over the bridge between holes 3 and 4, goes with the holes cut off.
    assert "The L mark is cut off" in hole_one and "hole 4 of the whole plate becomes hole 1" in hole_one
    whole = build_instructions(_planned(stock, {2: curl(10.0)}), stock, stock, first=0)
    assert not any(s.kind == "cut" for s in whole.steps)
    assert "cut off" not in " ".join(whole.hole_one)


def test_each_step_says_which_way_the_plate_goes(cut):
    stock, asset = cut
    guide = _planned(asset, BENDS)
    words = build_instructions(guide, asset, stock, first=3)
    by_piece = {s.piece: s for s in words.steps if s.piece}
    trays = [k for k in guide.keys if k.check and k.kind == "in_plane"]
    for key in trays:
        made = guide.joints[key.bridge].in_plane_made_deg
        swing = "away from you" if made > 0 else "towards you"
        assert swing in " ".join(by_piece[key.name].actions), key.name
    assert {np.sign(guide.joints[k.bridge].in_plane_made_deg) for k in trays} == {-1.0, 1.0}
    for key in guide.keys:
        if not key.check:
            assert "towards the bone face" in by_piece[key.name].does, key.name
            assert any("round pin into hole" in a for a in by_piece[key.name].actions)
    gauge = next(k for k in guide.keys if k.kind == "twist")
    assert "clockwise" in " ".join(by_piece[gauge.name].actions)


def test_each_press_says_how_hard_it_is_and_where_the_key_would_crack(cut):
    stock, asset = cut
    guide = _planned(asset, BENDS)
    pitch = asset.hole_pitch_mm
    width, thickness = asset.bridge_width_mm, asset.bridge_thickness_mm
    # The bridge's fully plastic moment, three-point bending over the lobes' far edges.
    expected = FLOW_MPA * width * thickness**2 / (pitch + 2.0 * guide._lobe_half())
    for key in guide.keys:
        force = guide.bend_force_n(key)
        if key.check:
            assert force is None
        else:
            assert force == pytest.approx(expected, rel=0.01)
            assert 700.0 < force < 1600.0
    words = build_instructions(guide, asset, stock, first=3)
    press = next(s for s in words.steps if s.kind == "press")
    assert any(f"about {expected / 1000:.1f} kN" in note and "would crack at about" in note for note in press.notes)
    assert not guide.force_warnings()


def test_a_key_that_may_crack_before_the_plate_is_bent_is_warned_of(cut, monkeypatch):
    stock, asset = cut
    monkeypatch.setattr(guide_module, "key_strength", _solved_as(60.0, 150.0))
    guide = _planned(asset, BENDS)
    warned = guide.force_warnings()
    assert warned and all("may crack" in line for line in warned)
    assert len(warned) == sum(1 for key in guide.keys if not key.check)
    assert all(line in build_instructions(guide, asset, stock, first=3).warnings for line in warned)


def test_a_resin_short_of_the_hardest_squeeze_is_said_in_plain_words(cut, monkeypatch):
    stock, asset = cut
    # 2.5 times its tension at a hard squeeze, and the edge cracks at 3 kN x 37.5 / 25 = 4.5 kN.
    monkeypatch.setattr(guide_module, "key_strength", _solved_as(15.0, 25.0))
    guide = _planned(asset, BENDS)
    [app_line] = guide.strength_warnings()
    said = build_instructions(guide, asset, stock, first=3).warnings
    # The table keeps the app's own line, every key's figures; the guide says what to do.
    assert app_line not in said
    [line] = [w for w in said if w.startswith("Squeeze each key only until the plate lies flat on it")]
    force = max(guide.bend_force_n(key) for key in guide.keys if not key.check)
    first = next(key for key in guide.keys if not key.check)
    assert f"A bend takes about {force / 1000:.1f} kN on the post." in line
    assert f"The weakest key, {first.name}, would crack at about 4.5 kN ({guide.resin.name}, after steam" in line
    assert "one hand reaches about 3 kN, and with both hands about 5 kN" in line
    assert line.endswith("would take even that.") and guide.resin.name in line
    assert "times" not in line
    # A resin that takes the hardest squeeze is not spoken of.
    monkeypatch.setattr(guide_module, "key_strength", _solved_as(12.0, 20.0))
    plain = _planned(asset, BENDS)
    assert not plain.strength_warnings()
    assert not any(w.startswith("Squeeze each key") for w in build_instructions(plain, asset, stock, first=3).warnings)


def _page_text(document, page: int) -> str:
    return document.getAllText(page).text()


def test_the_written_guide_is_a_pdf_of_every_step_in_order(tmp_path, cut, qt_app):
    from PyQt6.QtPdf import QPdfDocument

    stock, asset = cut
    guide = _planned(asset, BENDS)
    path = write_bending_instructions(tmp_path / "keys-instructions.pdf", guide, asset, stock, first=3,
                                      files={"keys": "keys.stl", "fit_test": "keys-fit-test.stl"})
    assert path.is_file() and path.read_bytes()[:5] == b"%PDF-"
    document = QPdfDocument(None)
    document.load(str(path))
    assert document.pageCount() >= 5
    text = "\n".join(_page_text(document, i) for i in range(document.pageCount()))
    assert "Bending the plate on its printed keys" in text and "REF 50-794-20-09" in text
    assert "keys-fit-test.stl" in text and "Before you start: the fit test" in text
    steps_from = text.index("The steps")
    at = [text.index(f"Step {n}", steps_from) for n in range(1, len(guide.keys) + 3)]
    assert at == sorted(at)
    for key in guide.keys:
        assert f"Step {key.number + 1}" in text and key.name in text
    assert "If something goes wrong" in text and DISCLAIMER in text
    # The disclaimer is at the foot of every page; the attribution is in it, as in every export.
    assert all(DISCLAIMER in _page_text(document, i) for i in range(document.pageCount()))
    assert ATTRIBUTION in _page_text(document, 0)
    assert document.metaData(QPdfDocument.MetaDataField.Author) == ATTRIBUTION


def test_the_plate_is_drawn_at_its_real_size(tmp_path, cut, qt_app):
    """Rendered at 10 pixels a millimetre, the plate's drawing is its own length and width."""
    from PyQt6.QtCore import QSize
    from PyQt6.QtPdf import QPdfDocument

    stock, asset = cut
    guide = _planned(asset, BENDS)
    drawing = plate_drawing(guide, asset, stock, first=3)
    assert len(drawing["loops"]) == stock.hole_count + 1
    assert [name for names in drawing["keys_at"].values() for name, _ in names] and drawing["first"] == 3
    path = write_bending_instructions(tmp_path / "scale.pdf", guide, asset, stock, first=3)
    document = QPdfDocument(None)
    document.load(str(path))
    page = next(i for i in range(document.pageCount()) if "The plate at its real size" in _page_text(document, i))
    size = document.pagePointSize(page)
    per_mm = 10.0
    image = document.render(page, QSize(round(size.width() / 72 * 25.4 * per_mm), round(size.height() / 72 * 25.4 * per_mm)))
    image = image.convertToFormat(image.Format.Format_RGB888)
    pixels = np.frombuffer(image.constBits().asstring(image.sizeInBytes()), dtype=np.uint8)
    pixels = pixels.reshape(image.height(), image.bytesPerLine())[:, : 3 * image.width()].reshape(image.height(), image.width(), 3)
    r, g, b = (pixels[:, :, i].astype(int) for i in range(3))
    # The plate's light green fill, where it is kept: what is cut off is shaded paler.
    plate = (g - r > 25) & (g > 150)
    ys, xs = np.nonzero(plate)
    length = (xs.max() - xs.min() + 1) / per_mm
    width = (ys.max() - ys.min() + 1) / per_mm
    # From cut to cut, through the middles of the bridges: twelve pitches. Within half a
    # millimetre, the drawn edge line taking a little of the fill.
    assert length == pytest.approx(12 * stock.hole_pitch_mm, abs=0.5)
    assert width == pytest.approx(stock.width_mm, abs=0.5)
    # The plate as supplied, uncut, is drawn its whole length.
    whole = write_bending_instructions(tmp_path / "whole.pdf", _planned(stock, {2: curl(10.0)}), stock, stock)
    document = QPdfDocument(None)
    document.load(str(whole))
    page = next(i for i in range(document.pageCount()) if "The plate at its real size" in _page_text(document, i))
    image = document.render(page, QSize(round(size.width() / 72 * 25.4 * per_mm), round(size.height() / 72 * 25.4 * per_mm)))
    image = image.convertToFormat(image.Format.Format_RGB888)
    pixels = np.frombuffer(image.constBits().asstring(image.sizeInBytes()), dtype=np.uint8)
    pixels = pixels.reshape(image.height(), image.bytesPerLine())[:, : 3 * image.width()].reshape(image.height(), image.width(), 3)
    r, g = pixels[:, :, 0].astype(int), pixels[:, :, 1].astype(int)
    ys, xs = np.nonzero((g - r > 25) & (g > 150))
    assert (xs.max() - xs.min() + 1) / per_mm == pytest.approx(stock.length_mm, abs=0.5)


def test_each_key_step_gets_its_picture_off_screen(tmp_path, cut, qt_app):
    stock, asset = cut
    guide = _planned(asset, {1: curl(12.0), 3: turn(10.0)})
    words = build_instructions(guide, asset, stock, first=3)

    def block(size):
        cube = vtk.vtkCubeSource()
        cube.SetXLength(size)
        cube.SetYLength(size)
        cube.SetZLength(size)
        cube.Update()
        return cube.GetOutput()

    plate = block(3.0)
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(plate)
    triangles.Update()
    tris = vtk_to_numpy(triangles.GetOutput().GetPolys().GetConnectivityArray()).reshape(-1, 3)
    points = vtk_to_numpy(triangles.GetOutput().GetPoints().GetData()).astype(float)

    def scene(key, done):
        if key is None:
            return None, None, points, tris
        return block(6.0), (block(20.0) if not key.check else None), points, tris

    pictures = step_pictures(words, guide, scene, (0.3, 0.8, 0.4))
    keyed = [s.number for s in words.steps if s.key_index is not None]
    finish = words.steps[-1].number
    assert set(pictures) == {*keyed, finish}
    for number, picture in pictures.items():
        assert picture is not None and picture.ndim == 3 and picture.shape[2] == 3, number
    path = write_bending_instructions(tmp_path / "pictured.pdf", guide, asset, stock, first=3, scene=scene)
    plain = write_bending_instructions(tmp_path / "plain.pdf", guide, asset, stock, first=3)
    assert path.stat().st_size > plain.stat().st_size + 20_000


def test_the_app_runs_on_after_the_pictures_are_drawn():
    """Pictures drawn, then Qt's event loop run as the app runs it. A window made and
    dropped for each picture crashed the app on macOS: the loop released the window's
    view after VTK had freed the window it calls back into."""
    script = textwrap.dedent(
        """
        import vtk
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QApplication
        from mandiplan.render.instruction_pictures import render_scene

        app = QApplication([])
        sphere = vtk.vtkSphereSource()
        sphere.Update()

        def draw():
            for size in ((320, 240), (200, 200), (320, 240)):
                assert render_scene([(sphere.GetOutput(), (0.4, 0.6, 0.8), 1.0)], "plate", size).shape == (size[1], size[0], 3)

        QTimer.singleShot(100, draw)
        QTimer.singleShot(1200, app.quit)
        app.exec()
        print("ran on")
        """
    )
    repo = Path(__file__).resolve().parents[1]
    run = subprocess.run([sys.executable, "-c", script], cwd=repo, capture_output=True, text=True, timeout=120,
                         env={**os.environ, "PYTHONPATH": str(repo)})
    assert run.returncode == 0, run.stderr[-3000:]
    assert "ran on" in run.stdout
