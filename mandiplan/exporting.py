"""CSV and STL export.

Every exported CSV carries the same non-clinical-use header as the status bar,
because a table of bend angles is exactly the artefact that gets printed and
carried into a workshop.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import vtk

from .constants import ATTRIBUTION, DISCLAIMER
from .geometry.bending_guide import DESIGN_FORCE_N, KEY_SAFETY_FACTOR, MISUSE_FORCE_N, PIN_TEST_PLAYS_MM, PRESS_STEPS
from .geometry.jaw_guide import SCREW_DEPTH_MM
from .geometry.plate import PlatePlan, ribbon_mesh
from .render.convert import triangles_to_polydata

BEND_COLUMNS = [
    "node",
    "cumulative_mm",
    "in_plane_bend_deg",
    "out_of_plane_bend_deg",
    "twist_deg",
    "segment_length_mm",
]

_SIGN_CONVENTIONS = [
    "Sign conventions (right-hand rule, degrees):",
    "  in-plane bend      rotation about the outward surface normal n; positive is",
    "                     counter-clockwise seen from the plate's outer face.",
    "  out-of-plane bend  rotation about the binormal b = t x n; positive lifts the",
    "                     plate away from the bone, negative bends it into the bone.",
    "  twist              rotation of the plate's outer face about the direction of",
    "                     travel t; positive is right-handed about t.",
]


#: Binary STL keeps an 80-byte header ahead of the triangle count, and two
#: spare bytes on every triangle. The attribution goes in both, so stripping
#: the header alone does not remove it.
_STL_HEADER_BYTES = 80


def stamp_stl(path: Path, attribution: str = ATTRIBUTION) -> Path:
    """Write the attribution into a binary STL's header and attribute bytes.

    The header is the conventional place and survives most round-trips. The
    per-triangle attribute field is a second copy in the geometry block, so a
    tool that rewrites the header still carries the credit. Neither is
    tamper-proof — any file can be edited — but both travel with the mesh
    through ordinary use.
    """
    data = bytearray(path.read_bytes())
    if len(data) < _STL_HEADER_BYTES + 4:
        return path

    header = attribution.encode("utf-8", "replace")[:_STL_HEADER_BYTES]
    data[: len(header)] = header
    data[len(header) : _STL_HEADER_BYTES] = b" " * (_STL_HEADER_BYTES - len(header))

    count = int.from_bytes(data[_STL_HEADER_BYTES : _STL_HEADER_BYTES + 4], "little")
    mark = attribution.encode("utf-8", "replace")
    start = _STL_HEADER_BYTES + 4
    for triangle in range(count):
        offset = start + triangle * 50 + 48
        if offset + 2 > len(data):
            break
        data[offset] = mark[(triangle * 2) % len(mark)]
        data[offset + 1] = mark[(triangle * 2 + 1) % len(mark)]
    path.write_bytes(bytes(data))
    return path


def read_stl_attribution(path: Path) -> str:
    """The attribution recovered from a binary STL header, for checking."""
    with Path(path).open("rb") as handle:
        return handle.read(_STL_HEADER_BYTES).decode("utf-8", "replace").rstrip()


def _write_header(handle, lines: list[str]) -> None:
    handle.write(f"# {DISCLAIMER}\n")
    handle.write(f"# {ATTRIBUTION}\n")
    for line in lines:
        handle.write(f"# {line}\n")


def asset_provenance_lines(asset=None, fitted=None, bent=None, contact=None) -> list[str]:
    """Which plate this plan was made with, and what that plate actually is.

    A plan that names a plate has to say whether that plate is a licensed
    exact asset, or modelled on the maker's drawings or measured by hand, and
    how it was placed. Anything less invites the file being read as more.
    """
    if asset is None:
        return ["plate asset: none selected"]
    lines = [
        f"plate asset id: {asset.id}",
        f"plate asset: {asset.name}",
        f"plate asset status: {asset.status_label}",
        f"plate asset exact geometry: {str(asset.exact).lower()}",
        f"plate asset source: {asset.provenance}",
        f"plate asset licence: {asset.licence}",
        f"plate thickness: {asset.thickness_mm:.2f} mm",
        f"plate holes: {asset.hole_count} at {asset.hole_pitch_mm:.2f} mm pitch",
    ]
    if fitted is not None:
        lines.append(
            "plate placement: rigid (rotation and translation only; no scaling)"
        )
        lines.append(
            f"plate placement residual: max {fitted.max_residual_mm:.2f} mm, "
            f"rms {fitted.rms_residual_mm:.2f} mm"
        )
        for warning in fitted.warnings:
            lines.append(f"plate fit warning: {warning}")
    if bent is not None:
        lines.append(
            "plate deformation: controlled bending; screw-hole neighbourhoods "
            "held rigid, inter-hole bridges swept onto the path"
        )
        finite = [a for a in bent.bend_angles_deg if a == a]
        if finite:
            lines.append(f"plate maximum bend at a hole: {max(finite):.1f} deg")
        for problem in bent.problems:
            lines.append(f"plate deformation problem: {problem}")
    else:
        lines.append("plate deformation: none (rigid placement only)")
    if contact is not None:
        lines.append(
            f"plate-to-bone clearance: min {contact.clearance_mm.min():.2f} mm, "
            f"max {contact.clearance_mm.max():.2f} mm"
        )
        lines.append(
            f"screw holes colliding with bone: {int(contact.collisions.sum())}; "
            f"over-gapped: {int(contact.excessive_gaps.sum())}; "
            f"poorly angled: {int(contact.poor_screw_angles.sum())}"
        )
        for problem in contact.problems:
            lines.append(f"plate contact problem: {problem}")
    if asset.notice:
        lines.append(f"NOTE: {asset.notice}")
    return lines


def write_bend_csv(
    path: str | Path,
    plan: PlatePlan,
    width_mm: float,
    thickness_mm: float,
    asset=None,
    fitted=None,
    bent=None,
    contact=None,
) -> Path:
    """Write the plate bend table, units in the column names."""
    path = Path(path)
    lines = [
        "MandiPlan reconstruction-plate bend instructions",
        f"screw-hole pitch: {plan.pitch_mm:.2f} mm",
        f"bending template ribbon: {width_mm:.2f} mm wide x {thickness_mm:.2f} mm thick",
        f"nodes: {len(plan.nodes)}",
        f"total plate length along the path: {plan.total_length_mm:.2f} mm",
        "",
        *asset_provenance_lines(asset, fitted, bent, contact),
        "",
        *_SIGN_CONVENTIONS,
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        _write_header(handle, lines)
        writer = csv.writer(handle)
        writer.writerow(BEND_COLUMNS)
        for node in plan.bends:
            writer.writerow(
                [
                    node.index,
                    f"{node.cumulative_mm:.3f}",
                    _num(node.in_plane_deg),
                    _num(node.out_of_plane_deg),
                    _num(node.twist_deg),
                    _num(node.segment_length_mm),
                ]
            )
    return path


def write_steps_csv(
    path: str | Path, steps, system, kit, fit=None
) -> Path:
    """Write the bench bending steps for one plate system and one kit."""
    path = Path(path)
    references = {getattr(step, "distance_origin", "cut end") for step in steps}
    if len(references) > 1:
        raise ValueError("A bench table must use one distance reference.")
    reference = next(iter(references), "cut end")
    distance_column = "distance_from_hole_1_mm" if reference == "hole 1" else "distance_from_cut_end_mm"
    lines = [
        "MandiPlan plate bending steps",
        f"plate system: {system.name}",
        f"bending kit: {kit.name}",
        f"distances are measured along hole centres from {reference}",
    ]
    if fit is not None:
        lines.append(f"fit: {fit.verdict}")
        lines.extend(f"problem: {p}" for p in fit.problems)
    lines.append(
        "plate dimensions here are generic profiles by size class; check them "
        "against the specification sheet of the system you are holding"
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        _write_header(handle, lines)
        writer = csv.writer(handle)
        writer.writerow(["step", "kind", distance_column, "angle_deg",
                         "instrument", "instruction"])
        for step in steps:
            writer.writerow([
                step.order,
                step.kind,
                _num(step.distance_mm),
                _num(step.angle_deg),
                step.instrument,
                step.text,
            ])
    return path


def write_plan_summary_csv(path: str | Path, rows: list[tuple[str, str]], title: str) -> Path:
    """Write a two-column quantity/value summary (resection readout, measurements)."""
    path = Path(path)
    with path.open("w", newline="", encoding="utf-8") as handle:
        _write_header(handle, [title])
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value"])
        writer.writerows(rows)
    return path


def write_plate_stl(path: str | Path, fitted) -> Path:
    """Write the fitted plate — the real asset mesh under its placement.

    This is the same geometry the viewport draws. There is no separate proxy
    to fall out of step with it.
    """
    path = Path(path)
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetFileTypeToBinary()
    writer.SetInputData(triangles_to_polydata(fitted.points, fitted.triangles))
    writer.Write()
    return stamp_stl(path)


def write_template_stl(
    path: str | Path, plan: PlatePlan, width_mm: float, thickness_mm: float
) -> Path:
    """Write a plain swept bending template as a binary STL.

    This is a bending aid, not the implant: a rectangular ribbon along the
    planned path, for marking a blank. It is never what the plate looks like —
    use :func:`write_plate_stl` for the plate itself.
    """
    path = Path(path)
    points, triangles = ribbon_mesh(plan, width_mm, thickness_mm)
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetFileTypeToBinary()
    writer.SetInputData(triangles_to_polydata(points, triangles))
    writer.Write()
    return stamp_stl(path)


def write_surface_stl(path: str | Path, polydata) -> Path:
    """Write any surface (e.g. the resected fragment) as a binary STL."""
    path = Path(path)
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(polydata)
    triangles.Update()
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetFileTypeToBinary()
    writer.SetInputData(triangles.GetOutput())
    writer.Write()
    return stamp_stl(path)


def _num(value: float) -> str:
    return "" if not np.isfinite(value) else f"{value:.3f}"


def write_bending_guide(path: str | Path, guide, asset=None, bed=None, printer_name: str = "") -> tuple[Path, Path]:
    """Write the bend keys, laid out to print, and their table as CSV.

    ``path`` is the first bed, every key lying on its flat side on the build plate,
    which is also its lowest and so its quickest way up; further beds are ``-bed-2``
    and so on. No supports are added: the printer's own software adds them if they
    are wanted. Beside it: ``-fit-test``, to print first, a folder ``-keys`` of each
    key's solid alone, and the table with the same name as ``path``.
    """
    from .resins import cycle_words
    from .render.bending_guide_mesh import fit_test_ready_to_print, key_solids, keys_on_beds

    path = Path(path)
    bed = np.asarray(bed if bed is not None else (119.0, 67.0, 75.0), dtype=float)
    written = []

    def save(target: Path, mesh) -> None:
        triangles = vtk.vtkTriangleFilter()
        triangles.SetInputData(mesh)
        triangles.Update()
        writer = vtk.vtkSTLWriter()
        writer.SetFileName(str(target))
        writer.SetFileTypeToBinary()
        writer.SetInputData(triangles.GetOutput())
        writer.Write()
        stamp_stl(target)
        written.append(target)

    solids = key_solids(guide)
    if solids:
        for number, plate in enumerate(keys_on_beds([solid for _, solid in solids], bed), 1):
            save(path if number == 1 else path.with_name(f"{path.stem}-bed-{number}{path.suffix}"), plate)
        folder = path.with_name(path.stem + "-keys")
        folder.mkdir(exist_ok=True)
        for name, solid in solids:
            save(folder / f"key-{name}.stl", solid)
    test_print = path.with_name(path.stem + "-fit-test.stl")
    save(test_print, fit_test_ready_to_print(guide, bed))

    beds = sum(1 for item in written if item == path or item.stem.startswith(f"{path.stem}-bed-"))
    table = path.with_suffix(".csv")
    head = guide.head
    pin = f"{guide.pin_diameter_mm:.2f}"
    if guide.hole_stretch_mm:
        pin += f" x {guide.pin_diameter_mm + guide.hole_stretch_mm:.2f}"
    checks = guide.checks()
    strengths = guide.strengths()
    press = [(key, result) for key, result in zip(guide.keys, checks) if not key.check]
    solved = [(key, result) for key, result in zip(guide.keys, strengths) if result is not None]
    resin = guide.resin
    cycle = cycle_words(guide.sterilisation)
    lines = [
        "MandiPlan bend keys",
        f"plate: {asset.name} ({asset.status_label}); {len(guide.centres)} holes"
        if asset is not None else f"plate: {len(guide.centres)} holes",
        f"plate section: {guide.width_mm:.2f} mm wide x {guide.thickness_mm:.2f} mm thick; pins {pin} mm at the base "
        "for this plate's bore, the first of each key round and the rest flattened along the plate",
        f"bender: {guide.kit.name}" + (f"; head {head.source}" if head.source else ""),
        f"print: {path.name}" + (f" and {beds - 1} more bed(s)" if beds > 1 else "")
        + (f" for {printer_name}" if printer_name else "")
        + " has every key lying on its flat side on the build plate, its lowest and so quickest way up, with no "
        "supports: print it as it is, or let your printer's software lift the keys and add its own. Keep each key "
        "on its side. 100% scale, a rigid resin. "
        f"The folder {path.stem}-keys has each key alone, in the same pose",
        f"print {test_print.name} first. Bend a spare plate on its key, and lay the gauge on it: flush means the "
        "springback allowance is right. If it stays short of the gauge, raise Extra overbend by the angle missing "
        "and export again. Before that, colour the underside of the bender's head with a felt-tip and squeeze the "
        "key gently in it, with no plate: the colour should come off on the key's two raised seats, one either side "
        "of the middle, and not on the middle or the ends. If it does not, measure the head again. Its tab has pins of "
        + ", ".join(f"{p:.2f}" for p in PIN_TEST_PLAYS_MM)
        + " mm play per side, marked 1, 2 and 3: set Pin play to the tightest that goes into a hole of the plate by hand",
        "use: one key per bend, in the order below, each with its name raised on it. A keys are for bends in the "
        "plate's own plane: make those with your in-plane bender, checking on the key until the plate lies flat on it "
        "with every pin in its hole. B keys are pressed: seat the pins in the two holes the key names, put it up into "
        "the bender's arch with the post under the bridge, and squeeze until the plate lies flat on the key. There it "
        "stops: squeeze no harder than it takes to get there. Let go, and go on to the next key",
        "the faces of a key are the plate's finished shape plus an allowance for springback. Springback figures are "
        "model estimates; the plate on the printed jaw decides",
        f"checked: each B key's press was followed in {PRESS_STEPS} steps from the plate reaching it to the stop. "
        + (
            f"At the closest, the rest of the plate stays {min(r.plate_clear_of_key_mm for _, r in press):.2f} mm off "
            f"the keys and {min(r.plate_clear_of_head_mm for _, r in press):.2f} mm off the bender's head, and the "
            f"pins {min(r.pin_clear_mm for _, r in press):.2f} mm off their holes' walls. The head opens "
            f"up to {max(r.opening_mm for _, r in press):.1f} mm to take the plate and key"
            if press else "there are no B keys"
        ),
        (
            f"strength: each B key solved by finite elements as printed, {DESIGN_FORCE_N:.0f} N on the post (a very "
            "hard one-handed squeeze), the head bearing on its two seats, then on one edge of them only. "
            f"Resin: {getattr(resin, 'name', 'none')}, {cycle}: trusted with {guide.strength_mpa():.0f} MPa. "
            f"Keys take {min(r.margin for _, r in solved):.1f} to {max(r.margin for _, r in solved):.1f} times their "
            f"tension (wanted: {KEY_SAFETY_FACTOR:.0f}); the first would crack at about "
            f"{min(r.breaks_at_n for _, r in solved) / 1000:.1f} kN (wanted: at least {MISUSE_FORCE_N / 1000:.0f} kN). "
            "The model is linear and a voxel mesh: the figures carry an allowance for it, and a key printed and "
            "squeezed to breaking on the bench is the real test"
            if solved else "strength: no key is pressed"
        ),
        f"alloy for the springback estimate: {guide.alloy_name or 'none'}",
        f"shape: the plan's small turns are gathered into {len(guide.keys)} bends; every hole of the plate these "
        f"keys make is within {guide.deviation_mm:.1f} mm of the plan",
        "angles follow the bend table: in-plane positive counter-clockwise seen from the outer "
        "face, out-of-plane positive away from the bone, twist right-handed along the plate",
    ]
    forces = [guide.bend_force_n(key) for key in guide.keys]
    if any(force is not None for force in forces):
        made = [force for force in forces if force is not None]
        lines.append(
            f"force: each B key's bend takes about {min(made) / 1000:.1f} to {max(made) / 1000:.1f} kN on the "
            "post, the plate's bridge bending right through over the far edges of its two lobes "
            + (
                f"({guide.bridge_section[0]:.2f} mm wide by {guide.bridge_section[1]:.2f} mm thick, flowing at "
                f"{guide.bridge_section[2]:.0f} MPa); an estimate, to compare with where each key would crack"
                if guide.bridge_section else ""
            )
        )
    lines.extend(
        f"warning: {warning}"
        for warning in [*guide.warnings, *guide.check_warnings(), *guide.strength_warnings(), *guide.force_warnings()]
    )
    with table.open("w", newline="", encoding="utf-8") as handle:
        _write_header(handle, lines)
        out = csv.writer(handle)
        out.writerow(["order", "key", "type", "holes", "pins in holes", "from hole 1 (mm)", "bend (deg)",
                      "stop angle (deg)", "in-plane (deg)", "out-of-plane (deg)", "twist (deg)",
                      "plate clear of key (mm)", "plate clear of head (mm)", "pins clear (mm)",
                      f"tension at {DESIGN_FORCE_N:.0f} N, seated (MPa)", "strength margin (times)",
                      "cracks at (kN)", "bend takes (kN)", "checked", "instruction"])
        for key, result, strength, force in zip(guide.keys, checks, strengths, forces):
            joint = guide.joints[key.bridge]
            position = 0.5 * (guide.stock_distances[key.bridge] + guide.stock_distances[key.bridge + 1])
            out.writerow(
                [
                    key.number,
                    key.name,
                    "check" if key.check else "press",
                    f"{key.bridge + 1}-{key.bridge + 2}",
                    " ".join(str(i + 1) for i in key.pinned),
                    f"{position:.2f}",
                    f"{key.angle_deg:.2f}",
                    f"{key.stop_angle_deg:.2f}",
                    f"{joint.in_plane_made_deg if key.kind == 'in_plane' else 0.0:.2f}",
                    f"{joint.out_of_plane_made_deg if key.kind != 'in_plane' else 0.0:.2f}",
                    f"{joint.twist_made_deg if key.kind != 'in_plane' else 0.0:.2f}",
                    f"{result.plate_clear_of_key_mm:.2f}",
                    "" if key.check else f"{result.plate_clear_of_head_mm:.2f}",
                    f"{result.pin_clear_mm:.2f}",
                    "" if strength is None else f"{strength.seated_mpa:.1f}",
                    "" if strength is None else f"{strength.margin:.1f}",
                    "" if strength is None else f"{strength.breaks_at_n / 1000:.1f}",
                    "" if force is None else f"{force / 1000:.2f}",
                    "yes" if result.ok and (strength is None or strength.ok) else "see warning",
                    guide.instruction(key),
                ]
            )
    return path, table


def plate_drawing(guide, asset, stock=None, first: int = 0) -> dict:
    """What the written guide draws of the plate at full size: the stock's outline and
    holes seen from its outer face, its marks, what is kept of it, and the keys at each
    bridge of the plate as kept."""
    from .geometry.plate_outline import outline_loops
    from .plate_assets import load_asset_mesh

    stock = stock or asset
    mesh = load_asset_mesh(stock)
    keys_at: dict[int, list[tuple[str, str]]] = {}
    marks = np.zeros((0, 3, 2))
    try:
        from .render.marking import marking_in_plate_space

        points, triangles = marking_in_plate_space(stock)
        if len(triangles):
            corners = points[triangles]
            facing = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
            # The letters' face, as the model etches it, each turned the same way round.
            face = corners[np.abs(facing[:, 2]) > 0.5 * np.linalg.norm(facing, axis=1)][:, :, :2]
            turn = (face[:, 1, 0] - face[:, 0, 0]) * (face[:, 2, 1] - face[:, 0, 1]) - (
                face[:, 1, 1] - face[:, 0, 1]) * (face[:, 2, 0] - face[:, 0, 0])
            face[turn < 0] = face[turn < 0][:, ::-1]
            marks = face
    except (RuntimeError, ValueError):
        pass
    for key in guide.keys:
        kind = "twist" if key.kind == "twist" else "tray" if key.check else "press"
        keys_at.setdefault(int(key.bridge), []).append((key.name, kind))
    return {
        "loops": outline_loops(mesh.points, mesh.triangles),
        "holes": np.asarray(stock.hole_centres_mm, dtype=float)[:, :2],
        "first": int(first),
        "count": int(asset.hole_count),
        "seat_mm": float(getattr(stock, "seat_diameter_mm", 0.0) or 0.0),
        "marks": [dict(m) for m in (stock.marking or ())],
        "mark_triangles": marks,
        "colour": tuple(getattr(stock, "colour", (0.7, 0.7, 0.7))),
        "keys_at": keys_at,
    }


def step_pictures(instructions, guide, scene, plate_colour) -> dict:
    """A picture for each step that has one, by step number: each key with the plate on
    it at its stop, and the plate as finished. ``scene(key, done)`` gives the rehearsal's
    ``(key mesh, head mesh, plate points, plate triangles)``. A picture that cannot be
    drawn is left out, and the step is written without it."""
    from .render.convert import triangles_to_polydata
    from .render.instruction_pictures import key_picture, plate_picture

    pictures = {}
    for step in instructions.steps:
        try:
            if step.key_index is not None:
                key = guide.keys[step.key_index]
                solid, head, points, triangles = scene(key, False)
                view = "press" if step.kind == "press" else "tray"
                pictures[step.number] = key_picture(
                    solid, head, triangles_to_polydata(points, triangles), plate_colour, view
                )
            elif step.kind == "finish":
                _, _, points, triangles = scene(None, True)
                pictures[step.number] = plate_picture(triangles_to_polydata(points, triangles), plate_colour)
        except (RuntimeError, ValueError):
            pictures[step.number] = None
    return pictures


def write_bending_instructions(path: str | Path, guide, asset, stock=None, first: int = 0,
                               scene=None, files: dict | None = None) -> Path:
    """The written guide to the bend keys, as a PDF: what each printed piece is and what
    to do with it, in order, with the plate drawn at full size and, given ``scene`` (see
    :func:`step_pictures`), a picture of each step."""
    from .bending_instructions import build_instructions
    from .render.instructions_pdf import write_instructions_pdf

    stock = stock or asset
    instructions = build_instructions(guide, asset, stock, first, files)
    pictures = step_pictures(instructions, guide, scene, getattr(asset, "colour", (0.7, 0.7, 0.7))) if scene else {}
    centres = np.asarray(stock.hole_centres_mm, dtype=float)
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centres, axis=0), axis=1))])
    return write_instructions_pdf(
        path, instructions, plate_drawing(guide, asset, stock, first), pictures, guide.stock_distances, along
    )


def fibula_plan_lines(graft) -> list[str]:
    """What the fibula plan is, in words, for the head of its table."""
    plan, fibula = graft.plan, graft.fibula
    first, second = graft.end_names()
    end = first if plan.pedicle_end == "first" else second
    lines = [
        f"Fibula graft: {len(plan.pieces)} piece(s) from the {fibula.side} fibula, found "
        f"{fibula.length_mm:.0f} mm long in the leg CT as far as it is bone at {graft.threshold:.0f} HU.",
        "Distances up the fibula are from the tip of the lateral malleolus as found in the CT; "
        "where each cut crosses the middle of the bone.",
        f"Fibula kept at the ankle: {graft.distal_keep_mm:.0f} mm; at the knee: {graft.proximal_keep_mm:.0f} mm.",
        f"Taken: {plan.harvest_mm[0]:.1f} to {plan.harvest_mm[1]:.1f} mm up the fibula "
        f"({plan.harvest_length_mm:.1f} mm); {plan.above_graft_mm:.0f} mm more is free above it for the vessels.",
        f"The pieces keep within {plan.deviation_mm:.1f} mm of the rebuilt jaw; the vessels leave from the {end}.",
        f"Each joint is a closing wedge; no piece is twisted on the next. The cutting guide sits on "
        f"the {graft.guide_face} face"
        + (", made as a harvest guide and a cage." if graft.guide_kind == "harvest" else ", every cut made in the leg."),
        f"Saw blade: {graft.blade().label}.",
        *graft.blade_lean_lines(),
    ]
    for part in graft.guide_parts:
        lines.append(f"Following the {part.name}'s use: " + " ".join(part.check.lines()))
    for hole, reason in graft.refused_drills:
        lines.append(f"Plate hole {hole} is on the graft but not drilled: it {reason}.")
    lines.extend(f"Warning: {w}" for w in plan.warnings)
    found, more = graft.vessel_report()
    lines.extend(f"Vessels: {line}" for line in found)
    lines.extend(f"Warning: {w}" for w in more)
    lines.append(
        "Runoff (both tibial arteries to the foot) confirmed by the radiologist, as the user ticked it: "
        + ("yes." if graft.side in graft.runoff_confirmed else "no.")
    )
    return lines


def write_fibula_table(path: str | Path, graft) -> Path:
    """The cut list: every piece, where its cuts are on the fibula, and how they lean."""
    path = Path(path)
    plan = graft.plan
    up_the_leg = plan.pieces_up_the_leg()
    order = {piece.number: k + 1 for k, piece in enumerate(up_the_leg)}
    with path.open("w", newline="") as handle:
        _write_header(handle, fibula_plan_lines(graft))
        writer = csv.writer(handle)
        writer.writerow(
            [
                "piece (along the jaw)",
                "up the leg",
                "length (mm)",
                "lower cut (mm up the fibula)",
                "upper cut (mm up the fibula)",
                "lower cut lean (deg)",
                "upper cut lean (deg)",
                "joint to the next piece along the jaw (deg)",
                "bone between it and the piece above it on the leg (mm)",
            ]
        )
        for k, piece in enumerate(plan.pieces):
            above = next((p for p in up_the_leg if p.s_distal > piece.s_proximal), None)
            writer.writerow(
                [
                    piece.number,
                    order[piece.number],
                    _num(piece.length_mm),
                    _num(piece.s_distal),
                    _num(piece.s_proximal),
                    _num(piece.distal_face.lean_deg),
                    _num(piece.proximal_face.lean_deg),
                    _num(plan.joint_angles_deg[k]) if k < len(plan.joint_angles_deg) else "",
                    _num(above.s_distal - piece.s_proximal) if above is not None else "",
                ]
            )
    return path


def write_fibula_drills(path: str | Path, graft) -> Path:
    """The plate's holes drilled through the guide: which piece each is in, the
    drill, how deep it goes, and whether the cage is pinned through it."""
    path = Path(path)
    parts = {part.kind: part for part in graft.guide_parts}
    drilling = parts.get("harvest") or parts.get("in_situ")
    cage = parts.get("cage")
    pinned = {d.hole for d in cage.guide.drills} if cage is not None else set()
    with path.open("w", newline="") as handle:
        _write_header(handle, fibula_plan_lines(graft))
        writer = csv.writer(handle)
        writer.writerow(
            [
                "plate hole",
                "piece (along the jaw)",
                "drill (mm)",
                "depth from the sleeve's top to 1 mm past the far cortex (mm)",
                "pinned in the cage",
            ]
        )
        for drill in drilling.guide.drills if drilling is not None else []:
            writer.writerow(
                [
                    drill.hole,
                    drill.piece,
                    _num(drill.diameter),
                    _num(drill.top - drill.exit + 1.0),
                    ("yes" if drill.hole in pinned else "no") if cage is not None else "",
                ]
            )
    return path


def write_fibula_guide(path: str | Path, graft) -> tuple[list[Path], Path]:
    """The fibula cutting guide, as checked, in its parts (one guide; or a
    harvest guide and its cage), its cut list, and the plate's holes it drills."""
    path = Path(path)
    if not graft.guide_parts and not graft.make_guide():
        raise ValueError("there is no fibula plan to make a guide for")
    parts = graft.guide_parts
    stls = []
    for part in parts:
        name = path if len(parts) == 1 else path.with_name(f"{path.stem}-{part.kind.replace('_', '-')}.stl")
        stls.append(write_surface_stl(name, part.mesh))
    table = write_fibula_table(path.with_name(path.stem + "-cuts.csv"), graft)
    if any(part.guide.drills for part in parts):
        write_fibula_drills(path.with_name(path.stem + "-drills.csv"), graft)
    return stls, table


def write_jaw_guide(path: str | Path, jaw) -> tuple[list[Path], Path]:
    """The guide for the jaw's cuts, as checked, in its pieces, and a table of
    its cuts, screws and the plate's holes it drills, under what its check found."""
    path = Path(path)
    if not jaw.parts and not jaw.make():
        raise ValueError("the jaw's guide could not be made for these cuts")
    stls = []
    for k, part in enumerate(jaw.parts):
        name = path if len(jaw.parts) == 1 else path.with_name(f"{path.stem}-cut-{part.guide.cuts[0].number}.stl")
        stls.append(write_surface_stl(name, part.mesh))
    table = path.with_name(path.stem + ".csv")
    blade = jaw.blade()
    with table.open("w", newline="") as handle:
        _write_header(handle, [f"Blade: {blade.label}; slots {jaw.slot_mm:.2f} mm.", *jaw.lines()])
        writer = csv.writer(handle)
        writer.writerow(["what", "number", "piece", "where along the arch (mm)", "height over the lower border (mm)",
                         "size (mm)", "depth (mm)", "from its cut (mm)"])
        for part in jaw.parts:
            for cut in part.guide.cuts:
                writer.writerow(["cut", cut.number, part.name, _num(cut.s), "", _num(jaw.slot_mm),
                                 _num(cut.high - cut.low), ""])
            for drill in part.guide.drills:
                writer.writerow(["plate hole drilled", drill.hole, part.name, "", "", _num(drill.diameter),
                                 _num(drill.top - drill.exit + 1.0), ""])
            for k, screw in enumerate(part.guide.screws):
                writer.writerow(["screw, monocortical", k + 1, part.name, _num(screw.s_mm),
                                 _num(screw.above_border_mm), "2.0", _num(SCREW_DEPTH_MM), _num(screw.from_cut_mm)])
    return stls, table


def write_fibula_pieces(path: str | Path, graft) -> Path:
    """The fibula's pieces where they go in the jaw, as one STL."""
    pieces = [p for p in graft.pieces_in_jaw if p.GetNumberOfPoints()]
    if not pieces:
        raise ValueError("there are no fibula pieces to export")
    append = vtk.vtkAppendPolyData()
    for piece in pieces:
        append.AddInputData(piece)
    append.Update()
    return write_surface_stl(path, append.GetOutput())
