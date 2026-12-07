"""The written guide to the bend keys: what each printed piece is, and what to do with
it, in order, in plain words.

The keys' table gives the numbers; this gives the bench a sequence it can follow with
the plate in one hand. It is built from the guide the keys were made from, so the two
always agree, and it has no Qt or VTK in it: :mod:`mandiplan.render.instructions_pdf`
lays it out on paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .constants import DISCLAIMER
from .geometry.bending_guide import DESIGN_FORCE_N, FIT_TEST_ANGLE_DEG, MISUSE_FORCE_N, PIN_TEST_PLAYS_MM

#: A turn or twist smaller than this, degrees, is not worth a word.
SMALL_DEG = 1.0


@dataclass
class Step:
    """One thing to do at the bench, and the piece it is done with."""

    number: int
    title: str
    piece: str  # the name raised on the printed piece, or "" for none
    kind: str  # "cut", "press", "tray", "twist" or "finish"
    holes: tuple[int, ...]  # the holes it is about, numbered as the plate is used
    does: str  # what it does to the plate, in a line
    actions: list[str]
    check: str  # how to know it is done right
    notes: list[str] = field(default_factory=list)
    key_index: int | None = None  # into the guide's keys
    #: Its holes are counted along the whole plate, before it is cut.
    whole_plate: bool = False


@dataclass
class Instructions:
    """The written guide, as text."""

    title: str
    plate: str
    files: list[str]
    you_need: list[str]
    names: list[str]
    faces: list[str]
    hole_one: list[str]
    fit_test: list[str]
    steps: list[Step]
    trouble: list[tuple[str, str]]
    warnings: list[str]
    disclaimer: str = DISCLAIMER

    @property
    def pieces(self) -> list[str]:
        """The printed pieces in the order they are used."""
        return [step.piece for step in self.steps if step.piece]


def _deg(value: float) -> str:
    return f"{abs(value):.0f}°" if abs(value) >= 1.0 else f"{abs(value):.1f}°"


def plate_words(asset, stock=None) -> str:
    """The plate in a line: what it is, its maker's number, and what is kept of it."""
    stock = stock or asset
    name = stock.name
    brand = getattr(stock, "brand", "") or ""
    if brand and brand.lower() not in name.lower():
        name = f"{brand} {name[0].lower()}{name[1:]}"
    ref = f" (REF {stock.ref})" if getattr(stock, "ref", "") else ""
    kept = (
        f"; {asset.hole_count} of its {stock.hole_count} holes are used"
        if asset.hole_count < stock.hole_count else ""
    )
    return f"{name}{ref}{kept}."


def face_words(stock) -> list[str]:
    """How to tell the plate's two faces apart, from what it has on each."""
    marks = [str(m.get("text", "")).strip() for m in (stock.marking or ()) if str(m.get("text", "")).strip()]
    outer = "The outer face is the one with the screw seats: the cone-shaped openings round each hole"
    if getattr(stock, "locking", False):
        outer += ", threaded inside"
    if marks:
        listed = ", ".join(marks[:-1]) + f" and {marks[-1]}" if len(marks) > 1 else marks[0]
        outer += f". The marks {listed} are on it too"
    outer += ". It faces away from the bone."
    bone = "The bone face is flat round the holes"
    if getattr(stock, "bone_groove_depth_mm", 0.0) > 0.0:
        bone += ", with a smooth groove across the plate between each two holes"
    bone += ". It goes against the bone."
    return [outer, bone]


def _marked(stock) -> dict[str, float]:
    """Where along the stock each mark is, as a hole position: 3.5 is between holes 3 and 4."""
    centres = np.asarray(stock.hole_centres_mm, dtype=float)
    if len(centres) < 2:
        return {}
    along = centres[-1] - centres[0]
    along = along / max(float(np.linalg.norm(along)), 1e-9)
    stations = (centres - centres[0]) @ along
    out = {}
    for mark in stock.marking or ():
        text = str(mark.get("text", "")).strip()
        if not text:
            continue
        x = float((np.asarray(mark["origin"], dtype=float) - centres[0]) @ along)
        out[text] = float(np.interp(x, stations, np.arange(1, len(stations) + 1)))
    return out


def hole_one_words(stock, first: int, count: int) -> list[str]:
    """Which end of the plate is hole 1, and how the holes are counted."""
    from .plate_assets import marked_ends, same_both_ways

    ends = marked_ends(stock)
    marks = _marked(stock)
    lines = []
    if ends is not None:
        start = "L" if ends == "L first" else "R"
        other = "R" if start == "L" else "L"
        lines.append(
            f"Hold the plate outer face up with the {start} mark on your left, so that the marks read the right "
            f"way up. The holes are counted from the left: hole 1 is the first hole at the {start} end."
        )
        lines.append(
            f"In this plan the {start} end goes on the patient's {'left' if start == 'L' else 'right'} and the "
            f"{other} end on the patient's {'right' if start == 'L' else 'left'}."
        )
        if count < stock.hole_count and first > 0:
            near = marks.get(start)
            if near is not None and near < first + 1:
                far = marks.get(other)
                stays = far is not None and first + 1 < far < first + count
                lines.append(
                    f"The {start} mark is cut off with the holes before hole {first + 1}: put a felt-tip dot on the "
                    "outer face by the first hole kept, before you cut, so you still know which end is which."
                    + (f" The {other} mark stays on the part you keep: while it reads the right way up, hole 1 is "
                       "on your left." if stays else "")
                )
    elif same_both_ways(stock):
        lines.append(
            "This plate is the same either way round, so either end can be hole 1. Choose one, put a felt-tip "
            "dot on the outer face by it, and count from that end every time."
        )
    else:
        lines.append(
            "Lay the plate outer face up on the drawing on the next page, matching its shape: hole 1 is the "
            "hole numbered 1 there. Put a felt-tip dot on the outer face by it."
        )
    if count < stock.hole_count and first == 0:
        lines.append(
            f"The cut is at the far end, after hole {count}, so the holes keep their numbers: every number from "
            "here on, and on the keys, is counted from the same hole 1."
        )
    elif count < stock.hole_count:
        lines.append(
            f"Once it is cut, the holes are counted again from 1, from the same end: hole {first + 1} of the whole "
            "plate becomes hole 1. Every number from here on, and on the keys, is counted that way."
        )
    return lines


def name_words(guide) -> list[str]:
    kinds = {key.kind if not key.check or key.kind == "twist" else "tray" for key in guide.keys}
    lines = ["Each printed piece has its name raised on it: a letter and a number."]
    if "out_of_plane" in kinds:
        lines.append(
            "B is a press key. The plate is fixed on it by two pins and squeezed in the bender; the key stops "
            "the bend at the right angle."
        )
    if "tray" in kinds:
        lines.append(
            "A is a tray, for a sideways bend in the plate's own plane. Make the bend with your bending pliers or "
            "irons, then lay the plate on the tray to check it."
        )
    if "twist" in kinds:
        lines.append("T is a twist gauge. Twist the plate with twisting irons, then lay it on the gauge to check it.")
    pair = next((k for k in guide.keys if not k.check), guide.keys[0] if guide.keys else None)
    if pair is not None:
        a, b = pair.bridge + 1, pair.bridge + 2
        lines.append(
            f"The number says where: the bend is made between that hole and the next. {pair.name} works between "
            f"hole {a} and hole {b}."
        )
    lines.append(
        "Some bridges have two pieces, an A and a B: the A comes first. Use the pieces in the order of the steps, "
        "not in the order of their numbers."
    )
    return lines


def strength_words(guide) -> list[str]:
    """What the app's check of the keys' strength comes to for the hands on the bender,
    in plain words: how hard a bend is, what the weakest key takes, and how hard a squeeze
    can be. Nothing if every key takes the hardest squeeze. The app's own warning, with
    each key's figures, stays in the table."""
    from .resins import cycle_words

    found = [(key, guide.strength(key)) for key in guide.keys]
    found = [(key, result) for key, result in found if result is not None]
    if all(result.ok for _, result in found):
        return []
    key, weakest = min(found, key=lambda pair: pair[1].breaks_at_n)
    forces = [force for force in (guide.bend_force_n(k) for k, _ in found) if force is not None]
    resin = getattr(guide.resin, "name", "the resin")
    line = "Squeeze each key only until the plate lies flat on it, and no harder."
    if forces:
        line += f" A bend takes about {max(forces) / 1000:.1f} kN on the post."
    line += (
        f" The weakest key, {key.name}, would crack at about {weakest.breaks_at_n / 1000:.1f} kN ({resin}, after "
        f"{cycle_words(guide.sterilisation)}). A hard squeeze with one hand reaches about "
        f"{DESIGN_FORCE_N / 1000:.0f} kN, and with both hands about {MISUSE_FORCE_N / 1000:.0f} kN."
    )
    cycles, stronger = guide.what_would_hold()
    if stronger:
        named = stronger[0] if len(stronger) == 1 else f"{', '.join(stronger[:-1])} or {stronger[-1]}"
        line += f" Keys printed in {named} would take even that."
    elif cycles:
        line += f" Sterilised by {cycles[0]} instead, they would take even that."
    return [line]


def _press_step(number: int, guide, key, joint, force, strength, result) -> Step:
    a, b = key.bridge + 1, key.bridge + 2
    face = "bone" if key.from_bone_side else "outer"
    toward = "towards the bone face" if joint.out_of_plane_made_deg < 0.0 else "towards the outer face"
    # A twist too big to press is left out of this key and made on its own gauge later.
    twisted_apart = key.bridge in getattr(guide, "twisted_apart", set())
    twist = 0.0 if twisted_apart else joint.twist_made_deg
    does = f"Bends the plate {_deg(joint.out_of_plane_made_deg)} {toward} between holes {a} and {b}"
    if abs(twist) >= SMALL_DEG:
        does += f", and twists it {_deg(twist)} along its length as it does: the key makes both"
    does += "."
    lever = guide.head is not None and getattr(guide.head, "kind", "") == "lever"
    actions = [
        f"Take key {key.name}.",
        f"Push its round pin into hole {a} and its flat pin into hole {b}, from the plate's {face} face. The key "
        f"now covers the bridge between the two holes.",
    ]
    if lever:
        actions += [
            "Hold the key flat on the bench, the plate on top.",
            "Lever the plate down onto the key with the irons until it lies flat on it.",
        ]
    else:
        actions += [
            "Put the key, with the plate on it, up into the bender's arch: the curved jaw with a rounded lobe at "
            f"each side. The round post of the other jaw goes under the bridge between holes {a} and {b}.",
            "Squeeze slowly until the plate lies flat on the key on both sides of the bridge. Stop there. The key "
            "sets the angle: squeezing harder does not bend the plate any further, it only loads the key.",
            "Open the bender and take the key off the plate.",
        ]
    check = (
        f"Look along the edge of the plate: it now bends at the bridge between holes {a} and {b}, and nothing "
        "else on it has changed."
    )
    notes = []
    if twisted_apart and abs(joint.twist_made_deg) >= SMALL_DEG:
        notes.append(
            f"This bridge also twists {_deg(joint.twist_made_deg)}, more than a key can press: that is done later, "
            f"on gauge T{a}. This key makes the bend only."
        )
    if force is not None:
        line = f"This bend takes about {force / 1000:.1f} kN on the post: a firm squeeze."
        if strength is not None:
            line += (
                f" The key would crack at about {strength.breaks_at_n / 1000:.1f} kN, so stop as soon as the plate "
                "lies flat on it."
            )
        notes.append(line)
    if result is not None and not result.ok:
        notes.append("The app found a problem with this key's press: see the warnings at the end.")
    return Step(number, f"Key {key.name}", key.name, "press", (a, b), does, actions, check, notes)


def _tray_step(number: int, key, joint) -> Step:
    a, b = key.bridge + 1, key.bridge + 2
    held = ", ".join(str(i + 1) for i in key.pinned)
    away = joint.in_plane_made_deg > 0.0
    swing = "away from you" if away else "towards you"
    does = f"Turns the plate {_deg(key.angle_deg)} sideways, in its own plane, between holes {a} and {b}."
    actions = [
        f"Take tray {key.name}.",
        "Hold the plate outer face up, hole 1 on your left.",
        f"Grip the plate either side of the bridge between holes {a} and {b}, with your bending pliers or irons, "
        f"and bend it a little in its own plane: the part to the right of the bridge swings {swing}. Keep the "
        "plate flat while you do it.",
        f"Lay the plate on the tray, bone face down, and see whether the pins go into holes {held}.",
        "If they do not all reach, bend a little more and try again.",
    ]
    check = f"The plate lies flat on the tray with its pins in holes {held}."
    notes = [
        "Bend in small steps and check after each: bending a little too far and back again is fine, but "
        "bending back and forth many times weakens the plate."
    ]
    return Step(number, f"Tray {key.name}", key.name, "tray", (a, b), does, actions, check, notes)


def _twist_step(number: int, key, joint) -> Step:
    a, b = key.bridge + 1, key.bridge + 2
    turn = "clockwise" if joint.twist_made_deg > 0.0 else "anticlockwise"
    does = f"Twists the plate {_deg(key.angle_deg)} about its length between holes {a} and {b}."
    actions = [
        f"Take gauge {key.name}.",
        f"Grip the plate either side of the bridge between holes {a} and {b} with twisting irons, or with wands "
        f"screwed into holes {a} and {b}.",
        f"Looking along the plate from hole 1, turn the part beyond the bridge {turn}, a little at a time.",
        f"Lay the plate on the gauge after each go, its round pin in hole {a}.",
    ]
    check = "The plate lies flat on both faces of the gauge, with its pins in their holes."
    return Step(number, f"Gauge {key.name}", key.name, "twist", (a, b), does, actions, check, [])


def build_instructions(guide, asset, stock=None, first: int = 0, files: dict | None = None) -> Instructions:
    """The written guide for ``guide``'s keys, on ``asset`` as cut from ``stock`` (holes
    ``first`` to ``first + asset.hole_count - 1`` of it, from 0). ``files`` names what was
    exported beside it: ``keys``, ``fit_test``, ``folder`` and ``table``."""
    stock = stock or asset
    files = files or {}
    count = asset.hole_count
    checks = guide.checks()
    strengths = guide.strengths()

    steps: list[Step] = []
    if count < stock.hole_count:
        cuts = []
        if first > 0:
            cuts.append(f"between holes {first} and {first + 1}")
        if first + count < stock.hole_count:
            cuts.append(f"between holes {first + count} and {first + count + 1}")
        off = stock.hole_count - count
        steps.append(Step(
            1, "Cut the plate", "", "cut", tuple(range(first + 1, first + count + 1)),
            f"Cuts off the {off} hole{'' if off == 1 else 's'} the plan does not use.",
            [
                "Hold the plate outer face up and count its holes from hole 1, as on the previous page.",
                f"Keep holes {first + 1} to {first + count}. Cut through the bridge " + " and ".join(cuts)
                + ", in the middle of the bridge, with your plate cutter.",
                "Smooth the cut end so that it has no sharp edge." if len(cuts) == 1
                else "Smooth both cut ends so that they have no sharp edge.",
                f"The holes keep their numbers: the plate now has holes 1 to {count}." if first == 0
                else f"Count the holes again from 1 at the same end: the plate now has holes 1 to {count}.",
            ],
            f"The plate has {count} holes and its cut end{' is' if len(cuts) == 1 else 's are'} smooth.",
            whole_plate=True,
        ))
    for index, (key, result, strength) in enumerate(zip(guide.keys, checks, strengths)):
        joint = guide.joints[key.bridge]
        number = len(steps) + 1
        if key.kind == "twist":
            step = _twist_step(number, key, joint)
        elif key.check:
            step = _tray_step(number, key, joint)
        else:
            step = _press_step(number, guide, key, joint, guide.bend_force_n(key), strength, result)
        step.key_index = index
        steps.append(step)
    steps.append(Step(
        len(steps) + 1, "Try it on the printed jaw", "", "finish", tuple(range(1, count + 1)),
        "All the bends are made.",
        [
            "Lay the plate on the printed jaw where the plan puts it, the bone face down.",
            "Every hole should sit over its place on the bone, and the plate should touch the bone along its "
            "length without rocking.",
            "If one part stands off, find the bridge where it starts: the key for that bridge, in the list on the "
            "first page, is the one to go back to.",
        ],
        "The plate sits on the printed jaw without rocking, every hole over its place.",
    ))

    pieces = [s.piece for s in steps if s.piece]
    you_need = [
        f"The plate: {plate_words(asset, stock)}",
        f"The printed keys, {len(pieces)} of them: " + ", ".join(pieces) + ".",
        f"The fit test piece{' (' + files['fit_test'] + ')' if files.get('fit_test') else ''}, printed first.",
        f"The bender: {guide.kit.name}.",
    ]
    if any(s.kind == "tray" for s in steps):
        you_need.append("Bending pliers or irons for the sideways (A) bends, as you usually make them.")
    if any(s.kind == "twist" for s in steps):
        you_need.append("Twisting irons, or two wands that screw into the plate's holes.")
    if count < stock.hole_count:
        you_need.append("A plate cutter.")
    you_need += ["A felt-tip pen.", "The printed jaw, to try the plate on at the end."]

    fit_test = [
        f"Print {files.get('fit_test', 'the fit test piece')} before the keys, in the same resin and on the same "
        "printer. It is a small key for a known bend, a gauge, and a tab with three pins.",
        "The pins, marked 1, 2 and 3, have "
        + ", ".join(f"{p:.2f}" for p in PIN_TEST_PLAYS_MM)
        + " mm of play each side. Push each into a hole of the plate by hand. The tightest that goes in is the "
        "one: set Pin play in the app (Fit of the keys) to its figure, and export the keys again if it changed.",
        "Colour the underside of the bender's arch with a felt-tip. Squeeze the test key gently in the bender, "
        "with no plate. The colour should come off on the key's two raised seats, one either side of the middle. "
        "If it comes off on the middle or the ends instead, measure the bender's head again (Your bender's head, "
        "in the app).",
        f"Bend a spare plate on the test key, as for any B key: it bends {FIT_TEST_ANGLE_DEG:.0f}°. Let go, and "
        "lay the gauge on it. Flush: the keys allow for springback correctly. If the plate stays short of the "
        "gauge, raise Extra overbend in the app by the angle missing and export the keys again.",
        "Squeeze the same way every time: how hard you squeeze at the stop changes the springback a little, and "
        "the fit test is made with your squeeze.",
    ]

    trouble = [
        ("A pin will not go into its hole.",
         "Check the hole number and the face the key says. If it still will not go, set Pin play one step looser "
         "and print the keys again."),
        ("The plate does not lie flat on a B key at the stop.",
         "Check that the post is under the bridge the key names, and the key is right up in the arch."),
        ("After letting go, the plate is short of the shape.",
         "That is springback. Do the fit test again; raise Extra overbend by what is missing, and print again."),
        ("A key cracks.",
         "Stop, and print that key again. Squeeze only until the plate lies flat on it. If it cracks again, print "
         "the keys in a stronger resin."),
        ("A bend went the wrong way, or on the wrong bridge.",
         "Do not bend it back and forth to fix it: start again with a fresh plate if you can, and check the hole "
         "count and the face before each key."),
    ]
    warnings = [*guide.warnings, *guide.check_warnings(), *strength_words(guide), *guide.force_warnings()]
    return Instructions(
        title="Bending the plate on its printed keys",
        plate=plate_words(asset, stock),
        files=[v for v in (files.get("keys"), files.get("folder"), files.get("fit_test"), files.get("table")) if v],
        you_need=you_need,
        names=name_words(guide),
        faces=face_words(stock),
        hole_one=hole_one_words(stock, first, count),
        fit_test=fit_test,
        steps=steps,
        trouble=trouble,
        warnings=warnings,
    )
