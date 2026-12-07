"""Saw blades and drills: what the fibula cutting guide's slots and sleeves are sized to.

Both lists are data, each figure with where it came from (``data/blades.json``,
``data/drills.json``). A blade's *cut* is the width it cuts, the set of its
teeth included; its *body* is the blade's own thickness. A slot is sized to the
cut, with play each side; how far the blade can lean in it follows from the
body and the slot's depth. Where a maker publishes only one of the two, the
other is taken ``KERF_OVER_BODY_MM`` from it and said to be assumed.

No Qt or VTK here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

#: Cut minus body where only one is published, mm: the middle of what Stryker
#: publishes for its own blades (0.10 to 0.26 mm, most 0.13 to 0.26).
KERF_OVER_BODY_MM = 0.2


@dataclass(frozen=True)
class Blade:
    id: str
    maker: str
    label: str
    kind: str  # "oscillating", "reciprocating" or "piezo"
    cut_mm: float
    body_mm: float
    cut_published: bool
    body_published: bool
    width_mm: float | None = None
    length_mm: float | None = None
    sources: tuple[str, ...] = ()
    note: str = ""

    def slot_mm(self, play_mm: float) -> float:
        """The slot for it: its cut, and ``play_mm`` each side."""
        return self.cut_mm + 2.0 * float(play_mm)

    def basis(self) -> str:
        """How much of its thickness is the maker's, in words."""
        if self.cut_published and self.body_published:
            return f"{self.maker} publishes both its cut ({self.cut_mm:.2f} mm) and its body ({self.body_mm:.2f} mm)."
        if self.cut_published:
            return (
                f"{self.maker} publishes its cut, {self.cut_mm:.2f} mm; its body is taken as "
                f"{self.body_mm:.2f} mm."
            )
        return (
            f"{self.maker} publishes one thickness, {self.body_mm:.2f} mm, taken as its body; its cut is "
            f"taken as {self.cut_mm:.2f} mm. Measure the cut it makes and enter it to be sure of the slot."
        )


def custom_blade(cut_mm: float, body_mm: float | None = None) -> Blade:
    """A blade the surgeon has measured: its cut, and its body if known."""
    cut = float(cut_mm)
    body = float(body_mm) if body_mm is not None else max(cut - KERF_OVER_BODY_MM, 0.1)
    return Blade(
        "custom",
        "Measured",
        f"Measured blade, {cut:.2f} mm cut",
        "oscillating",
        cut,
        body,
        True,
        body_mm is not None,
    )


def lean_deg(slot_mm: float, body_mm: float, depth_mm: float) -> float:
    """The most a blade ``body_mm`` thick can lean in a slot ``slot_mm`` wide held
    over ``depth_mm`` of it: a bound, not what a hand does (Kwan et al. 2023
    measured more, in wood, through shallow guides)."""
    room = max(float(slot_mm) - float(body_mm), 0.0)
    return math.degrees(math.atan2(room, max(float(depth_mm), 1e-6)))


@lru_cache(maxsize=1)
def blades() -> tuple[Blade, ...]:
    raw = json.loads((DATA_DIR / "blades.json").read_text(encoding="utf-8"))
    out = []
    for entry in raw["blades"]:
        cut, body = entry.get("cut_mm"), entry.get("body_mm")
        if cut is None and body is None:
            raise ValueError(f"blade {entry['id']} has neither a cut nor a body thickness")
        out.append(
            Blade(
                id=entry["id"],
                maker=entry["maker"],
                label=entry["label"],
                kind=entry.get("kind", "oscillating"),
                cut_mm=float(cut) if cut is not None else round(float(body) + KERF_OVER_BODY_MM, 3),
                body_mm=float(body) if body is not None else round(float(cut) - KERF_OVER_BODY_MM, 3),
                cut_published=cut is not None,
                body_published=body is not None,
                width_mm=entry.get("width_mm"),
                length_mm=entry.get("length_mm"),
                sources=tuple(entry.get("sources", ())),
                note=entry.get("note", ""),
            )
        )
    return tuple(out)


#: The blade a guide is sized to until the surgeon picks another: the Colibri II
#: blade Kwan et al. tested guides with, whose 0.6 mm cut and 0.2 mm play each
#: side make DePuy Synthes' own 1.0 mm fibula slot.
DEFAULT_BLADE = "depuy-532-065"


def blade_by_id(blade_id: str) -> Blade:
    for blade in blades():
        if blade.id == blade_id:
            return blade
    raise KeyError(f"no blade {blade_id!r}")


@dataclass(frozen=True)
class DrillSize:
    system: str
    screw_mm: float
    drill_mm: float
    stated: bool
    sources: tuple[str, ...] = ()
    note: str = ""

    @property
    def label(self) -> str:
        how = "" if self.stated else " (read from the drills listed)"
        return f"{self.screw_mm:.1f} mm screws, {self.drill_mm:.1f} mm drill{how}"


@lru_cache(maxsize=1)
def drill_sizes() -> tuple[DrillSize, ...]:
    raw = json.loads((DATA_DIR / "drills.json").read_text(encoding="utf-8"))
    return tuple(
        DrillSize(
            e["system"], float(e["screw_mm"]), float(e["drill_mm"]), bool(e["stated"]),
            tuple(e.get("sources", ())), e.get("note", ""),
        )
        for e in raw["drills"]
    )


def drills_for(brand: str) -> list[DrillSize]:
    """The screw and drill sizes of the plate system ``brand`` belongs to."""
    return [d for d in drill_sizes() if brand.startswith(d.system)]


def drill_for(brand: str, screw_mm: float) -> DrillSize | None:
    """The drill for ``screw_mm`` screws in ``brand``'s system, if listed."""
    for d in drills_for(brand):
        if abs(d.screw_mm - float(screw_mm)) < 0.05:
            return d
    return None
