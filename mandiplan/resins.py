"""Printing resins for bending keys, and what each can be trusted to take.

The figures are data (``data/resins.json``), each with where it came from. A key
is checked against its resin's strength after the sterilisation it goes
through, as it is when it is used: the figure measured after that cycle where
there is one, else the printed figure times ``STEAM_FACTOR``. (DentaGUIDE came
out of the autoclave stronger than it went in: the heat finished a cure done at
the wrong wavelength.) A key tried on the bench before it is sterilised has its
printed figure.

No Qt or VTK here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"

#: Strength kept after a sterilisation nobody has measured for the resin: Loctite
#: MED413 kept 70 to 72 percent of its yield stress after one steam cycle.
STEAM_FACTOR = 0.7

#: How a key is sterilised, and what to call it.
STERILISATIONS = {
    "steam_134": "Steam, 134 °C",
    "steam_121": "Steam, 121 °C",
    "low_temperature": "Low temperature (hydrogen peroxide plasma or ethylene oxide)",
    "none": "Not sterilised (bench trials only)",
}
DEFAULT_STERILISATION = "steam_134"


def cycle_words(sterilisation: str) -> str:
    """A sterilisation's name to go inside a sentence: "steam, 134 °C"."""
    name = STERILISATIONS.get(sterilisation, sterilisation)
    return name[:1].lower() + name[1:]


@dataclass(frozen=True)
class Resin:
    id: str
    name: str
    maker: str
    flexural_mpa: float
    after_steam_121_mpa: float | None
    after_steam_134_mpa: float | None
    modulus_mpa: float
    basis: str  # "measured", "data sheet", "reseller" or "your own test"
    medical: bool
    for_asiga: bool
    sources: tuple[str, ...] = ()
    note: str = ""

    def strength_mpa(self, sterilisation: str = DEFAULT_STERILISATION) -> float:
        """What a key of it can be trusted to take in tension, once sterilised so, MPa."""
        if sterilisation not in STERILISATIONS:
            raise ValueError(f"unknown sterilisation {sterilisation!r}")
        printed = float(self.flexural_mpa)
        if sterilisation == "none":
            return printed
        measured = {"steam_121": self.after_steam_121_mpa, "steam_134": self.after_steam_134_mpa}.get(sterilisation)
        return float(measured) if measured is not None else printed * STEAM_FACTOR

    def strength_basis(self, sterilisation: str = DEFAULT_STERILISATION) -> str:
        """Where the figure ``strength_mpa`` gives comes from, in words."""
        value = self.strength_mpa(sterilisation)
        if sterilisation == "none":
            return f"{value:.0f} MPa as printed ({self.basis})"
        measured = {"steam_121": self.after_steam_121_mpa, "steam_134": self.after_steam_134_mpa}.get(sterilisation)
        if measured is not None:
            return (
                f"{value:.1f} MPa, measured after {cycle_words(sterilisation)} "
                f"({self.flexural_mpa:.1f} MPa as printed; {self.basis})"
            )
        return (
            f"{value:.0f} MPa ({self.flexural_mpa:.0f} MPa as printed, {self.basis}, taken down to "
            f"{STEAM_FACTOR:.0%} for {cycle_words(sterilisation)}, which nobody has measured for it)"
        )


def custom_resin(strength_mpa: float) -> Resin:
    """A resin the owner has tested: bars printed and cured on their own printer,
    broken in bending after sterilisation; ``strength_mpa`` is what they took."""
    value = float(strength_mpa)
    if not 1.0 <= value <= 400.0:
        raise ValueError("A tested strength must be 1 to 400 MPa.")
    return Resin(
        "custom", f"A resin I have tested, {value:.0f} MPa", "", value, value, value, 2000.0,
        "your own test", True, True,
    )


@lru_cache(maxsize=1)
def _table() -> tuple[tuple[Resin, ...], str]:
    raw = json.loads((DATA_DIR / "resins.json").read_text(encoding="utf-8"))
    out = tuple(
        Resin(
            id=e["id"], name=e["name"], maker=e.get("maker", ""), flexural_mpa=float(e["flexural_mpa"]),
            after_steam_121_mpa=e.get("after_steam_121_mpa"), after_steam_134_mpa=e.get("after_steam_134_mpa"),
            modulus_mpa=float(e.get("modulus_mpa", 2000.0)), basis=e.get("basis", "data sheet"),
            medical=bool(e.get("medical", False)), for_asiga=bool(e.get("for_asiga", False)),
            sources=tuple(e.get("sources", ())), note=e.get("note", ""),
        )
        for e in raw["resins"]
    )
    return out, raw.get("default", out[0].id)


def resins() -> tuple[Resin, ...]:
    return _table()[0]


def default_resin() -> Resin:
    return resin_by_id(_table()[1])


def resin_by_id(resin_id: str) -> Resin:
    for resin in resins():
        if resin.id == resin_id:
            return resin
    raise KeyError(f"no resin {resin_id!r}")
