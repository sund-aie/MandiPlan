"""The plate asset catalogue: real meshes, their holes, and their provenance.

What each asset is, and how far to trust it, is never hidden:

**Modelled** — a manufacturer's plate, built 1:1 in this repository by
``tools/make_plate_assets.py`` from the drawings its maker publishes at a
stated scale. Labelled "Modelled from the manufacturer's published drawings".

**Measured** — the plate in hand, built from caliper readings and scaled
photographs. Labelled "Measured from the plate in hand".

Neither is the manufacturer's CAD, and each says so wherever it appears.

**Exact** — a licensed manufacturer asset the operator has placed in
``mandiplan/data/plates/`` with metadata of their own. An asset is only
described as exact when its own metadata says so *and* carries provenance
saying where it came from; :func:`_validate` refuses the claim otherwise, so
a copied-and-edited entry cannot quietly promote itself.

**Generic** — a parametric plate of no one maker. The library no longer
ships any, but a catalogue that still lists one shows it labelled so.

Nothing here downloads anything.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np

from .geometry.mesh_io import Mesh, check_scale, load_mesh, scale_for_units

DATA_DIR = Path(__file__).resolve().parent / "data" / "plates"

GENERIC_LABEL = "Generic parametric approximation"
#: Plates modelled on a manufacturer's range from its published drawings, or
#: measured from the plate in hand; neither is the manufacturer's CAD.
MODELLED_LABEL = "Modelled from the manufacturer's published drawings"
MEASURED_LABEL = "Measured from the plate in hand"
EXACT_LABEL = "Exact licensed asset"
GENERIC_NOTICE = (
    "Generic parametric approximation - not manufacturer-specific and not for "
    "clinical device selection."
)
MODELLED_NOTICE = (
    "Modelled from the manufacturer's published drawings, not from its CAD: "
    "check the plate you hold against it before relying on it."
)
MEASURED_NOTICE = (
    "Measured from the plate in hand, not from the manufacturer's CAD: check "
    "the plate you hold against it before relying on it."
)


class PlateAssetError(ValueError):
    """A catalogue entry is malformed, or claims more than it can support."""


@dataclass(frozen=True)
class DeformationLimits:
    """What this plate design may have done to it."""

    min_bend_radius_mm: float = 15.0
    max_bend_deg_per_node: float = 15.0
    #: Around each hole, the radius held rigid so the hole cannot deform.
    protected_radius_mm: float = 3.5
    bendable: str = "inter-hole bridges only"


@dataclass(frozen=True)
class PlateAsset:
    """One plate model: its mesh, its holes, and where it came from."""

    id: str
    name: str
    family: str
    category: str
    exact: bool
    mesh_name: str
    mesh_format: str
    units: str
    unit_scale: float
    coordinate_convention: str
    thickness_mm: float
    width_mm: float
    length_mm: float
    hole_count: int
    hole_pitch_mm: float
    hole_diameter_mm: float
    hole_centres_mm: np.ndarray
    hole_axes: np.ndarray
    centreline_mm: np.ndarray
    side: str
    mirrorable: bool
    provenance: str
    licence: str
    deformation: DeformationLimits
    notes: str = ""
    system_id: str | None = None
    preform_radius_mm: float | None = None
    preform_angle_deg: float | None = None
    #: Alloy id from mandiplan.materials.
    material_id: str = "cp-ti-grade-4"
    #: False for adaptation and trauma profiles that cannot bridge a defect.
    load_bearing: bool = True
    dimensional_class: str = ""
    #: Diameter where the screw head seats, at the outer face.
    seat_diameter_mm: float = 0.0
    #: Threaded holes that take locking screws.
    locking: bool = False
    #: Longest dimension of the mesh as built, for the unit-scale check.
    extent_mm: float = 0.0
    #: Where the etched lettering goes, in the asset's own frame.
    marking: tuple = ()
    #: The published figures this generic plate is dimensioned from.
    dimension_sources: tuple = ()
    #: Hole positions along the flat, unbent plate, mm.
    flat_hole_x_mm: tuple = ()
    code: str = ""
    audit: dict = field(default_factory=dict)
    root: Path = DATA_DIR
    #: Whose plate this models, and its shape within that range; the picker
    #: groups by these.
    brand: str = "Generic"
    shape: str = ""
    #: Colour of the plate's anodised or bare titanium, RGB 0-1.
    colour: tuple = (0.722, 0.733, 0.757)
    #: The screws it takes, mm (0: not known), and how that is known.
    screw_diameter_mm: float = 0.0
    screw_basis: str = ""
    #: The maker's catalogue number (REF) of the plate modelled, if known.
    ref: str = ""
    #: The groove across each bridge on the bone face, mm (0: none).
    bone_groove_depth_mm: float = 0.0
    bone_groove_length_mm: float = 0.0
    #: How wide the plate is at its narrowest between two holes, mm (0: not known).
    bridge_width_mm: float = 0.0

    @property
    def bridge_thickness_mm(self) -> float:
        """How thick the plate is where it bends between two holes, mm."""
        return max(self.thickness_mm - self.bone_groove_depth_mm, 0.0)

    @property
    def status_label(self) -> str:
        if self.exact:
            return EXACT_LABEL
        if self.brand == "Generic":
            return GENERIC_LABEL
        if "in hand" in self.brand:
            return MEASURED_LABEL
        return MODELLED_LABEL

    @property
    def is_generic(self) -> bool:
        return self.brand == "Generic" and not self.exact

    @property
    def notice(self) -> str:
        """What to bear in mind about where this plate's shape came from."""
        if self.exact:
            return ""
        if self.brand == "Generic":
            return GENERIC_NOTICE
        if "in hand" in self.brand:
            return MEASURED_NOTICE
        return MODELLED_NOTICE

    @property
    def mesh_path(self) -> Path:
        return self.root / self.mesh_name

    def __str__(self) -> str:
        return f"{self.name} ({self.status_label})"

    @property
    def alloy(self):
        from .materials import alloy_by_id

        return alloy_by_id(self.material_id)

    def summary_lines(self) -> list[str]:
        """What the inspector shows under Plate Properties."""
        alloy = self.alloy
        lines = [
            f"{self.name}",
            *([f"REF {self.ref}"] if self.ref else []),
            f"{self.status_label}",
            f"Thickness {self.thickness_mm:.1f} mm, width {self.width_mm:.1f} mm",
            f"{self.hole_count} holes at {self.hole_pitch_mm:.1f} mm pitch, "
            f"{self.hole_diameter_mm:.1f} mm bore, "
            f"{self.seat_diameter_mm:.1f} mm "
            + ("threaded locking seat" if self.locking else "conical seat"),
            f"Nominal length {self.length_mm:.1f} mm (flat)",
            "",
            *alloy.summary_lines(),
            f"Springback: overbend {alloy.overbend_deg(10.0, 30.0, self.thickness_mm):.1f}° "
            f"to hold 10° at a 30 mm radius",
        ]
        if self.screw_diameter_mm:
            lines.append(f"Screws {self.screw_diameter_mm:.1f} mm. {self.screw_basis}".rstrip())
        if not self.load_bearing:
            lines.append(
                "NOT load-bearing — it shares the load with the bone or graft "
                "under it, and will not carry a mandible across a gap on its own."
            )
        if self.dimensional_class:
            lines.append(f"Class: {self.dimensional_class}")
        for source in self.dimension_sources:
            lines.append(f"Dimensioned from: {source}")
        if self.preform_angle_deg:
            lines.append(f"Preformed angle {self.preform_angle_deg:.0f}°")
        elif self.preform_radius_mm:
            lines.append(f"Preformed radius {self.preform_radius_mm:.0f} mm")
        if self.notice:
            lines.append(self.notice)
        lines.append(f"Source: {self.provenance}")
        lines.append(f"Licence: {self.licence}")
        return lines

    def export_metadata(self) -> dict:
        """Provenance fields written into every export that uses this plate."""
        return {
            "plate_asset_id": self.id,
            "plate_asset_name": self.name,
            "plate_asset_status": self.status_label,
            "plate_asset_exact": str(self.exact).lower(),
            "plate_asset_notice": self.notice,
            "plate_asset_source": self.provenance,
            "plate_asset_licence": self.licence,
            "plate_asset_units": "mm",
            "plate_hole_count": str(self.hole_count),
            "plate_thickness_mm": f"{self.thickness_mm:.3f}",
            "plate_material": self.alloy.name,
            "plate_material_standard": self.alloy.standard,
            "plate_material_lattice": self.alloy.lattice,
            "plate_load_bearing": str(self.load_bearing).lower(),
        }


def _validate(entry: dict) -> None:
    """Refuse a claim the entry's own metadata does not support."""
    required = ("id", "name", "mesh", "thickness_mm", "hole_centres_mm")
    missing = [key for key in required if key not in entry]
    if missing:
        raise PlateAssetError(
            f"plate entry {entry.get('id', '<no id>')!r} is missing {missing}"
        )
    if entry.get("exact"):
        provenance = str(entry.get("provenance", "")).strip()
        licence = str(entry.get("licence", "")).strip()
        if not provenance or not licence:
            raise PlateAssetError(
                f"plate {entry['id']!r} claims to be an exact licensed asset but "
                "carries no provenance and licence. An exact claim needs both; "
                "set exact to false or supply them."
            )
    holes = entry.get("hole_count")
    centres = entry.get("hole_centres_mm") or []
    if holes is not None and len(centres) != int(holes):
        raise PlateAssetError(
            f"plate {entry['id']!r} declares {holes} holes but lists "
            f"{len(centres)} hole centres"
        )


def _asset_from_entry(entry: dict, root: Path) -> PlateAsset:
    _validate(entry)
    units = entry.get("units", "mm")
    scale = entry.get("unit_scale")
    scale = scale_for_units(units) if scale is None else float(scale)
    limits = entry.get("deformation", {})
    centres = np.asarray(entry["hole_centres_mm"], dtype=float).reshape(-1, 3)
    axes = np.asarray(
        entry.get("hole_axes") or [[0.0, 0.0, 1.0]] * len(centres), dtype=float
    ).reshape(-1, 3)
    centreline = np.asarray(
        entry.get("centreline_mm") or entry["hole_centres_mm"], dtype=float
    ).reshape(-1, 3)
    return PlateAsset(
        id=entry["id"],
        name=entry["name"],
        family=entry.get("family", entry["id"]),
        category=entry.get("category", ""),
        exact=bool(entry.get("exact", False)),
        mesh_name=entry["mesh"],
        mesh_format=entry.get("mesh_format", Path(entry["mesh"]).suffix.lstrip(".")),
        units=units,
        unit_scale=scale,
        coordinate_convention=entry.get("coordinate_convention", ""),
        thickness_mm=float(entry["thickness_mm"]),
        width_mm=float(entry.get("width_mm", 0.0)),
        length_mm=float(entry.get("length_mm", 0.0)),
        hole_count=int(entry.get("hole_count", len(centres))),
        hole_pitch_mm=float(entry.get("hole_pitch_mm", 0.0)),
        hole_diameter_mm=float(entry.get("hole_diameter_mm", 0.0)),
        hole_centres_mm=centres * scale,
        hole_axes=axes / np.linalg.norm(axes, axis=1, keepdims=True),
        centreline_mm=centreline * scale,
        side=entry.get("side", "universal"),
        mirrorable=bool(entry.get("mirrorable", True)),
        provenance=entry.get("provenance", ""),
        licence=entry.get("licence", ""),
        deformation=DeformationLimits(
            min_bend_radius_mm=float(limits.get("min_bend_radius_mm", 15.0)),
            max_bend_deg_per_node=float(limits.get("max_bend_deg_per_node", 15.0)),
            protected_radius_mm=float(limits.get("protected_radius_mm", 3.5)),
            bendable=limits.get("bendable", "inter-hole bridges only"),
        ),
        notes=entry.get("notes", ""),
        system_id=entry.get("system_id"),
        preform_radius_mm=entry.get("preform_radius_mm"),
        preform_angle_deg=entry.get("preform_angle_deg"),
        material_id=entry.get("material_id", "cp-ti-grade-4"),
        load_bearing=bool(entry.get("load_bearing", True)),
        dimensional_class=entry.get("dimensional_class", ""),
        seat_diameter_mm=float(entry.get("seat_diameter_mm", 0.0)),
        locking=bool(entry.get("locking", False)),
        brand=entry.get("brand", "Generic"),
        shape=entry.get("shape", entry["name"].rsplit(", ", 1)[0]),
        colour=tuple(float(v) for v in entry.get("colour_rgb", (0.722, 0.733, 0.757))),
        extent_mm=float(entry.get("extent_mm", entry.get("length_mm", 0.0))),
        marking=tuple(entry.get("marking", ())),
        dimension_sources=tuple(entry.get("dimension_sources", ())),
        flat_hole_x_mm=tuple(float(x) for x in entry.get("flat_hole_x_mm", ())),
        code=entry.get("code", ""),
        audit=entry.get("audit", {}),
        screw_diameter_mm=float(entry.get("screw_diameter_mm") or 0.0),
        screw_basis=entry.get("screw_basis", ""),
        ref=str(entry.get("ref", "") or ""),
        bone_groove_depth_mm=float((entry.get("bone_groove") or {}).get("depth_mm", 0.0)),
        bone_groove_length_mm=float((entry.get("bone_groove") or {}).get("length_mm", 0.0)),
        bridge_width_mm=_bridge_width(entry),
        root=root,
    )


def _bridge_width(entry: dict) -> float:
    """The narrowest width between two holes: the waist between round lobes, or the
    width less a notch in each edge."""
    if entry.get("lobe_waist_mm"):
        return float(entry["lobe_waist_mm"])
    width = float(entry.get("width_mm", 0.0) or 0.0)
    notch = entry.get("notch") or {}
    return max(width - 2.0 * float(notch.get("depth_mm", 0.0) or 0.0), 0.0)


def load_catalogue(root: Path | None = None) -> tuple[PlateAsset, ...]:
    """Every plate asset installed, generic and exact alike."""
    root = Path(root) if root is not None else DATA_DIR
    index = root / "plates.json"
    if not index.exists():
        return ()
    raw = json.loads(index.read_text(encoding="utf-8"))
    return tuple(_asset_from_entry(entry, root) for entry in raw.get("plates", []))


@lru_cache(maxsize=1)
def _default_catalogue() -> tuple[PlateAsset, ...]:
    return load_catalogue()


def load_assets(root: Path | None = None) -> tuple[PlateAsset, ...]:
    return _default_catalogue() if root is None else load_catalogue(root)


def asset_by_id(asset_id: str, root: Path | None = None) -> PlateAsset:
    for asset in load_assets(root):
        if asset.id == asset_id:
            return asset
    raise KeyError(f"no plate asset with id {asset_id!r}")


def families(root: Path | None = None) -> list[tuple[str, str]]:
    """``(family id, human label)`` for each installed family, grouped by
    brand (the generic library first) and labelled "brand › shape"; the hole
    counts are the lengths within a family."""
    seen: dict[str, tuple[str, str]] = {}
    for asset in load_assets(root):
        seen.setdefault(asset.family, (asset.brand, asset.shape))
    brands = sorted({b for b, _ in seen.values()}, key=lambda b: (b != "Generic", b))
    return [
        (family, f"{brand} › {shape}")
        for brand in brands
        for family, (b, shape) in seen.items()
        if b == brand
    ]


def brands(root: Path | None = None) -> list[str]:
    """The brands in the library, the generic library first."""
    found = {asset.brand for asset in load_assets(root)}
    return sorted(found, key=lambda b: (b != "Generic", b))


def families_of(brand: str, root: Path | None = None) -> list[tuple[str, str]]:
    """``(family id, shape)`` for each family of ``brand``, in library order."""
    seen: dict[str, str] = {}
    for asset in load_assets(root):
        if asset.brand == brand:
            seen.setdefault(asset.family, asset.shape)
    return list(seen.items())


def _is_straight(asset: PlateAsset, tolerance_mm: float = 0.5) -> bool:
    """Whether a plate's holes run in one straight line, their axes parallel."""
    centres = np.asarray(asset.hole_centres_mm, dtype=float)
    axes = np.asarray(asset.hole_axes, dtype=float)
    if len(centres) < 2:
        return True
    rel = centres - centres.mean(axis=0)
    direction = np.linalg.svd(rel, full_matrices=False)[2][0]
    off = rel - np.outer(rel @ direction, direction)
    return bool(np.linalg.norm(off, axis=1).max() <= tolerance_mm and np.all(axes @ axes[0] > 0.999))


def same_both_ways(asset: PlateAsset, tolerance_mm: float = 0.05) -> bool:
    """Whether a plate lies the same turned end for end: its holes in one straight line,
    evenly spaced, its axes parallel. Its marks aside."""
    centres = np.asarray(asset.hole_centres_mm, dtype=float)
    if len(centres) < 2 or not _is_straight(asset, tolerance_mm):
        return False
    gaps = np.linalg.norm(np.diff(centres, axis=0), axis=1)
    return bool(np.ptp(gaps) <= tolerance_mm)


def marked_ends(asset: PlateAsset) -> str | None:
    """"L first" if the plate is marked L near its first hole and R near its last, "R
    first" if the other way round, None if it is not marked so."""
    marks = {str(a.get("text", "")).strip(): np.asarray(a.get("origin", (0.0, 0.0, 0.0)), dtype=float)
             for a in (asset.marking or ())}
    if "L" not in marks or "R" not in marks:
        return None
    centres = np.asarray(asset.hole_centres_mm, dtype=float)
    if len(centres) < 2:
        return None
    along = centres[-1] - centres[0]
    return "L first" if float((marks["R"] - marks["L"]) @ along) > 0.0 else "R first"


def default_asset(root: Path | None = None) -> PlateAsset | None:
    """The plate a new plan starts with: the shortest of the first straight,
    load-bearing family, so that nothing about a first plan leans to one side
    of the jaw; failing that, the first plate in the library."""
    assets = load_assets(root)
    straight = [a for a in assets if a.load_bearing and _is_straight(a)]
    if straight:
        first = straight[0].family
        return min((a for a in straight if a.family == first), key=lambda a: a.hole_count)
    return assets[0] if assets else None


def assets_by_ref(text: str, root: Path | None = None) -> list[PlateAsset]:
    """The plates whose maker's catalogue number (REF) is ``text``, or starts with it:
    spaces, dashes, dots and case aside, so 50-794-20-09, 5079420 and "50 794 20" all
    find the same plate. An exact number finds only its own plate."""
    def bare(value: str) -> str:
        return "".join(c for c in value.lower() if c.isalnum())

    wanted = bare(text)
    if not wanted:
        return []
    found = [a for a in load_assets(root) if a.ref and bare(a.ref).startswith(wanted)]
    exact = [a for a in found if bare(a.ref) == wanted]
    return exact or found


def assets_in_family(family: str, root: Path | None = None) -> list[PlateAsset]:
    return [a for a in load_assets(root) if a.family == family]


def best_asset_for(
    required_mm: float, family: str | None = None, root: Path | None = None
) -> PlateAsset | None:
    """The shortest installed asset that still covers a path of this length."""
    candidates = [
        asset
        for asset in load_assets(root)
        if family is None or asset.family == family
    ]
    covering = sorted(
        (a for a in candidates if a.length_mm >= required_mm),
        key=lambda a: a.length_mm,
    )
    return covering[0] if covering else None


@lru_cache(maxsize=32)
def _cached_mesh(path: str, unit_scale: float, expected_mm: float) -> Mesh:
    mesh = load_mesh(path, unit_scale)
    if expected_mm > 0:
        check_scale(mesh, expected_mm)
    return mesh


def load_asset_mesh(asset: PlateAsset) -> Mesh:
    """The asset's mesh in millimetres, size-checked against its metadata."""
    return _cached_mesh(str(asset.mesh_path), asset.unit_scale, asset.extent_mm)


#: What ``hole_length_mm`` has read, by asset: it only needs reading once.
_HOLE_LENGTHS: dict[str, float] = {}


def hole_length_mm(asset: PlateAsset) -> float:
    """How long the asset's screw holes are along the plate, mm, read off its mesh.

    An oval hole is longer along the plate than ``hole_diameter_mm``, its width.
    Measured at the bone face of the hole in the middle of the plate.
    """
    if asset.id not in _HOLE_LENGTHS:
        _HOLE_LENGTHS[asset.id] = _read_hole_length(asset)
    return _HOLE_LENGTHS[asset.id]


def _read_hole_length(asset: PlateAsset) -> float:
    middle = len(asset.hole_centres_mm) // 2
    centre = asset.hole_centres_mm[middle]
    axis = asset.hole_axes[middle] / np.linalg.norm(asset.hole_axes[middle])
    neighbour = asset.hole_centres_mm[middle + 1 if middle + 1 < len(asset.hole_centres_mm) else middle - 1]
    along = neighbour - centre
    along = along - (along @ axis) * axis
    along = along / np.linalg.norm(along)
    points = load_asset_mesh(asset).points - centre
    points = points - np.outer(points @ axis, axis)
    across = np.cross(axis, along)
    at_along, at_across = points @ along, points @ across
    # The wall of the bore, on the plate's long axis: the vertices nearest the
    # centre there, wherever in the thickness they are.
    on_axis = np.abs(at_across) < 0.15 * asset.hole_diameter_mm
    if not on_axis.any():
        return float(asset.hole_diameter_mm)
    length = 2.0 * float(np.abs(at_along[on_axis]).min())
    if not 0.8 * asset.hole_diameter_mm <= length <= 1.8 * asset.hole_diameter_mm:
        return float(asset.hole_diameter_mm)
    return max(length, float(asset.hole_diameter_mm))
