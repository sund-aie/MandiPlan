"""The jaw's cutting guide as printable meshes: each piece one closed solid.

The guide (``geometry/jaw_guide.py``) is a signed field over a grid that also
holds the bone's distance; it is contoured where the field is zero, as the
fibula's guide is.
"""

from __future__ import annotations

from ..geometry.fibula_guide import GRID_MM, PREVIEW_GRID_MM, distance_to_bone
from .fibula_guide_mesh import BOX_MARGIN_MM, clearance_to_bone, guide_polydata

__all__ = ["jaw_guide_grid", "guide_polydata", "clearance_to_bone"]


def jaw_guide_grid(guide, bone_volume, threshold: float, preview: bool = False):
    """The jaw's bone distance over one piece's box, at the printing or the preview
    step; the piece is carved against it from then on."""
    lo, hi = guide.bounds()
    step = PREVIEW_GRID_MM if preview else GRID_MM
    # Off the round numbers: no flat face may fall exactly on a grid plane.
    lo = lo - BOX_MARGIN_MM - 0.137 * step
    # The jaw the guide sits on, not a larger bone the box also takes in.
    grid = distance_to_bone(bone_volume, threshold, lo, hi + BOX_MARGIN_MM, step, keep=guide.anchors)
    guide.see(grid)  # carved against the bone it is made and checked on
    return grid
