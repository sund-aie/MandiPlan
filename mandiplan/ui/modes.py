"""What a mouse click means right now."""

from __future__ import annotations

from enum import Enum


class Mode(Enum):
    # In the order of the workflow: the Tools menu lists them this way.
    NAVIGATE = "Navigate"
    ARCH = "Arch curve"
    LANDMARK = "Margin point"
    SCULPT = "Refine jaw"
    PLATE = "Plate path"
    MEASURE = "Measure"
    ANGLE = "Angle"

    @property
    def hint(self) -> str:
        return {
            Mode.NAVIGATE: "Drag to rotate the 3-D view; scroll to zoom. Drag the plate to move it along the jaw.",
            Mode.MEASURE: "Click two points to measure between them.",
            Mode.ANGLE: (
                "Click three points; the angle is measured at the second one."
            ),
            Mode.ARCH: (
                "Click points along the jaw on the axial slice (Slices tab); the "
                "first click replaces the automatic curve."
            ),
            Mode.PLATE: (
                "Click along the bone in the 3-D view to draw the plate path, or drag the plate "
                "to move it along the jaw."
            ),
            Mode.LANDMARK: "Click on the bone to mark a tumour margin point.",
            Mode.SCULPT: (
                "Click or drag on the reconstructed jaw to smooth, fill or carve it; "
                "pick the brush in the reconstruction step. Right-drag still rotates."
            ),
        }[self]
