"""Printer and protected-side selection for the mandible print kit."""
from __future__ import annotations

import numpy as np
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFormLayout, QHBoxLayout, QLabel, QVBoxLayout, QWidget,
)


def protection_points(session):
    """World points bounding the *actual* resection, including oblique cuts."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from ..render.surface import clip_closed

    points = [np.asarray(point) for _, point in session.landmarks]
    if session.planes:
        portion = session.fragment_surface if session.cut_applied else None
        if portion is None:
            portion = clip_closed(session.surface, session.planes, keep_resected=True)
        if portion is None or not portion.GetNumberOfPoints():
            raise ValueError("The planned cut does not intersect the mandible. Adjust the cut before printing.")
        verts = vtk_to_numpy(portion.GetPoints().GetData())
        # Retain the extent on every axis for protection and orientation.
        points.extend(verts[np.r_[verts.argmin(axis=0), verts.argmax(axis=0)]])
        if session.frames is not None:
            points.extend(session.frames.point_at(session.plane_arc_position(i))
                          for i in range(len(session.planes)))
    return np.asarray(points, dtype=float).reshape(-1, 3)


def _mm(lo, hi, value, decimals=2):
    box = QDoubleSpinBox()
    box.setDecimals(decimals)
    box.setRange(lo, hi)
    box.setValue(value)
    box.setSuffix(" mm")
    return box


def working_boundary(session, surface, side, cut_points):
    """Protect the whole anatomical hemisphere even when its plane is tilted."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    plane = session.symmetry_plane
    if plane is None:
        return side, None
    normal = np.asarray(plane.normal) * (1 if plane.normal[0] >= 0 else -1)
    if side == "auto":
        if not len(cut_points):
            return side, float(plane.point[0])
        offset = float(np.mean((cut_points - plane.point) @ normal))
        if abs(offset) < 1.0:
            raise ValueError("The resection is centred on the midline. Choose the working side explicitly.")
        side = "left" if offset > 0 else "right"
    vertices = vtk_to_numpy(surface.GetPoints().GetData())
    sign = 1 if side == "left" else -1
    half = vertices[((vertices - plane.point) @ normal) * sign >= 0]
    if not len(half):
        raise ValueError("The selected working side is outside the model. Check the symmetry plane.")
    return side, float(half[:, 0].min() if sign == 1 else half[:, 0].max())


class PrinterChoice:
    """The printer rows of a form: which machine, and its build volume."""

    def __init__(self, session, form: QFormLayout):
        from ..printing import PRINTERS

        self.printer = QComboBox()
        for name, size in PRINTERS.items():
            self.printer.addItem(name, tuple(size))
        self.printer.addItem("Custom build volume", None)
        form.addRow("Printer", self.printer)
        dims = QWidget()
        row = QHBoxLayout(dims)
        row.setContentsMargins(0, 0, 0, 0)
        self.dims = [_mm(10.01, 2000, 180) for _ in range(3)]
        for axis, spin in zip("XYZ", self.dims):
            spin.setAccessibleName(f"Build volume {axis}")
            row.addWidget(QLabel(axis))
            row.addWidget(spin)
        form.addRow("Build volume", dims)
        remembered = getattr(session, "printer_name", None)
        index = self.printer.findText(remembered) if remembered else -1
        if index >= 0:
            self.printer.setCurrentIndex(index)
        self.printer.currentIndexChanged.connect(self._selected)
        self._selected()
        if remembered == "Custom build volume" and getattr(session, "printer_build_mm", None):
            for spin, value in zip(self.dims, session.printer_build_mm):
                spin.setValue(value)

    def _selected(self) -> None:
        size = self.printer.currentData()
        for i, spin in enumerate(self.dims):
            if size:
                spin.setValue(size[i])
            spin.setEnabled(size is None)

    def remember(self, session) -> None:
        session.printer_name = self.printer.currentText()
        session.printer_build_mm = self.build_mm()

    def build_mm(self) -> tuple[float, float, float]:
        return tuple(spin.value() for spin in self.dims)


class KeysPrinterDialog(QDialog):
    """Which printer the bend keys are laid out for."""

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Print the bend keys")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.choice = PrinterChoice(session, form)
        layout.addLayout(form)
        note = QLabel(
            "The keys are laid out on this printer's bed, each lying on its flat side on the build plate, with "
            "no supports: your printer's software adds its own if you want them. A fit test comes with them: "
            "print it first."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Choose where to save…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


class PrintSetupDialog(QDialog):
    def __init__(self, session, parent=None):
        from ..printing import FILLS, KEEP_WHOLE

        super().__init__(parent)
        self.setWindowTitle("Prepare mandible for printing")
        layout = QVBoxLayout(self)
        form = QFormLayout()
        self.model = QComboBox()
        if session.reconstructed_surface is not None:
            self.model.addItem("Reconstructed mandible", "reconstructed")
        self.model.addItem("Separated mandible", "original")
        form.addRow("Model", self.model)
        self.choice = PrinterChoice(session, form)
        self.printer, self.dims = self.choice.printer, self.choice.dims
        self.keep = QComboBox()
        planned = bool(session.planes) or bool(plate_points(session).size)
        for key, label in KEEP_WHOLE.items():
            self.keep.addItem(label, key)
        self.keep.setCurrentIndex(self.keep.findData("auto" if planned else "front"))
        self.keep.setToolTip(
            "The main part: what stays whole in one part, with no cut near it. What is planned is the "
            "resection and the plate, or the bone either side of the resection if no plate is placed yet."
        )
        form.addRow("Keep whole in one part", self.keep)
        self.split = QComboBox()
        self.split.addItem("The quickest print", "time")
        self.split.addItem("The fewest parts", "parts")
        self.split.setToolTip(
            "A resin print takes as long as its tallest part is high. Quickest cuts the jaw into as many parts "
            "as it takes for each to lie low; fewest makes each part as big as the printer holds."
        )
        form.addRow("Split for", self.split)
        self.fill = QComboBox()
        for key, label in FILLS.items():
            self.fill.addItem(label, key)
        self.fill.setToolTip(
            "Solid is the strongest. Honeycomb and hollow use less resin, keep a wall all round and the joints "
            "solid, and get drain holes on the underside for the resin to run out."
        )
        form.addRow("Inside", self.fill)
        self.clearance = _mm(0.05, 0.5, 0.15)
        self.clearance.setSingleStep(0.05)
        self.clearance.setToolTip("The gap all round a plug in its socket. The fit test shows which suits your printer.")
        form.addRow("Joint clearance", self.clearance)
        layout.addLayout(form)
        note = QLabel("Parts stay at actual size. They join on a flat face, the jaw's own section carried on as a "
                      "long plug into a socket. Each part is laid as low as it goes, with no supports: your "
                      "printer's software adds them. The main part is laid with its outer face up.")
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Choose output folder…")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)


def plate_points(session) -> np.ndarray:
    """The placed plate's holes, world mm: (N, 3), none if no plate is placed."""
    placed = getattr(session, "bent_plate", None) or getattr(session, "fitted_plate", None)
    centres = getattr(placed, "hole_centres", None)
    if centres is not None and len(centres):
        return np.asarray(centres, dtype=float).reshape(-1, 3)
    return np.asarray(getattr(session, "plate_points", []) or [], dtype=float).reshape(-1, 3)
