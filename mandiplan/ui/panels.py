"""Control panels for each planning step."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QPainter, QPalette
from PyQt6.QtWidgets import (
    QAbstractSlider,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..bending_steps import steps_as_rows
from ..constants import MAX_RESECTION_PLANES
from ..geometry import cpr
from ..geometry.mirror import SYMMETRY_TOLERANCE_MM, SYMMETRY_WARNING
from ..geometry.measure import format_mm
from ..geometry.plate import bend_table_rows
from ..plate_assets import assets_by_ref, assets_in_family
from ..plate_assets import brands as plate_brands, families_of
from ..plate_catalog import load_kits
from .histogram import ThresholdPanel
from .modes import Mode
from .theme import set_role


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    set_role(label, "hint")
    return label


def _length_label(asset) -> str:
    """One plate of a family in the list of its lengths, with its maker's number if known."""
    label = f"{asset.hole_count} holes, {asset.length_mm:.0f} mm"
    return f"{label}  ·  REF {asset.ref}" if asset.ref else label


class _AlongJaw(QSlider):
    """The plate's slider, in half millimetres along the bone from the midline. Qt counts
    a slider's ticks from its end, which here is wherever the plate's run stops; these are
    counted from the midline, every 10 mm, the midline's own longer."""

    TICK_EVERY = 20  # half millimetres

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.setTickPosition(QSlider.TickPosition.NoTicks)
        self.setMinimumHeight(self.sizeHint().height() + 12)

    def tick_values(self) -> list[int]:
        """The slider values the ticks stand at: whole multiples of 10 mm from the midline."""
        low, high = self.minimum(), self.maximum()
        first = -(-low // self.TICK_EVERY) * self.TICK_EVERY
        return list(range(first, high + 1, self.TICK_EVERY)) if high > low else []

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        values = self.tick_values()
        if not values:
            return
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        painter = QPainter(self)
        painter.setPen(self.palette().color(QPalette.ColorRole.Mid))
        bottom = self.height() - 2
        for value in values:
            # Where the style itself puts the handle's middle at that value.
            option.sliderPosition = option.sliderValue = value
            handle = self.style().subControlRect(
                QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self
            )
            x = handle.center().x()
            painter.drawLine(x, bottom - (8 if value == 0 else 4), x, bottom)
        painter.end()


class _Section(QWidget):
    """A titled section that opens and closes: detail on demand."""

    def __init__(self, title: str, content: QWidget, expanded: bool = False, parent=None):
        super().__init__(parent)
        self.toggle = QToolButton()
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setAutoRaise(True)
        self.content = content
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.toggle)
        layout.addWidget(content)
        self.toggle.toggled.connect(self._show)
        self._show(expanded)

    def _show(self, shown: bool) -> None:
        self.toggle.setArrowType(Qt.ArrowType.DownArrow if shown else Qt.ArrowType.RightArrow)
        self.content.setVisible(shown)


def _boxed(*widgets: QWidget) -> QWidget:
    holder = QWidget()
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(8, 0, 0, 0)
    for widget in widgets:
        layout.addWidget(widget)
    return holder


def _empty_state(text: str) -> QLabel:
    """What a panel says before it has anything to show."""
    label = QLabel(text)
    label.setWordWrap(True)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    set_role(label, "empty")
    return label


class _NumericItem(QTableWidgetItem):
    """Table cell that sorts by its numeric value, not by its text."""

    def __init__(self, text: str, value: float):
        super().__init__(text)
        self.value = value
        self.setTextAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )

    def __lt__(self, other):  # noqa: D105
        if isinstance(other, _NumericItem):
            mine = self.value if np.isfinite(self.value) else -np.inf
            theirs = other.value if np.isfinite(other.value) else -np.inf
            return mine < theirs
        return super().__lt__(other)


class VolumePanel(QWidget):
    load_requested = pyqtSignal()

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session

        self.load_button = QPushButton("Open DICOM folder…")
        self.load_button.setProperty("primary", True)
        self.info = _empty_state(
            "Import a CBCT scan to begin.\nFile \u203a Open DICOM folder, or the "
            "button above."
        )
        self.info.setWordWrap(True)
        self.threshold_panel = ThresholdPanel()
        self.separate = QCheckBox("Separate the mandible from the skull")
        self.separate.setChecked(session.separate_mandible)
        self.separate.setToolTip(
            "The lower jaw is found and cut free of the upper teeth and the skull "
            "when the scan opens, so cuts, mirror and exports touch the mandible only"
        )
        self.surface_info = QLabel("")
        self.surface_info.setWordWrap(True)
        self.mandible_info = QLabel("")
        self.mandible_info.setWordWrap(True)
        self.separate_again = QPushButton("Separate again along my curve")
        self.separate_again.setToolTip(
            "Use the arch curve you drew (step 2) to find the mandible, if the "
            "automatic separation missed part of it"
        )

        layout = QVBoxLayout(self)
        layout.addWidget(self.load_button)
        layout.addWidget(self.info)
        layout.addWidget(self.threshold_panel)
        layout.addWidget(self.surface_info)
        layout.addWidget(self.separate)
        layout.addWidget(self.mandible_info)
        layout.addWidget(self.separate_again)
        layout.addStretch(1)

        self.load_button.clicked.connect(self.load_requested)
        self.threshold_panel.threshold_changed.connect(session.set_threshold)
        self.threshold_panel.otsu_button.clicked.connect(
            lambda: self.threshold_panel.set_value(session.automatic_threshold())
        )
        self.separate.toggled.connect(session.set_separate_mandible)
        self.separate_again.clicked.connect(session.separate_along_arch)
        session.volume_changed.connect(self.refresh_volume)
        session.surface_changed.connect(self.refresh_surface)
        session.mandible_changed.connect(self.refresh_mandible)
        session.volume_changed.connect(self.refresh_mandible)
        session.arch_changed.connect(self.refresh_mandible)
        self.refresh_mandible()

    def refresh_mandible(self) -> None:
        session = self.session
        self.separate.blockSignals(True)
        self.separate.setChecked(session.separate_mandible)
        self.separate.blockSignals(False)
        self.separate_again.setVisible(
            session.separate_mandible
            and session.volume is not None
            and session.frames is not None
            and session.arch_source == "drawn"
        )
        if session.volume is None:
            self.mandible_info.setText("The mandible is separated from the skull when a scan is opened.")
            set_role(self.mandible_info, "empty")
        elif not session.separate_mandible:
            self.mandible_info.setText("Showing all bone; cuts may reach the skull.")
            set_role(self.mandible_info, "warning")
        elif session.mandible is not None:
            how = "" if session.mandible_source == "auto" else " Separated along your curve."
            self.mandible_info.setText(f"{session.mandible.summary()}{how}")
            set_role(self.mandible_info, "hint")
        elif session.mandible_problem:
            self.mandible_info.setText(session.mandible_problem)
            set_role(self.mandible_info, "warning")
        else:
            self.mandible_info.setText("Separating the mandible from the skull…")
            set_role(self.mandible_info, "hint")

    def refresh_volume(self) -> None:
        session = self.session
        if session.volume is None:
            self.info.setText(
                "Import a CBCT scan to begin.\nFile \u203a Open DICOM folder, or the "
                "button above."
            )
            set_role(self.info, "empty")
            return
        self.info.setText("\n".join(session.info.lines(session.scan)))
        set_role(self.info, "hint")
        if getattr(session.info.geometry, "jaw_box", False):
            self.threshold_panel.note.setText(
                "A CT's gray values are Hounsfield units, but its thick slices make "
                "thin bone read low: the seed is set low for the rami and condyles. "
                "Set it by eye on the bone."
            )
        else:
            self.threshold_panel.note.setText(
                "CBCT gray values are not Hounsfield units — set this by eye on the bone."
            )
        counts, edges = session.volume.histogram()
        self.threshold_panel.configure(counts, edges, session.threshold)

    def refresh_surface(self) -> None:
        surface = self.session.surface
        if surface is None:
            self.surface_info.setText("")
            return
        if self.session.mandible is not None:
            # The mandible line below says how much bone there is.
            self.surface_info.setText("")
            return
        self.surface_info.setText(
            f"Bone at this threshold: {self.session.surface_volume_mm3 / 1000:.1f} cm³"
        )


class ArchPanel(QWidget):
    """The curve along the mandible that every reformat and cut follows."""

    mode_requested = pyqtSignal(object)

    #: Panoramic slab aggregation, as the operator reads it.
    AGGREGATION_LABELS = {"max": "Brightest bone (sharp outline)", "mean": "Average (like an OPG)"}

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session

        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.place_button = QPushButton("Draw my own curve")
        self.place_button.setCheckable(True)
        self.place_button.setToolTip(
            "Click along the jaw on the axial slice (Slices tab); the first click "
            "replaces the automatic curve"
        )
        self.automatic = QPushButton("Use the automatic curve")
        self.undo_seed = QPushButton("Remove last point")
        self.clear_seeds = QPushButton("Clear")

        self.slab = QDoubleSpinBox()
        self.slab.setRange(1.0, 60.0)
        self.slab.setSingleStep(1.0)
        self.slab.setSuffix(" mm")
        self.slab.setValue(session.cpr.slab_mm)
        self.mode_box = QComboBox()
        for mode in cpr.AGGREGATION_MODES:
            self.mode_box.addItem(self.AGGREGATION_LABELS.get(mode, mode), mode)
        self.mode_box.setCurrentIndex(max(self.mode_box.findData(session.cpr.mode), 0))
        self.width = QDoubleSpinBox()
        self.width.setRange(5.0, 120.0)
        self.width.setSingleStep(5.0)
        self.width.setSuffix(" mm")
        self.width.setValue(session.cpr.cross_width_mm)
        form = QFormLayout()
        form.addRow("Panoramic depth", self.slab)
        form.addRow("Panoramic shows", self.mode_box)
        form.addRow("Cross-section width", self.width)
        settings = QWidget()
        settings.setLayout(form)

        layout = QVBoxLayout(self)
        layout.addWidget(self.status)
        layout.addWidget(self.place_button)
        self.drawn_row = QWidget()
        row = QHBoxLayout(self.drawn_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.undo_seed)
        row.addWidget(self.clear_seeds)
        layout.addWidget(self.drawn_row)
        layout.addWidget(self.automatic)
        layout.addWidget(_Section("Panoramic view settings", settings))
        layout.addStretch(1)

        self.place_button.toggled.connect(
            lambda on: self.mode_requested.emit(Mode.ARCH if on else Mode.NAVIGATE)
        )
        self.automatic.clicked.connect(session.use_automatic_arch)
        self.undo_seed.clicked.connect(session.remove_last_arch_seed)
        self.clear_seeds.clicked.connect(session.clear_arch)
        self.slab.valueChanged.connect(lambda v: session.set_cpr_settings(slab_mm=v))
        self.mode_box.currentIndexChanged.connect(
            lambda _i: session.set_cpr_settings(mode=self.mode_box.currentData())
        )
        self.width.valueChanged.connect(
            lambda v: session.set_cpr_settings(cross_width_mm=v)
        )
        session.arch_changed.connect(self.refresh)
        session.volume_changed.connect(self.refresh)
        session.mandible_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        session = self.session
        drawn = session.arch_source == "drawn"
        curve = session.arch_curve
        if session.volume is None:
            text, role = "Open a scan first.", "empty"
        elif curve is None and drawn:
            text, role = (
                f"{len(session.arch_seeds)} point(s) so far: keep clicking along the "
                "jaw on the axial slice.",
                "hint",
            )
        elif curve is None:
            text, role = (
                "The curve is laid along the mandible, condyle to condyle, as soon "
                "as the mandible is found.",
                "empty",
            )
        elif drawn:
            text, role = (
                f"Your curve: {len(session.arch_seeds)} points, "
                f"{format_mm(curve.length_mm)} along the jaw.",
                "status",
            )
        else:
            text, role = (
                "Laid automatically along the middle of the mandible, condyle to "
                f"condyle: {format_mm(curve.length_mm)}. The panoramic and the "
                "cuts follow it.",
                "status",
            )
        self.status.setText(text)
        set_role(self.status, role)
        self.drawn_row.setVisible(drawn)
        self.automatic.setVisible(session.volume is not None and session.arch_source != "auto")


class ResectionPanel(QWidget):
    mode_requested = pyqtSignal(object)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session

        self.add_plane = QPushButton("Add cut")
        self.add_plane.setProperty("primary", True)
        self.add_plane.setToolTip(
            "A cutting plane across the jaw, placed on the right body; drag it "
            "in the 3-D view or set it below"
        )
        self.flip = QPushButton("Flip side")
        self.flip.setToolTip("Remove the bone on the other side of this cut")
        self.clear = QPushButton("Remove all cuts")
        self.execute = QPushButton("Execute cut")
        self.execute.setToolTip("Separate the segment the cuts remove from the jaw")
        self.undo = QPushButton("Undo cut")
        self.plane_box = QComboBox()
        self.position = QDoubleSpinBox()
        self.position.setRange(0.0, 1000.0)
        self.position.setSuffix(" mm")
        self.position.setSingleStep(1.0)
        self.yaw = QDoubleSpinBox()
        self.yaw.setRange(-89.0, 89.0)
        self.yaw.setSuffix("°")
        self.tilt = QDoubleSpinBox()
        self.tilt.setRange(-89.0, 89.0)
        self.tilt.setSuffix("°")
        self.roll = QDoubleSpinBox()
        self.roll.setRange(-180.0, 180.0)
        self.roll.setSuffix("°")
        self.offsets = {}
        for key, label in (("x", " mm left"), ("y", " mm back"), ("z", " mm up")):
            spin = QDoubleSpinBox()
            spin.setRange(-60.0, 60.0)
            spin.setSingleStep(0.5)
            spin.setSuffix(label)
            self.offsets[key] = spin

        self.landmark_button = QPushButton("Mark a margin point")
        self.landmark_button.setCheckable(True)
        self.landmark_button.setToolTip(
            "Click the tumour's edge on the bone; the distance from each cut to "
            "it is reported"
        )
        self.clear_landmarks = QPushButton("Clear")
        self.readout = QLabel("No cuts yet.")
        self.readout.setWordWrap(True)
        self.readout.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        layout = QVBoxLayout(self)
        layout.addWidget(self.readout)
        row = QHBoxLayout()
        row.addWidget(self.add_plane)
        row.addWidget(self.clear)
        layout.addLayout(row)
        layout.addWidget(
            _hint(
                f"Up to {MAX_RESECTION_PLANES} cuts. Drag a plane in the 3-D view to "
                "slide it along the jaw; the bone shown red is what comes out."
            )
        )
        layout.addWidget(self.execute)
        layout.addWidget(self.undo)

        numbers = QFormLayout()
        pick = QHBoxLayout()
        pick.addWidget(self.plane_box, 1)
        pick.addWidget(self.flip)
        numbers.addRow("Cut", pick)
        numbers.addRow("Along the jaw", self.position)
        numbers.addRow("Obliquity", self.yaw)
        numbers.addRow("Inclination", self.tilt)
        numbers.addRow("Roll", self.roll)
        for key in ("x", "y", "z"):
            numbers.addRow("Shift" if key == "x" else "", self.offsets[key])
        adjust = QWidget()
        adjust.setLayout(numbers)
        adjust.setToolTip(
            "Angles are measured against the jaw at the cut, so they stay the "
            "same relative to the bone wherever the cut is moved"
        )
        self.adjust = _Section("Adjust a cut by numbers", adjust, expanded=True)
        layout.addWidget(self.adjust)

        margins = QHBoxLayout()
        margins.addWidget(self.landmark_button, 1)
        margins.addWidget(self.clear_landmarks)
        holder = QWidget()
        holder.setLayout(margins)
        layout.addWidget(_Section("Tumour margins (optional)", holder))
        layout.addStretch(1)

        self.flip.clicked.connect(lambda: self._flip(self._current_plane()))
        self.clear.clicked.connect(session.clear_planes)
        self.execute.clicked.connect(session.execute_cut)
        self.undo.clicked.connect(session.undo_cut)
        self.clear_landmarks.clicked.connect(session.clear_landmarks)
        self.landmark_button.toggled.connect(
            lambda on: self.mode_requested.emit(Mode.LANDMARK if on else Mode.NAVIGATE)
        )
        self.plane_box.currentIndexChanged.connect(self._load_plane_controls)
        # Translation and rotation are wired to different handlers on purpose:
        # moving a cut must never re-angle it.
        for spin in (self.position, *self.offsets.values()):
            spin.valueChanged.connect(self._apply_translation)
        for spin in (self.yaw, self.tilt, self.roll):
            spin.valueChanged.connect(self._apply_rotation)
        session.resection_changed.connect(self.refresh)
        session.arch_changed.connect(self.refresh)
        session.volume_changed.connect(self.refresh)
        self.refresh()

    def _current_plane(self) -> int:
        return max(self.plane_box.currentIndex(), 0)

    def _load_plane_controls(self) -> None:
        """Show the selected plane's numbers without re-applying them."""
        session = self.session
        index = self._current_plane()
        if index >= len(session.planes) or session.frames is None:
            return
        placement = session.placement(index)
        self._loading = True
        try:
            self.position.setRange(0.0, session.frames.length_mm)
            self.position.setValue(placement.s_mm)
            self.yaw.setValue(placement.yaw_deg)
            self.tilt.setValue(placement.tilt_deg)
            self.roll.setValue(placement.roll_deg)
            for key, value in zip(("x", "y", "z"), placement.offset_mm):
                self.offsets[key].setValue(float(value))
        finally:
            self._loading = False

    def _apply_translation(self) -> None:
        if getattr(self, "_loading", False):
            return
        index = self._current_plane()
        if index >= len(self.session.planes):
            return
        self.session.translate_plane(
            index,
            self.position.value(),
            [self.offsets[key].value() for key in ("x", "y", "z")],
        )

    def _apply_rotation(self) -> None:
        if getattr(self, "_loading", False):
            return
        index = self._current_plane()
        if index >= len(self.session.planes):
            return
        self.session.rotate_plane(
            index, self.yaw.value(), self.tilt.value(), self.roll.value()
        )

    def _flip(self, index: int) -> None:
        if index < len(self.session.planes):
            self.session.flip_plane(index)

    def summary_rows(self) -> list[tuple[str, str]]:
        report = self.session.report
        if report is None:
            return []
        rows = [
            ("resected segment, arc length along arch curve (mm)", _plain(report.arc_length_mm)),
            ("resected segment, straight-line between cuts (mm)", _plain(report.straight_length_mm)),
            ("resected fragment volume (mm^3)", _plain(report.fragment_volume_mm3)),
        ]
        for plane_label, name, distance in report.margins_mm:
            rows.append(
                (f"margin: {name} to {plane_label} (mm, + = inside resected side)",
                 _plain(distance))
            )
        return rows

    def refresh(self) -> None:
        session = self.session
        enabled = bool(session.planes) and session.frames is not None
        for widget in (
            self.plane_box,
            self.flip,
            self.position,
            self.yaw,
            self.tilt,
            self.roll,
            *self.offsets.values(),
        ):
            widget.setEnabled(enabled)
        self.add_plane.setEnabled(
            session.volume is not None and len(session.planes) < MAX_RESECTION_PLANES
        )
        self.clear.setEnabled(bool(session.planes))
        self.execute.setVisible(not session.cut_applied)
        self.execute.setEnabled(bool(session.planes) and session.report is not None)
        self.undo.setVisible(session.cut_applied)
        if self.plane_box.count() != len(session.planes):
            self._loading = True
            self.plane_box.clear()
            for plane in session.planes:
                self.plane_box.addItem(plane.label)
            # The cut just added is the one to adjust.
            self.plane_box.setCurrentIndex(len(session.planes) - 1)
            self._loading = False
        # Always: a drag in the 3-D view moves the cut under these numbers.
        self._load_plane_controls()
        if not session.planes:
            self.readout.setText(
                "No cuts yet. Add cut places the first one on the right body of "
                "the mandible; the second closes the segment."
            )
            set_role(self.readout, "empty")
            return
        set_role(self.readout, "status")
        report = session.report
        lines = []
        if report is None or not np.isfinite(report.arc_length_mm):
            lines.append(f"{len(session.planes)} cut(s); add the second to close a segment.")
        else:
            lines.append(
                f"Resected segment (arc length along the jaw): "
                f"{format_mm(report.arc_length_mm)}, "
                f"{format_mm(report.straight_length_mm)} straight across."
            )
            if np.isfinite(report.fragment_volume_mm3):
                lines.append(f"Bone removed: {report.fragment_volume_mm3 / 1000:.2f} cm³.")
            lines.append("Cut executed." if session.cut_applied else "Cut not executed yet.")
        if report is not None and report.margins_mm:
            lines.append("Margins (positive = inside the resected side):")
            for plane_label, name, distance in report.margins_mm:
                lines.append(f"  {name} → {plane_label}: {format_mm(distance)}")
        self.readout.setText("\n".join(lines))


class ReconstructionPanel(QWidget):
    """Rebuild the resected segment from the mirrored healthy side, flush."""

    mode_requested = pyqtSignal(object)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session

        self.mirror_button = QPushButton("Reconstruct from the healthy side")
        self.mirror_button.setProperty("primary", True)
        self.mirror_button.setToolTip(
            "The healthy side is mirrored in the patient's own plane of symmetry, "
            "registered to each cut stump and blended into it: one flush surface. "
            "Where the defect crosses the midline there is no healthy counterpart; "
            "that part follows the pre-operative contour and is shown in sand."
        )
        self.estimate_button = QPushButton("Re-estimate the plane of symmetry")
        self.plane_info = QLabel("")
        self.plane_info.setWordWrap(True)
        self.coverage_info = QLabel("")
        self.coverage_info.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self.mirror_button)
        layout.addWidget(self.coverage_info)
        layout.addWidget(
            _Section("Plane of symmetry", _boxed(self.plane_info, self.estimate_button))
        )
        # -- optional hand refinement of the computed result ----------------
        self.smooth_junctions = QPushButton("Smooth the junctions")
        self.smooth_junctions.setToolTip(
            "Computed: rounds the surface off within 3 mm of each cut"
        )
        self.sculpt_button = QPushButton("Brush on the jaw")
        self.sculpt_button.setCheckable(True)
        self.brush_box = QComboBox()
        self.brush_box.addItem("Smooth", "smooth")
        self.brush_box.addItem("Fill (add bone)", "fill")
        self.brush_box.addItem("Carve (remove bone)", "carve")
        self.brush_radius = QDoubleSpinBox()
        self.brush_radius.setRange(1.0, 15.0)
        self.brush_radius.setSingleStep(0.5)
        self.brush_radius.setSuffix(" mm")
        self.brush_radius.setValue(session.brush_radius_mm)
        self.brush_strength = QSlider(Qt.Orientation.Horizontal)
        self.brush_strength.setRange(5, 100)
        self.brush_strength.setValue(int(round(session.brush_strength * 100)))
        self.undo_edit = QPushButton("Undo edit")
        self.reset_edits = QPushButton("Back to computed")
        self.edit_info = QLabel("")
        self.edit_info.setWordWrap(True)

        refine = QFormLayout()
        refine.setContentsMargins(8, 0, 0, 0)
        refine.addRow(self.smooth_junctions)
        refine.addRow(self.sculpt_button)
        refine.addRow("Brush", self.brush_box)
        refine.addRow("Size", self.brush_radius)
        refine.addRow("Strength", self.brush_strength)
        edits = QHBoxLayout()
        edits.addWidget(self.undo_edit)
        edits.addWidget(self.reset_edits)
        refine.addRow(edits)
        refine.addRow(self.edit_info)
        self.refine_box = QWidget()
        self.refine_box.setLayout(refine)
        layout.addWidget(_Section("Refine by hand (optional)", self.refine_box, expanded=True))
        layout.addStretch(1)

        self.estimate_button.clicked.connect(session.estimate_symmetry_plane)
        self.mirror_button.clicked.connect(session.build_reconstruction)
        self.smooth_junctions.clicked.connect(session.smooth_junctions)
        self.sculpt_button.toggled.connect(
            lambda on: self.mode_requested.emit(Mode.SCULPT if on else Mode.NAVIGATE)
        )
        self.brush_box.currentIndexChanged.connect(
            lambda _i: setattr(session, "brush", self.brush_box.currentData())
        )
        self.brush_radius.valueChanged.connect(
            lambda v: setattr(session, "brush_radius_mm", float(v))
        )
        self.brush_strength.valueChanged.connect(
            lambda v: setattr(session, "brush_strength", v / 100.0)
        )
        self.undo_edit.clicked.connect(session.undo_edit)
        self.reset_edits.clicked.connect(session.reset_edits)
        session.reconstruction_changed.connect(self.refresh)
        session.resection_changed.connect(self.refresh)
        session.reconstruction_edited.connect(self.refresh_edits)
        self.refresh()

    def refresh_edits(self) -> None:
        session = self.session
        ready = session.reconstruction is not None
        self.refine_box.setEnabled(ready)
        self.undo_edit.setEnabled(session.can_undo_edit)
        moved = session.reconstruction_edited_mm
        self.reset_edits.setEnabled(moved > 0.0)
        if not ready:
            self.edit_info.setText("Available once the jaw is reconstructed.")
            set_role(self.edit_info, "empty")
        elif moved > 0.0:
            self.edit_info.setText(
                f"Edited by hand: up to {moved:.2f} mm from the computed surface. "
                "Exports include the edits."
            )
            set_role(self.edit_info, "warning")
        else:
            self.edit_info.setText("As computed: no hand edits.")
            set_role(self.edit_info, "hint")

    def refresh(self) -> None:
        session = self.session
        self.refresh_edits()
        plane = session.symmetry_plane
        if plane is None:
            self.plane_info.setText(
                "The plane of symmetry is found automatically when you reconstruct."
            )
            set_role(self.plane_info, "hint")
        else:
            self.plane_info.setText(
                f"Plane of symmetry tilted {plane.tilt_deg:.2f}° from the "
                f"left-right axis; {plane.symmetry:.0%} of the bone mirrors onto bone "
                f"(within {SYMMETRY_TOLERANCE_MM:g} mm)."
            )
            set_role(self.plane_info, "warning" if plane.symmetry < SYMMETRY_WARNING else "hint")
        reconstruction = session.reconstruction
        lines = []
        if session.coverage is not None:
            lines.append(session.coverage.summary())
        self.mirror_button.setEnabled(bool(session.planes))
        if reconstruction is None:
            lines.append(
                "The rebuilt jaw replaces the bone in the 3-D view: ivory is the "
                "bone that stays, teal the mirrored segment."
                if session.planes
                else "Place the cuts (step 3) first."
            )
            self.coverage_info.setText("\n".join(lines))
            set_role(self.coverage_info, "empty")
            return
        lines.extend(reconstruction.report.summary_lines())
        lines.append(f"Mirrored segment volume: {session.graft_volume_mm3:.0f} mm³")
        self.coverage_info.setText("\n".join(lines))
        set_role(
            self.coverage_info,
            "warning" if reconstruction.report.donorless_voxels else "hint",
        )


class PlatePanel(QWidget):
    mode_requested = pyqtSignal(object)
    #: plate mesh, hole centres, screw trajectories
    overlays_changed = pyqtSignal(bool, bool, bool, bool)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session

        # -- plate library -------------------------------------------------
        # Brand, then shape, then length (hole count).
        self.ref_search = QLineEdit()
        self.ref_search.setPlaceholderText("e.g. 50-794-20-09, then Enter")
        self.ref_search.setClearButtonEnabled(True)
        self.ref_search.setToolTip(
            "Type the REF printed on the plate's packet and press Enter to choose that plate."
        )
        self.brand_box = QComboBox()
        for brand in plate_brands():
            self.brand_box.addItem(brand, brand)
        # Open on the plate the session starts with.
        start = session.plate_asset
        if start is not None:
            self.brand_box.setCurrentIndex(max(self.brand_box.findData(start.brand), 0))
        self.family_box = QComboBox()
        self._fill_families()
        if start is not None:
            self.family_box.setCurrentIndex(max(self.family_box.findData(start.family), 0))
        self.model_box = QComboBox()
        self.retained = QSpinBox()
        self.retained.setMinimum(2)
        self.retained.setKeyboardTracking(False)
        self.retained.setSuffix(" holes")
        self.retained.setToolTip(
            "How many holes of this plate stay. It cuts itself to what its course needs; a number set here "
            "stands until another plate is chosen. The full count keeps the whole plate."
        )
        self.course_box = QComboBox()
        self.course_box.addItem("From the condylar neck, past the far cut", "neck")
        self.course_box.addItem("Centred on the resection", "centred")
        self.course_box.setToolTip(
            "From the neck: the plate starts at the condylar neck nearer the resection and runs along the lower "
            "border to a few holes past the far cut; the rest of it is cut off. Centred: the same holes each side."
        )
        self.status_badge = QLabel("")
        self.clearance = QDoubleSpinBox()
        self.clearance.setRange(0.0, 5.0)
        self.clearance.setSingleStep(0.1)
        self.clearance.setDecimals(1)
        self.clearance.setSuffix(" mm clearance")
        self.clearance.setValue(session.plate_clearance_mm)
        self.clearance.setToolTip(
            "How far the plate's inner face stands off the bone surface"
        )
        self.show_distortion = QCheckBox("Show holes as bending leaves them")
        self.show_distortion.setChecked(True)
        self.show_distortion.setToolTip(
            "Screw holes do not stay round through contouring. Show the "
            "predicted oval, or the catalogue's nominal circle."
        )
        self.use_insets = QCheckBox("Bending insets fitted")
        self.use_insets.setTristate(True)
        self.use_insets.setCheckState(Qt.CheckState.PartiallyChecked)
        self.use_insets.setToolTip(
            "Insets fill the threaded holes while the plate is contoured and "
            "keep them round. Leave partially checked to follow the kit's own "
            "default."
        )
        self.hole_report = QLabel("")
        self.hole_report.setWordWrap(True)
        self.bend_plate = QCheckBox("Bend the plate to the path")
        self.bend_plate.setChecked(True)
        self.bend_plate.setToolTip(
            "Sweep the inter-hole bridges onto the path. Screw-hole "
            "neighbourhoods stay rigid, so hole diameter and plate thickness "
            "are unchanged."
        )
        self.show_plate = QCheckBox("Plate mesh")
        self.show_plate.setChecked(True)
        self.show_holes = QCheckBox("Hole centres")
        self.show_holes.setChecked(True)
        self.show_screws = QCheckBox("Screw trajectories")
        self.show_marking = QCheckBox("Etched marking")
        self.show_marking.setChecked(True)
        self.show_marking.setToolTip(
            "The laser mark on the plate face, at its real 100 um etch depth"
        )
        self.properties = QLabel("")
        self.properties.setWordWrap(True)
        self.fit_status = QLabel("")
        self.fit_status.setWordWrap(True)

        self.kit_box = QComboBox()
        for kit in load_kits():
            self.kit_box.addItem(kit.name, kit.id)

        self.guide_toggle = QPushButton("Rehearse the bends on the keys")
        self.guide_toggle.setCheckable(True)
        self.guide_back = QPushButton("Back")
        self.guide_next = QPushButton("Next bend")
        self.guide_text = QLabel("")
        self.guide_text.setWordWrap(True)

        self.place_button = QPushButton("Where the plan puts it")
        self.place_button.setToolTip(
            "Let the plan place this plate again: centred on the resection, or from the condylar neck, "
            "as the course says. Undo brings back where it was."
        )
        # How it is put on the jaw: placed by the plan and slid along it, or drawn by hand.
        self.method_slide = QRadioButton("Along the jaw: slide it into place")
        self.method_hand = QRadioButton("Draw its path on the bone by hand")
        self.method_group = QButtonGroup(self)
        self.method_group.addButton(self.method_slide)
        self.method_group.addButton(self.method_hand)
        self.method_slide.setChecked(True)
        # The slider reads in half millimetres along the bone from the midline, the
        # patient's right to the left: as the jaw is seen from the front.
        self.slide = _AlongJaw()
        self.slide.setSingleStep(1)
        self.slide.setPageStep(10)
        self.slide.setToolTip(
            "Where the plate's middle lies along the jaw, in millimetres along the bone from the midline. "
            "It runs as far as the plate goes with every hole on the jaw. The ticks are 10 mm apart "
            "from the midline; the longer one is the midline."
        )
        self.slide_back = QToolButton()
        self.slide_back.setArrowType(Qt.ArrowType.LeftArrow)
        self.slide_back.setToolTip("Half a millimetre towards the patient's right")
        self.slide_on = QToolButton()
        self.slide_on.setArrowType(Qt.ArrowType.RightArrow)
        self.slide_on.setToolTip("Half a millimetre towards the patient's left")
        for button in (self.slide_back, self.slide_on):
            button.setAutoRepeat(True)
            button.setAutoRepeatDelay(300)
            button.setAutoRepeatInterval(60)
        self.slide_right_end = QLabel("Patient's right")
        self.slide_left_end = QLabel("Patient's left")
        for label in (self.slide_right_end, self.slide_left_end):
            set_role(label, "hint")
        self.slide_readout = QLabel("")
        self.slide_readout.setWordWrap(True)
        self.centre_button = QPushButton("Centre on the midline")
        self._setting_slide = False
        self.sign = QLabel("")
        self.sign.setWordWrap(True)
        self.sign.setVisible(False)
        self.use_suggested = QPushButton("")
        self.use_suggested.setVisible(False)
        self.draw_button = QPushButton("Draw plate path on the bone")
        self.draw_button.setCheckable(True)
        self.undo_point = QPushButton("Remove last point")
        self.clear_path = QPushButton("Clear path")
        self.verdict = QLabel("")
        self.verdict.setWordWrap(True)
        self.use_length = QPushButton("")
        self.use_length.setVisible(False)

        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            [
                "node",
                "from start (mm)",
                "in-plane (°)",
                "out-of-plane (°)",
                "twist (°)",
                "segment (mm)",
            ]
        )
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)

        self.steps_table = QTableWidget(0, 5)
        self.steps_table.setHorizontalHeaderLabels(
            ["step", "kind", "from cut end", "angle", "instruction"]
        )
        self.steps_table.verticalHeader().setVisible(False)
        self.steps_table.setWordWrap(True)
        self.steps_table.horizontalHeader().setStretchLastSection(True)

        self.screws_table = QTableWidget(0, 4)
        self.screws_table.setHorizontalHeaderLabels(["hole", "screw", "bone (mm)", "why"])
        self.screws_table.verticalHeader().setVisible(False)
        self.screws_table.horizontalHeader().setStretchLastSection(True)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.screws_table, "Screws")
        self.tabs.addTab(self.table, "Bend table")
        self.tabs.addTab(self.steps_table, "Bench steps")
        self.tabs.setMinimumHeight(220)

        self.summary = QLabel("No plate path.")
        self.summary.setWordWrap(True)
        self.fit_info = QLabel("")
        self.fit_info.setWordWrap(True)

        layout = QVBoxLayout(self)

        # 1. Which plate: the one choice this step needs. It places itself.
        library = QFormLayout()
        library.addRow("Find by REF", self.ref_search)
        library.addRow("Brand", self.brand_box)
        library.addRow("Plate", self.family_box)
        library.addRow("Stock length", self.model_box)
        library.addRow("Holes to keep", self.retained)
        library.addRow("Course", self.course_box)
        library.addRow("", self.status_badge)
        layout.addLayout(library)

        # 2. Where it lies: slid along the jaw, or a path drawn by hand.
        heading = QLabel("Where it lies on the jaw")
        set_role(heading, "section")
        layout.addWidget(heading)
        layout.addWidget(self.method_slide)
        self.slide_block = QWidget()
        sliding = QVBoxLayout(self.slide_block)
        sliding.setContentsMargins(20, 0, 0, 4)
        row = QHBoxLayout()
        row.addWidget(self.slide_back)
        row.addWidget(self.slide, 1)
        row.addWidget(self.slide_on)
        sliding.addLayout(row)
        ends = QHBoxLayout()
        ends.addWidget(self.slide_right_end)
        ends.addStretch(1)
        ends.addWidget(self.slide_left_end)
        sliding.addLayout(ends)
        sliding.addWidget(self.slide_readout)
        row = QHBoxLayout()
        row.addWidget(self.centre_button)
        row.addWidget(self.place_button)
        sliding.addLayout(row)
        sliding.addWidget(
            _hint(
                "Drag the slider, or take hold of the plate in the view and drag it along the jaw. "
                "The arrow keys and the arrow buttons move it half a millimetre, Page Up and Page Down 5 mm; "
                "it is fitted to the bone when you stop."
            )
        )
        layout.addWidget(self.slide_block)
        layout.addWidget(self.method_hand)
        self.hand_block = QWidget()
        by_hand_layout = QVBoxLayout(self.hand_block)
        by_hand_layout.setContentsMargins(20, 0, 0, 4)
        by_hand_layout.addWidget(self.draw_button)
        by_hand_layout.addWidget(
            _hint(
                "Click along the outer face of the jaw where the plate will lie; "
                "after reconstructing, click across the rebuilt segment too."
            )
        )
        row = QHBoxLayout()
        row.addWidget(self.undo_point)
        row.addWidget(self.clear_path)
        by_hand_layout.addLayout(row)
        layout.addWidget(self.hand_block)

        # 3. Will it do? A sign anyone can read, then the reasons on demand.
        layout.addWidget(self.sign)
        layout.addWidget(self.use_suggested)
        layout.addWidget(self.summary)
        layout.addWidget(self.verdict)
        layout.addWidget(self.use_length)

        self.details = _Section(
            "Why: fit, contact and screw holes",
            _boxed(self.fit_info, self.fit_status, self.hole_report),
        )
        layout.addWidget(self.details)

        # 4. Bending.
        bending = QFormLayout()
        bending.setContentsMargins(8, 0, 0, 0)
        bending.addRow("", self.bend_plate)
        bending.addRow("Standoff", self.clearance)
        bending.addRow("Bending kit", self.kit_box)
        bending_box = QWidget()
        bending_box.setLayout(bending)
        layout.addWidget(_Section("Bending", bending_box))
        rehearsal = QWidget()
        rehearsal_layout = QVBoxLayout(rehearsal)
        rehearsal_layout.setContentsMargins(0, 0, 0, 0)
        rehearsal_layout.addWidget(self.guide_toggle)
        stepper = QHBoxLayout()
        stepper.addWidget(self.guide_back)
        stepper.addWidget(self.guide_next)
        rehearsal_layout.addLayout(stepper)
        rehearsal_layout.addWidget(self.guide_text)
        layout.addWidget(_Section("Bend a fresh plate on its keys", rehearsal, expanded=True))
        layout.addWidget(
            _Section("Screw-hole options", _boxed(self.show_distortion, self.use_insets))
        )
        toggles = QGridLayout()
        toggles.addWidget(self.show_plate, 0, 0)
        toggles.addWidget(self.show_holes, 0, 1)
        toggles.addWidget(self.show_screws, 1, 0)
        toggles.addWidget(self.show_marking, 1, 1)
        show = QWidget()
        show.setLayout(toggles)
        layout.addWidget(_Section("Show", show))
        layout.addWidget(_Section("Plate properties", _boxed(self.properties)))
        layout.addWidget(self.tabs, 1)

        self.brand_box.currentIndexChanged.connect(self._on_brand)
        self.family_box.currentIndexChanged.connect(self._on_family)
        self.model_box.currentIndexChanged.connect(self._on_model)
        self.ref_search.returnPressed.connect(self._on_ref_search)
        self.retained.valueChanged.connect(session.set_retained_holes)
        self.course_box.currentIndexChanged.connect(
            lambda i: session.set_plate_course(self.course_box.itemData(i))
        )
        self.clearance.valueChanged.connect(session.set_plate_clearance)
        self.bend_plate.toggled.connect(session.set_plate_bending)
        self.show_distortion.toggled.connect(session.set_hole_distortion_shown)
        self.use_insets.stateChanged.connect(self._on_insets)
        for box in (
            self.show_plate,
            self.show_holes,
            self.show_screws,
            self.show_marking,
        ):
            box.toggled.connect(self._emit_overlays)
        self.kit_box.currentIndexChanged.connect(
            lambda i: session.set_bending_kit(self.kit_box.itemData(i))
        )
        self.draw_button.toggled.connect(
            lambda on: self.mode_requested.emit(Mode.PLATE if on else Mode.NAVIGATE)
        )
        self.undo_point.clicked.connect(session.remove_last_plate_point)
        self.clear_path.clicked.connect(session.clear_plate_path)
        self.use_length.clicked.connect(session.use_fitting_length)
        self.place_button.clicked.connect(session.place_plate_as_planned)
        self.method_slide.toggled.connect(lambda on: on and self._choose_method("auto"))
        self.method_hand.toggled.connect(lambda on: on and self._choose_method("hand"))
        self.slide.sliderPressed.connect(session.begin_plate_drag)
        self.slide.valueChanged.connect(self._on_slide)
        self.slide.sliderReleased.connect(session.end_plate_drag)
        self.slide_back.clicked.connect(
            lambda: self.slide.triggerAction(QAbstractSlider.SliderAction.SliderSingleStepSub)
        )
        self.slide_on.clicked.connect(
            lambda: self.slide.triggerAction(QAbstractSlider.SliderAction.SliderSingleStepAdd)
        )
        self.centre_button.clicked.connect(lambda: session.slide_plate_to(0.0))
        session.plate_sliding.connect(self._refresh_slide)
        self.guide_toggle.toggled.connect(self._on_guide_toggle)
        self.guide_back.clicked.connect(lambda: session.set_guide_step(session.guide_step - 1))
        self.guide_next.clicked.connect(lambda: session.set_guide_step(session.guide_step + 1))
        session.guide_view_changed.connect(self._refresh_guide_view)
        self.use_suggested.clicked.connect(session.use_suggested_length)
        session.plate_changed.connect(self.refresh)
        self._on_family()
        self._refresh_guide_view()

    # -- where it lies ----------------------------------------------------

    def _choose_method(self, method: str) -> None:
        """Slide the plan's plate along the jaw, or draw a path by hand: drawing starts
        at once, and going back to sliding puts the pen down."""
        if self._setting_slide:
            return
        self.session.set_plate_method(method)
        self.draw_button.setChecked(method == "hand")
        self._refresh_slide()

    def _on_slide(self, value: int) -> None:
        if self._setting_slide:
            return
        # Dragged, it is fitted as it goes and in full when let go; stepped by keys or
        # buttons, in full a moment after the last step.
        self.session.slide_plate_to(0.5 * value, settle=not self.slide.isSliderDown())

    @staticmethod
    def _from_midline(mm: float) -> str:
        if abs(mm) < 0.25:
            return "on the midline"
        return f"{abs(mm):.1f} mm to the patient's {'left' if mm > 0 else 'right'} of the midline"

    def _refresh_slide(self) -> None:
        """The method chosen, and the slider where the plate is: while it is being slid,
        the slider is left where the hand has it."""
        session = self.session
        auto = session.plate_method == "auto"
        self._setting_slide = True
        try:
            self.method_slide.setChecked(auto)
            self.method_hand.setChecked(not auto)
        finally:
            self._setting_slide = False
        self.slide_block.setVisible(auto)
        self.hand_block.setVisible(not auto)
        slide = session.plate_slide()
        for widget in (self.slide, self.slide_back, self.slide_on, self.centre_button):
            widget.setEnabled(slide is not None)
        if slide is None:
            self.slide_readout.setText(
                "This plate runs the whole of the jaw's length: there is no room to slide it."
                if session.can_drag_plate else
                "Once a plate is placed on the jaw, slide it along here."
            )
            set_role(self.slide_readout, "hint")
            return
        low, high = int(np.ceil(2.0 * slide.low_mm - 1e-9)), int(np.floor(2.0 * slide.high_mm + 1e-9))
        self._setting_slide = True
        try:
            self.slide.setRange(low, max(high, low))
            if not self.slide.isSliderDown():
                self.slide.setValue(int(round(2.0 * slide.at_mm)))
        finally:
            self._setting_slide = False
        at = 0.5 * self.slide.value() if self.slide.isSliderDown() else slide.at_mm

        def short(mm: float) -> str:
            return "the midline" if abs(mm) < 0.25 else f"{abs(mm):.1f} mm {'left' if mm > 0 else 'right'}"

        self.slide_readout.setText(
            f"Its middle is {self._from_midline(at)}.\nRoom to slide: {short(slide.low_mm)} to "
            f"{short(slide.high_mm)} of the midline, every hole on the jaw."
        )
        set_role(self.slide_readout, "status")

    # -- plate library ---------------------------------------------------

    def _fill_families(self) -> None:
        """The plate shapes of the chosen brand."""
        self.family_box.blockSignals(True)
        self.family_box.clear()
        for family_id, shape in families_of(self.brand_box.currentData()):
            self.family_box.addItem(shape, family_id)
        self.family_box.blockSignals(False)

    def _on_brand(self) -> None:
        self._fill_families()
        self._on_family()

    def _on_family(self) -> None:
        # A new family: its length follows the path until one is picked.
        family = self.family_box.currentData()
        self._loading_models = True
        try:
            self.model_box.clear()
            for asset in assets_in_family(family):
                self.model_box.addItem(
                    _length_label(asset), asset.id
                )
        finally:
            self._loading_models = False
        if self.model_box.count():
            self.session.set_plate_asset(self.model_box.itemData(0), length_chosen=False)
        self.refresh_library()

    def _on_ref_search(self) -> None:
        """Choose the plate whose maker's number was typed, as on its packet."""
        text = self.ref_search.text().strip()
        if not text:
            return
        found = assets_by_ref(text)
        if len(found) == 1:
            said = f"REF {found[0].ref}: {found[0].brand}, {found[0].name}"
            self.session.set_plate_asset(found[0].id)
            self.ref_search.setToolTip(said)
            self.session.message.emit(f"Chose {said}.")
            self.refresh_library()
            return
        if not found:
            said = f"No plate in the library has the REF {text}."
        else:
            listed = ", ".join(a.ref for a in found[:6]) + (", ..." if len(found) > 6 else "")
            said = f"{len(found)} plates start with {text}: {listed}. Type more of it."
        self.ref_search.setToolTip(said)
        self.session.message.emit(said)
        self.ref_search.selectAll()

    def _on_model(self) -> None:
        if getattr(self, "_loading_models", False):
            return
        asset_id = self.model_box.currentData()
        if asset_id:
            self.session.set_plate_asset(asset_id)
        self.refresh_library()

    def _on_insets(self, state: int) -> None:
        """Tri-state: follow the kit, force insets on, or force them off."""
        value = {
            Qt.CheckState.PartiallyChecked.value: None,
            Qt.CheckState.Checked.value: True,
            Qt.CheckState.Unchecked.value: False,
        }.get(int(state))
        self.session.set_bending_insets(value)

    def _emit_overlays(self) -> None:
        self.overlays_changed.emit(
            self.show_plate.isChecked(),
            self.show_holes.isChecked(),
            self.show_screws.isChecked(),
            self.show_marking.isChecked(),
        )

    def _select_current_asset(self) -> None:
        """Show the plate the session is using, however it was chosen."""
        asset = self.session.plate_asset
        if asset is None:
            return
        refill = False
        if self.brand_box.currentData() != asset.brand:
            index = self.brand_box.findData(asset.brand)
            if index >= 0:
                self.brand_box.blockSignals(True)
                self.brand_box.setCurrentIndex(index)
                self.brand_box.blockSignals(False)
                self._fill_families()
                # The lengths listed are still the old brand's, whichever family shows.
                refill = True
        if refill or self.family_box.currentData() != asset.family:
            index = self.family_box.findData(asset.family)
            if index >= 0:
                self.family_box.blockSignals(True)
                self.family_box.setCurrentIndex(index)
                self.family_box.blockSignals(False)
                self._loading_models = True
                try:
                    self.model_box.clear()
                    for candidate in assets_in_family(asset.family):
                        self.model_box.addItem(
                            _length_label(candidate),
                            candidate.id,
                        )
                finally:
                    self._loading_models = False
        index = self.model_box.findData(asset.id)
        if index >= 0 and index != self.model_box.currentIndex():
            self.model_box.blockSignals(True)
            self.model_box.setCurrentIndex(index)
            self.model_box.blockSignals(False)

    def refresh_library(self) -> None:
        """Mirror the selected asset's identity, status and fit into the panel."""
        self._select_current_asset()
        asset = self.session.active_plate_asset
        if asset is not None:
            self.retained.blockSignals(True)
            self.retained.setMaximum(self.session.plate_asset.hole_count)
            self.retained.setValue(asset.hole_count)
            self.retained.blockSignals(False)
        self.course_box.blockSignals(True)
        self.course_box.setCurrentIndex(self.course_box.findData(self.session.plate_course))
        self.course_box.blockSignals(False)
        if asset is None:
            self.status_badge.setText("No plate selected")
            set_role(self.status_badge, "hint")
            self.properties.setText("Choose a plate model to see its properties.")
            self.fit_status.setText("")
            return

        self.status_badge.setText(asset.status_label)
        set_role(
            self.status_badge, "badge-exact" if asset.exact else "badge-generic"
        )
        self.properties.setText("\n".join(asset.summary_lines()))

        fitted = self.session.fitted_plate
        warnings = self.session.plate_fit_warnings
        if fitted is None:
            self.fit_status.setText("Choose a plate and it will be placed on the jaw.")
            set_role(self.fit_status, "hint")
            return
        bent = self.session.bent_plate
        problems = self.session.plate_fit_problems
        if bent is None:
            text = (
                f"Placed rigidly on {fitted.holes_used} of {asset.hole_count} "
                f"holes. Residual: max {fitted.max_residual_mm:.2f} mm, "
                f"rms {fitted.rms_residual_mm:.2f} mm."
            )
        else:
            finite = [a for a in bent.bend_angles_deg if a == a]
            worst = max(finite) if finite else 0.0
            text = (
                f"Bent onto the path. Screw holes held rigid; bridges swept. "
                f"Largest bend at a hole {worst:.1f}°."
            )
        contact = self.session.plate_contact
        if contact is not None and len(contact.clearance_mm):
            text += (
                f"\nAt {len(contact.clearance_mm)} hole centres: bone clearance {contact.clearance_mm.min():.2f} to "
                f"{contact.clearance_mm.max():.2f} mm."
            )
        for line in problems:
            text += f"\nProblem: {line}"
        for line in warnings:
            text += f"\n{line}"
        self.fit_status.setText(text)
        set_role(
            self.fit_status,
            "danger" if problems else ("warning" if warnings else "hint"),
        )
        self._refresh_hole_report()

    def _refresh_hole_report(self) -> None:
        """What this bending plan does to the screw holes, hole by hole."""
        report = self.session.hole_distortion
        if report is None:
            self.hole_report.setText(
                "Once a plate is placed and bent, this shows what the bends "
                "do to its screw holes."
            )
            set_role(self.hole_report, "hint")
            return
        lines = list(report.summary_lines())
        compromised = [h for h in report.holes if not h.takes_locking_screw]
        for hole in compromised[:4]:
            lines.append(hole.describe())
        if len(compromised) > 4:
            lines.append(f"...and {len(compromised) - 4} more.")
        self.hole_report.setText("\n".join(lines))
        set_role(
            self.hole_report,
            "danger" if report.problems else ("warning" if compromised else "hint"),
        )

    def _refresh_fit(self) -> None:
        fit = self.session.fit
        self.steps_table.setRowCount(0)
        if fit is None:
            self.fit_info.setText("")
            return
        self._refresh_verdict(fit)
        # With the plate placed for you, the sign above already says all this.
        automatic = self.session.plate_auto and self.session.plate_verdict is not None
        self.verdict.setVisible(not automatic)
        if automatic:
            self.use_length.setVisible(False)
        lines = [fit.verdict]
        if fit.holes_proximal or fit.holes_distal:
            lines.append(
                f"Screw holes: {fit.holes_proximal} proximal, "
                f"{fit.holes_over_defect} over the defect, {fit.holes_distal} distal."
            )
        lines.extend(f"Problem: {p}" for p in fit.problems)
        lines.extend(f"Note: {w}" for w in fit.warnings[:4])
        self.fit_info.setText("\n".join(lines))
        set_role(self.fit_info, "danger" if fit.problems else "hint")

        rows = steps_as_rows(self.session.steps)
        reference = self.session.steps[0].distance_origin if self.session.steps else "cut end"
        self.steps_table.horizontalHeaderItem(2).setText(f"from {reference}")
        self.steps_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, text in enumerate(row):
                self.steps_table.setItem(r, c, QTableWidgetItem(text))
        self.steps_table.resizeColumnsToContents()
        self.steps_table.resizeRowsToContents()

    def _refresh_verdict(self, fit) -> None:
        session = self.session
        problems = list(fit.problems) + list(session.plate_fit_problems)
        warnings = list(session.plate_fit_warnings)
        if problems:
            text = f"Needs attention: {problems[0]}"
            if len(problems) > 1:
                text += f" (+{len(problems) - 1} more below)"
            role = "danger"
        elif warnings:
            text = f"Check fit: {warnings[0]}"
            role = "warning"
        else:
            text = "Fits: the plate spans the plan with sound screw purchase each side."
            role = "hint"
        self.verdict.setText(text)
        set_role(self.verdict, role)
        asset = session.active_plate_asset
        option = fit.option
        if asset is not None and option is not None and option.holes != asset.hole_count:
            self.use_length.setText(
                f"Use the {option.holes}-hole length ({option.length_mm:.0f} mm), "
                "the shortest that spans the plan"
            )
            self.use_length.setVisible(True)
        else:
            self.use_length.setVisible(False)

    def _on_guide_toggle(self, on: bool) -> None:
        if on:
            if not self.session.enter_guide_view():
                self.guide_toggle.blockSignals(True)
                self.guide_toggle.setChecked(False)
                self.guide_toggle.blockSignals(False)
        else:
            self.session.leave_guide_view()

    def _refresh_guide_view(self) -> None:
        session = self.session
        on = session.guide_view_on
        self.guide_toggle.blockSignals(True)
        self.guide_toggle.setChecked(on)
        self.guide_toggle.blockSignals(False)
        self.guide_back.setEnabled(on and session.guide_step > 0)
        self.guide_next.setEnabled(on and session.guide_step < session.guide_step_count - 1)
        if on:
            self.guide_text.setText(
                f"Step {session.guide_step + 1} of {session.guide_step_count}. {session.guide_step_text}"
            )
        else:
            self.guide_text.setText(
                "See the fresh plate, then each key in its order with the bender's head on it, "
                "before touching the real one."
            )

    SIGN_STYLES = {
        "good": ("#1b7f3b", "\u2713"),
        "caution": ("#b26a00", "!"),
        "bad": ("#c62828", "\u2715"),
    }

    def _refresh_sign(self) -> None:
        """The verdict on this plate, big enough not to be missed, and its screws."""
        verdict = self.session.plate_verdict
        self.screws_table.setRowCount(0)
        if verdict is None:
            self.sign.setVisible(False)
            self.use_suggested.setVisible(False)
            return
        colour, mark = self.SIGN_STYLES[verdict.level]
        text = f"<b>{mark} {verdict.headline}</b>"
        if verdict.reasons or verdict.notes:
            text += "<br>" + "<br>".join([*verdict.reasons, *verdict.notes])
        self.sign.setText(text)
        self.sign.setStyleSheet(
            f"QLabel {{ background: {colour}; color: white; padding: 8px; border-radius: 6px; }}"
        )
        self.sign.setVisible(True)
        if verdict.suggested_holes is not None:
            self.use_suggested.setText(f"Use the {verdict.suggested_holes}-hole plate")
        self.use_suggested.setVisible(verdict.suggested_holes is not None)
        labels = {"screw": "yes", "spare": "spare", "skip": "no", "no bone": "no"}
        self.screws_table.setRowCount(len(verdict.holes))
        for row, hole in enumerate(verdict.holes):
            bone = "" if hole.bone_depth_mm != hole.bone_depth_mm else f"{hole.bone_depth_mm:.0f}"
            for column, value in enumerate((str(hole.index + 1), labels[hole.state], bone, hole.why)):
                self.screws_table.setItem(row, column, QTableWidgetItem(value))

    def refresh(self) -> None:
        self.refresh_library()
        self._refresh_slide()
        self._refresh_sign()
        plan = self.session.plate_plan
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self._refresh_fit()
        if plan is None or self.session.fit is None:
            self.verdict.setText("")
            self.use_length.setVisible(False)
        if plan is None:
            count = len(self.session.plate_points)
            self.summary.setText(
                "Choose a plate: it places itself." if count == 0 else
                f"{count} point so far: click at least one more along the bone."
            )
            set_role(self.summary, "empty")
            self.table.setSortingEnabled(True)
            return

        table_plan = self.session.fitted_hole_plan or plan
        rows = bend_table_rows(table_plan)
        self.table.setRowCount(len(rows))
        for r, (node, text_row) in enumerate(zip(table_plan.bends, rows)):
            values = [
                float(node.index),
                node.cumulative_mm,
                node.in_plane_deg,
                node.out_of_plane_deg,
                node.twist_deg,
                node.segment_length_mm,
            ]
            for c, (text, value) in enumerate(zip(text_row, values)):
                self.table.setItem(r, c, _NumericItem(text, value))
        self.table.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.table.setSortingEnabled(True)
        self.table.resizeColumnsToContents()

        asset = self.session.active_plate_asset
        plate = (
            f"{asset.hole_count}-hole plate ({asset.length_mm:.0f} mm)"
            if asset is not None else "Plate"
        )
        self.summary.setText(
            f"{plate} on a {format_mm(plan.total_length_mm)} path along the bone."
        )
        set_role(self.summary, "status")


def _plain(value: float) -> str:
    return "" if value is None or not np.isfinite(value) else f"{value:.3f}"


class ExportPanel(QWidget):
    """Every file the plan produces, in one place, each saying what it is for."""

    #: (key, button text, what it is for)
    ITEMS = (
        ("print-kit", "Prepare mandible print kit", "Choose your printer and what the main part keeps whole: the jaw is cut into parts that fit it and print quickest, each lying as low as it goes, joined by plug and socket; solid, honeycomb or hollow. No supports: your printer's software adds its own."),
        ("mandible", "Mandible (STL)", "The patient's mandible on its own, separated from the skull."),
        ("jaw", "Reconstructed jaw (STL)", "The mandible as rebuilt, to print as a model."),
        ("segment", "Mirrored segment only (STL)", "Just the part that fills the defect."),
        ("fragment", "Resected segment (STL)", "The bone the cuts remove."),
        ("plate", "Bent plate (STL)", "The plate as planned, to print and bend against."),
        ("guide", "Bending guide (STL + table + written guide)", "One small printed key per bend, made for this plate as cut and your bender. For a bend out of the plate's plane the key sits up in the bender's arch, its pins in the two holes, and the plate stops when it lies flat on it; for one in the plate's plane, a tray to check it on. Each key's press is checked step by step, and each pressed key solved for its stress in your resin. Every key lies on its flat side, ready to print; your printer's software adds supports if you want them. Beside them, a PDF says what each piece is and what to do with it, step by step in order, with a picture of each and the plate drawn at full size."),
        ("bends", "Bend table (CSV)", "Angle at every screw hole."),
        ("steps", "Bench steps (CSV)", "The bending steps for the chosen kit, in order."),
        ("resection", "Resection summary (CSV)", "Cut positions, angles and margins."),
        ("jaw-guide", "Jaw cutting guide (STL + table)", "The guide for the jaw's own cuts: a slot for each, the whole height of the jaw, its kept wall on the planned cut so the saw's kerf comes out of the bone removed; sleeves that drill the bent plate's holes in the jaw that stays before any cut, so the plate puts its ends back where they were; screws off the plate. It goes on the jaw's outer face and under its lower border, and lifts straight off. Checked in use, with the gap the cuts leave against the fibula's pieces."),
        ("fibula-guide", "Fibula cutting guide (STL + cut list)", "The guide that sits on the fibula with a slot or window for every cut and holes for its screws, checked in use; with the cut list: each piece, where its cuts cross the fibula and how they lean."),
        ("fibula-pieces", "Fibula pieces in the jaw (STL)", "The planned pieces of fibula where they go in the jaw, to print with the jaw as a model."),
    )
    #: (what it is called, its name on the head, least, most)
    HEAD_FIELDS = (
        ("Post diameter", "post_diameter_mm", 2.0, 40.0),
        ("Lobes apart, centre to centre", "lobe_spacing_mm", 5.0, 60.0),
        ("Lobe radius", "lobe_radius_mm", 1.0, 20.0),
        ("Arch rise above the lobes", "arch_rise_mm", 0.0, 30.0),
        ("Arch radius", "arch_radius_mm", 2.0, 80.0),
        ("Widest opening", "opening_mm", 1.0, 40.0),
        ("Head depth along the post", "pocket_depth_mm", 4.0, 40.0),
    )
    export_requested = pyqtSignal(str)

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        self.buttons: dict[str, QPushButton] = {}
        layout = QVBoxLayout(self)
        layout.addWidget(
            _hint(
                "Every file carries the MandiPlan attribution; tables carry the "
                "disclaimer. Plates are generic approximations — check them "
                "against the plate in your hand."
            )
        )
        for key, text, purpose in self.ITEMS:
            button = QPushButton(text + "…")
            button.setToolTip(purpose)
            button.clicked.connect(lambda _c=False, k=key: self.export_requested.emit(k))
            self.buttons[key] = button
            layout.addWidget(button)
            layout.addWidget(_hint(purpose))
            if key == "guide":
                options = QWidget()
                form = QFormLayout(options)
                for title, attr, lo, hi, suffix, tip in (
                    ("Pin play per side", "guide_pin_play_mm", 0.0, 0.4, " mm",
                     "How snugly the keys' pins sit in the plate's holes: the tightest of the fit test's pins that goes in by hand."),
                    ("Extra overbend", "guide_extra_overbend_deg", 0.0, 8.0, "\u00b0",
                     "Added to every key's stop, if the fit test's plate stays short of its gauge after release."),
                ):
                    spin = QDoubleSpinBox()
                    spin.setDecimals(2)
                    spin.setRange(lo, hi)
                    spin.setSingleStep(0.05)
                    spin.setSuffix(suffix)
                    spin.setKeyboardTracking(False)
                    spin.setToolTip(tip)
                    spin.setValue(getattr(session, attr))
                    spin.valueChanged.connect(lambda value, name=attr: session.set_guide_setting(name, value))
                    form.addRow(title, spin)
                layout.addWidget(_Section("Fit of the keys", options))
                layout.addWidget(_Section("Strength of the keys", self._strength_options(session)))
                measured = QWidget()
                head_form = QFormLayout(measured)
                head_form.addRow(
                    _hint(
                        "A key nests in the bender's head, so measure yours. Its pins and faces do not depend on "
                        "these; how it sits in the head does."
                    )
                )
                self.head_spins: dict[str, QDoubleSpinBox] = {}
                for title, attr, lo, hi in self.HEAD_FIELDS:
                    spin = QDoubleSpinBox()
                    spin.setDecimals(1)
                    spin.setRange(lo, hi)
                    spin.setSingleStep(0.5)
                    spin.setSuffix(" mm")
                    spin.setKeyboardTracking(False)
                    spin.valueChanged.connect(lambda value, name=attr: session.set_guide_head_value(name, value))
                    head_form.addRow(title, spin)
                    self.head_spins[attr] = spin
                self.head_source = _hint("")
                head_form.addRow(self.head_source)
                layout.addWidget(_Section("Your bender's head", measured))
            if key == "jaw-guide":
                layout.addWidget(_Section("The jaw's guide", self._jaw_guide_options(session)))
        layout.addStretch(1)
        for signal in (
            session.reconstruction_changed,
            session.resection_changed,
            session.plate_changed,
            session.volume_changed,
            session.mandible_changed,
        ):
            signal.connect(self.refresh)
        session.jaw_guide.changed.connect(self._show_jaw_guide)
        self.refresh()

    #: How the two cuts' guides are held together, as the panel names it.
    JOIN_NAMES = (
        ("bar", "One piece, a bar clear of the bone removed"),
        ("seated", "One piece, seated on the bone removed"),
        ("apart", "A piece for each cut"),
    )

    def _jaw_guide_options(self, session) -> QWidget:
        from ..instruments import blades

        jaw = session.jaw_guide
        options = QWidget()
        form = QFormLayout(options)
        self.jaw_blade = QComboBox()
        for blade in blades():
            self.jaw_blade.addItem(blade.label, blade.id)
            self.jaw_blade.setItemData(self.jaw_blade.count() - 1, blade.basis(), Qt.ItemDataRole.ToolTipRole)
        self.jaw_blade.addItem("A blade I have measured\u2026", "custom")
        self.jaw_blade.setCurrentIndex(max(self.jaw_blade.findData(jaw.blade_id), 0))
        self.jaw_blade.activated.connect(lambda _i: jaw.set("blade_id", self.jaw_blade.currentData()))
        form.addRow("Saw blade", self.jaw_blade)
        self.jaw_cut = QDoubleSpinBox()
        self.jaw_cut.setRange(0.2, 2.0)
        self.jaw_cut.setDecimals(2)
        self.jaw_cut.setSingleStep(0.05)
        self.jaw_cut.setSuffix(" mm")
        self.jaw_cut.setKeyboardTracking(False)
        self.jaw_cut.setValue(jaw.custom_cut_mm)
        self.jaw_cut.setToolTip("The width your blade cuts, measured: the kerf in a test cut.")
        self.jaw_cut.valueChanged.connect(lambda value: jaw.set("custom_cut_mm", float(value)))
        form.addRow("Its cut, measured", self.jaw_cut)
        self.jaw_play = QDoubleSpinBox()
        self.jaw_play.setRange(0.0, 0.3)
        self.jaw_play.setDecimals(2)
        self.jaw_play.setSingleStep(0.05)
        self.jaw_play.setSuffix(" mm")
        self.jaw_play.setKeyboardTracking(False)
        self.jaw_play.setValue(jaw.slot_play_mm)
        self.jaw_play.setToolTip("Added each side of the blade's cut: the slot's width is the cut and twice this.")
        self.jaw_play.valueChanged.connect(lambda value: jaw.set("slot_play_mm", float(value)))
        form.addRow("Slot play per side", self.jaw_play)
        self.jaw_join = QComboBox()
        for value, text in self.JOIN_NAMES:
            self.jaw_join.addItem(text, value)
        self.jaw_join.setCurrentIndex(max(self.jaw_join.findData(jaw.join), 0))
        self.jaw_join.setToolTip(
            "Guides joined across the defect put the cuts 0.7 mm from plan in cadavers, against 2.1 mm for "
            "separate pieces (Weijs 2025)."
        )
        self.jaw_join.activated.connect(lambda _i: jaw.set("join", self.jaw_join.currentData()))
        form.addRow("Two cuts", self.jaw_join)
        self.jaw_drill = QCheckBox("Drill the bent plate's holes through it")
        self.jaw_drill.setChecked(jaw.drill_plate_holes)
        self.jaw_drill.toggled.connect(lambda on: jaw.set("drill_plate_holes", bool(on)))
        form.addRow(self.jaw_drill)
        self.jaw_screws = QSpinBox()
        self.jaw_screws.setRange(0, 3)
        self.jaw_screws.setValue(int(jaw.screws_per_end))
        self.jaw_screws.setToolTip("Monocortical 2.0 mm screws holding it to each end of the jaw that stays.")
        self.jaw_screws.valueChanged.connect(lambda value: jaw.set("screws_per_end", int(value)))
        form.addRow("Screws per kept end", self.jaw_screws)
        self.jaw_make = QPushButton("Make and check the jaw's guide")
        self.jaw_make.clicked.connect(lambda _c=False: jaw.make())
        form.addRow(self.jaw_make)
        self.jaw_report = QLabel("")
        self.jaw_report.setWordWrap(True)
        self.jaw_report.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        form.addRow(self.jaw_report)
        return options

    def _show_jaw_guide(self) -> None:
        jaw = self.session.jaw_guide
        self.jaw_cut.setEnabled(jaw.blade_id == "custom")
        lines = jaw.lines()
        if not lines:
            self.jaw_report.setText("")
            return
        head = "Checked in use: it seats, lifts off and guides as planned." if jaw.ok else (
            "Following its use found a fault: read on before printing."
        )
        self.jaw_report.setText("\n".join([head, *lines]))
        self.refresh()

    def _strength_options(self, session) -> QWidget:
        """The resin the keys are printed in and how they are sterilised: what each key's
        stress, solved for at a hard squeeze, is held against."""
        from ..resins import STERILISATIONS, resins

        box = QWidget()
        form = QFormLayout(box)
        form.addRow(
            _hint(
                "Each key is solved for its stress at a hard squeeze (3 kN on the post) and must keep three "
                "times that in hand, and not crack below 5 kN, two hands on the handles."
            )
        )
        self.resin_box = QComboBox()
        for resin in resins():
            self.resin_box.addItem(resin.name, resin.id)
            self.resin_box.setItemData(
                self.resin_box.count() - 1, f"{resin.note}\n\n" + "\n".join(resin.sources), Qt.ItemDataRole.ToolTipRole
            )
        self.resin_box.addItem("A resin I have tested…", "custom")
        self.resin_box.setCurrentIndex(max(self.resin_box.findData(session.guide_resin_id), 0))
        self.resin_box.currentIndexChanged.connect(
            lambda _i: (session.set_guide_choice("guide_resin_id", self.resin_box.currentData()), self._sync_strength())
        )
        form.addRow("Resin", self.resin_box)
        self.tested = QDoubleSpinBox()
        self.tested.setRange(1.0, 400.0)
        self.tested.setDecimals(0)
        self.tested.setSuffix(" MPa")
        self.tested.setKeyboardTracking(False)
        self.tested.setToolTip(
            "Bending strength of bars printed and cured on your printer, broken after the sterilisation chosen."
        )
        self.tested.setValue(session.guide_resin_tested_mpa)
        self.tested.valueChanged.connect(lambda value: session.set_guide_setting("guide_resin_tested_mpa", value))
        form.addRow("Its tested strength", self.tested)
        self.sterilisation_box = QComboBox()
        for key, label in STERILISATIONS.items():
            self.sterilisation_box.addItem(label, key)
        self.sterilisation_box.setCurrentIndex(max(self.sterilisation_box.findData(session.guide_sterilisation), 0))
        self.sterilisation_box.currentIndexChanged.connect(
            lambda _i: (session.set_guide_choice("guide_sterilisation", self.sterilisation_box.currentData()),
                        self._sync_strength())
        )
        form.addRow("Sterilised by", self.sterilisation_box)
        self.strength_note = _hint("")
        form.addRow(self.strength_note)
        self._sync_strength()
        return box

    def _sync_strength(self) -> None:
        session = self.session
        self.tested.setEnabled(session.guide_resin_id == "custom")
        resin = session.guide_resin()
        line = f"Trusted with {resin.strength_basis(session.guide_sterilisation)}."
        if not resin.medical:
            line += " Not cleared for medical use: bench trials only."
        self.strength_note.setText(line)

    def refresh(self) -> None:
        session = self.session
        ready = {
            "print-kit": session.mandible is not None and session.surface is not None,
            "mandible": session.mandible is not None and session.surface is not None,
            "jaw": session.reconstruction is not None,
            "segment": session.reconstruction is not None,
            "fragment": bool(session.planes) and session.surface is not None,
            "plate": session.plate_mesh() is not None,
            "guide": session.bent_plate is not None,
            "bends": session.plate_plan is not None,
            "steps": bool(session.steps),
            "resection": session.report is not None,
            "jaw-guide": bool(session.planes) and session.frames is not None,
            "fibula-guide": session.fibula.plan is not None,
            "fibula-pieces": session.fibula.plan is not None,
        }
        for key, button in self.buttons.items():
            button.setEnabled(ready[key])
        self.jaw_make.setEnabled(ready["jaw-guide"])
        self.jaw_cut.setEnabled(session.jaw_guide.blade_id == "custom")
        head = session.guide_head or session.bending_kit.head
        three_point = head.kind == "three_point"
        for name, spin in self.head_spins.items():
            spin.blockSignals(True)
            spin.setValue(float(getattr(head, name)))
            spin.blockSignals(False)
            spin.setEnabled(three_point)
        if three_point:
            self.head_source.setText(f"These figures: {head.source or 'as the maker gives them'}.")
        else:
            self.head_source.setText(f"{session.bending_kit.name} has no head to measure.")
