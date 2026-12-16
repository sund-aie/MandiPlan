"""The fibula graft step: the leg's CT, the harvest, the pieces and their cuts."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..geometry.fibula_plan import MAX_PIECES
from ..geometry.leg_vessels import PERFORATOR_SPREAD_MM
from ..instruments import blades, drills_for
from .theme import set_role


def _spin(lo: float, hi: float, step: float, suffix: str, value: float, decimals: int = 0) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(lo, hi)
    box.setSingleStep(step)
    box.setDecimals(decimals)
    box.setSuffix(suffix)
    box.setValue(value)
    box.setKeyboardTracking(False)
    return box


def _say(label: QLabel, text: str, role: str) -> None:
    label.setText(text)
    label.setVisible(bool(text))
    set_role(label, role)


class FibulaPanel(QWidget):
    """Plan a fibula graft for the resected jaw, from a CT of the legs."""

    leg_requested = pyqtSignal()

    COLUMNS = ("Piece", "Length", "Lower end, up from the ankle tip", "Ends lean", "Joint to next")

    def __init__(self, session, parent=None):
        super().__init__(parent)
        self.session = session
        graft = session.fibula
        self.graft = graft

        self.open_button = QPushButton("Open the leg CT…")
        self.open_button.setProperty("primary", True)
        self.open_button.setToolTip(
            "A CT (or CT angiogram) of the lower legs, its own DICOM folder. Each fibula in it "
            "is found by itself; nothing of the leg is moved into the jaw's scan."
        )
        self.scan_info = QLabel("")
        self.scan_info.setWordWrap(True)

        self.leg_box = QComboBox()
        self.threshold = _spin(-500.0, 3000.0, 10.0, " HU", graft.threshold)
        self.threshold.setToolTip("Bone in the leg's CT: cortex is far above it, muscle below.")
        self.contrast = _spin(0.0, 1000.0, 10.0, " HU", graft.contrast_hu)
        self.contrast.setToolTip(
            "The leg's arteries are followed where contrast makes them brighter than this: by "
            "default 150 HU, the level an angiogram's bolus is triggered at. In a plain CT blood is "
            "no brighter than muscle, and no artery can be seen."
        )
        self.distal_keep = _spin(30.0, 150.0, 5.0, " mm", graft.distal_keep_mm)
        self.distal_keep.setToolTip(
            "Fibula left above the lateral malleolus for the ankle: Materialise keeps the graft "
            "70 mm from its tip, KLS Martin 80; the surgical atlases say 50 to 60."
        )
        self.proximal_keep = _spin(30.0, 150.0, 5.0, " mm", graft.proximal_keep_mm)
        self.proximal_keep.setToolTip(
            "Fibula left below the head, for the knee and the common peroneal nerve, which crosses "
            "the neck 2 to 4.5 cm below the head's tip; CT does not show it. Bone above the graft "
            "is freed to lengthen the vessels anyway."
        )

        self.count_box = QComboBox()
        self.count_box.addItem("Automatic", 0)
        for count in range(1, MAX_PIECES + 2):
            self.count_box.addItem(str(count), count)
        self.min_piece = _spin(10.0, 60.0, 1.0, " mm", graft.min_piece_mm)
        self.min_piece.setToolTip(
            "No piece shorter: under 2 cm a piece more often has no periosteal vessel of its own."
        )
        self.raise_mm = _spin(0.0, 25.0, 1.0, " mm", graft.raise_mm)
        self.raise_mm.setToolTip(
            "0: the fibula's lower edge on the jaw's lower border. Raised, it sits nearer the "
            "teeth for implants; up to about 10 mm above the border hardly shows."
        )
        self.pedicle_box = QComboBox()
        self.roll = QSpinBox()
        self.roll.setRange(-180, 180)
        self.roll.setSingleStep(15)
        self.roll.setSuffix("°")
        self.roll.setKeyboardTracking(False)
        self.roll.setToolTip(
            "Turns the fibula about its own line. At 0° its lateral side faces out of the jaw; "
            "the pieces keep the same turn, so each joint is a plain wedge."
        )
        self.face_box = QComboBox()
        self.face_box.addItem("Lateral face", "lateral")
        self.face_box.addItem("Anterior face", "anterior")
        self.face_box.setToolTip(
            "The face of the fibula the cutting guide sits on. Each wedge narrows towards the "
            "side of the fibula that faces out of the jaw, its lateral side unless it is turned; "
            "a guide on that face needs its cuts further apart, so the graft takes more fibula."
        )
        self.kind_box = QComboBox()
        self.kind_box.addItem("One guide: every cut in the leg", "in_situ")
        self.kind_box.addItem("Harvest guide, then a cage", "harvest")
        self.kind_box.setToolTip(
            "One guide makes every cut with the fibula still in the leg. Or a harvest guide makes "
            "only the graft's two end cuts and drills the plate's holes; the graft, lifted out, is "
            "pinned in a cage through those holes and its wedges are cut there, on the table."
        )
        self.blade_box = QComboBox()
        for blade in blades():
            self.blade_box.addItem(blade.label, blade.id)
            self.blade_box.setItemData(self.blade_box.count() - 1, blade.basis(), Qt.ItemDataRole.ToolTipRole)
        self.blade_box.addItem("A blade I have measured…", "custom")
        self.blade_box.setToolTip(
            "The saw blade the slots are sized to: its cut, the set of its teeth included, and play "
            "each side. Makers' figures from the FDA's device database and their own documents."
        )
        self.custom_cut = _spin(0.2, 1.5, 0.01, " mm", graft.custom_cut_mm, 2)
        self.custom_cut.setToolTip("The width the blade cuts, teeth and all: measure a cut in a test block.")
        self.slot_play = _spin(0.0, 0.5, 0.05, " mm", graft.slot_play_mm, 2)
        self.slot_play.setToolTip(
            "Room each side of the blade's cut. 0.2 mm makes DePuy Synthes' 1.0 mm slot for a 0.6 mm "
            "blade. A printed slot can come out a tenth or two narrower or wider: print the slot "
            "test, try the blade in it, and set this from it."
        )
        self.drill_holes = QCheckBox("Drill the bent plate's holes through it")
        self.drill_holes.setChecked(graft.drill_plate_holes)
        self.drill_holes.setToolTip(
            "Sleeves coaxial with the bent plate's holes, so the holes are drilled in the graft before "
            "it is cut and the plate goes on by them. Needs the plate bent in step 4."
        )
        self.screw_box = QComboBox()
        self.screw_box.setToolTip("The plate's screws, and the drill for them, as the plate's maker lists them.")
        self.guide_button = QPushButton("Make the cutting guide")
        self.guide_button.setToolTip(
            "Builds the guide at printing resolution and follows its use on the bone: seated, "
            "lifted off, a blade run down every slot, every screw driven. Takes a few seconds."
        )
        self.guide_report = QLabel("")
        self.guide_report.setWordWrap(True)
        self.plate_on_graft = QCheckBox("Bend the plate to the graft's pieces")
        self.plate_on_graft.setChecked(session.plate_on_graft)
        self.plate_on_graft.setToolTip(
            "On: once the graft is planned, the plate is placed and bent on the kept jaw and the "
            "fibula's pieces where the plan sets them, the bone it is screwed to. Off: on the "
            "mirrored jaw, which the pieces only approximate."
        )
        self.leg_view = QPushButton("Show the leg")
        self.leg_view.setCheckable(True)
        self.leg_view.setToolTip("The fibula as it lies in the leg, with the cuts and the pieces.")

        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        self.vessels = QLabel("")
        self.vessels.setWordWrap(True)
        self.arteries_text = QLabel("")
        self.arteries_text.setWordWrap(True)
        self.arteries_warnings = QLabel("")
        self.arteries_warnings.setWordWrap(True)
        self.runoff = QCheckBox("The radiologist has confirmed this leg's runoff")
        self.runoff.setToolTip(
            "That the anterior and posterior tibial arteries run on to the foot, so the peroneal "
            "can be taken with the fibula. The app follows the arteries as a guide; it does not "
            "decide this. Written into the exported tables."
        )
        self.perforator_at = _spin(0.0, 450.0, 5.0, " mm below the head", 150.0)
        self.perforator_at.setToolTip(
            "A skin perforator, where the radiologist reports it leaving the septum behind the "
            "fibula: mm below the tip of the fibula's head (the head as found in this CT)."
        )
        self.perforator_spread = _spin(1.0, 30.0, 1.0, " mm", PERFORATOR_SPREAD_MM)
        self.perforator_spread.setPrefix("± ")
        self.perforator_spread.setToolTip(
            "How far it may be off: CT angiography puts perforators 3 mm (the median) to 9 mm "
            "(the mean) from where they are found at surgery. A cut this close to one is warned of."
        )
        self.add_perforator_button = QPushButton("Add perforator")
        self.perforator_list = QListWidget()
        self.perforator_list.setMaximumHeight(72)
        self.remove_perforator_button = QPushButton("Remove the perforator chosen")
        perforator_row = QHBoxLayout()
        perforator_row.setContentsMargins(0, 0, 0, 0)
        perforator_row.addWidget(self.perforator_at, 2)
        perforator_row.addWidget(self.perforator_spread, 1)
        perforator_row.addWidget(self.add_perforator_button, 1)
        self.perforator_entry = QWidget()
        self.perforator_entry.setLayout(perforator_row)
        self.warnings = QLabel("")
        self.warnings.setWordWrap(True)
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)

        form = QFormLayout()
        form.addRow("Leg", self.leg_box)
        form.addRow("Bone from", self.threshold)
        form.addRow("Arteries from", self.contrast)
        form.addRow("Keep at the ankle", self.distal_keep)
        form.addRow("Keep at the knee", self.proximal_keep)
        form.addRow("Pieces", self.count_box)
        form.addRow("Shortest piece", self.min_piece)
        form.addRow("Above the lower border", self.raise_mm)
        form.addRow("Vessels leave from", self.pedicle_box)
        form.addRow("Turn about its line", self.roll)
        form.addRow("Guide sits on", self.face_box)
        form.addRow("Guide", self.kind_box)
        form.addRow("Saw blade", self.blade_box)
        form.addRow("Measured cut", self.custom_cut)
        form.addRow("Play each side", self.slot_play)
        form.addRow("", self.drill_holes)
        form.addRow("Plate's screws", self.screw_box)
        self.settings = QWidget()
        self.settings.setLayout(form)

        layout = QVBoxLayout(self)
        layout.addWidget(self.open_button)
        layout.addWidget(self.scan_info)
        layout.addWidget(self.settings)
        layout.addWidget(self.summary)
        layout.addWidget(self.vessels)
        layout.addWidget(self.warnings)
        layout.addWidget(self.arteries_text)
        layout.addWidget(self.arteries_warnings)
        layout.addWidget(self.runoff)
        layout.addWidget(self.perforator_entry)
        layout.addWidget(self.perforator_list)
        layout.addWidget(self.remove_perforator_button)
        layout.addWidget(self.table)
        layout.addWidget(self.plate_on_graft)
        layout.addWidget(self.guide_button)
        layout.addWidget(self.guide_report)
        layout.addWidget(self.leg_view)
        layout.addStretch(1)

        self.open_button.clicked.connect(self.leg_requested)
        self.leg_box.activated.connect(lambda _i: graft.choose_side(self.leg_box.currentData()))
        self.threshold.valueChanged.connect(graft.set_threshold)
        self.contrast.valueChanged.connect(graft.set_contrast)
        self.runoff.toggled.connect(graft.set_runoff_confirmed)
        self.add_perforator_button.clicked.connect(
            lambda: graft.add_perforator(self.perforator_at.value(), self.perforator_spread.value())
        )
        self.remove_perforator_button.clicked.connect(
            lambda: graft.remove_perforator(self.perforator_list.currentRow())
        )
        self.distal_keep.valueChanged.connect(lambda v: graft.set_setting("distal_keep_mm", v))
        self.proximal_keep.valueChanged.connect(lambda v: graft.set_setting("proximal_keep_mm", v))
        self.count_box.activated.connect(
            lambda _i: graft.set_setting("piece_count", self.count_box.currentData())
        )
        self.min_piece.valueChanged.connect(lambda v: graft.set_setting("min_piece_mm", v))
        self.raise_mm.valueChanged.connect(lambda v: graft.set_setting("raise_mm", v))
        self.pedicle_box.activated.connect(
            lambda _i: graft.set_setting("pedicle", self.pedicle_box.currentData())
        )
        self.roll.valueChanged.connect(lambda v: graft.set_setting("roll_deg", v))
        self.face_box.activated.connect(
            lambda _i: graft.set_setting("guide_face", self.face_box.currentData())
        )
        self.kind_box.activated.connect(lambda _i: graft.set_setting("guide_kind", self.kind_box.currentData()))
        self.blade_box.activated.connect(lambda _i: graft.set_setting("blade_id", self.blade_box.currentData()))
        self.custom_cut.valueChanged.connect(lambda v: graft.set_setting("custom_cut_mm", v))
        self.slot_play.valueChanged.connect(lambda v: graft.set_setting("slot_play_mm", v))
        self.drill_holes.toggled.connect(lambda on: graft.set_setting("drill_plate_holes", on))
        self.screw_box.activated.connect(lambda _i: graft.set_setting("screw_mm", self.screw_box.currentData()))
        session.plate_changed.connect(self.refresh)
        self.plate_on_graft.toggled.connect(session.set_plate_on_graft)
        self.guide_button.clicked.connect(self._make_guide)
        self.leg_view.toggled.connect(graft.set_leg_view)
        graft.changed.connect(self.refresh)
        graft.leg_view_changed.connect(self._refresh_leg_button)
        self.refresh()

    def _refresh_leg_button(self) -> None:
        self.leg_view.blockSignals(True)
        self.leg_view.setChecked(self.graft.leg_view)
        self.leg_view.blockSignals(False)

    def _fill_choices(self) -> None:
        graft = self.graft
        self.leg_box.blockSignals(True)
        self.leg_box.clear()
        for fibula in graft.fibulae:
            self.leg_box.addItem(f"{fibula.side.capitalize()} ({fibula.length_mm:.0f} mm)", fibula.side)
        index = self.leg_box.findData(graft.side)
        if index >= 0:
            self.leg_box.setCurrentIndex(index)
        self.leg_box.setEnabled(len(graft.fibulae) > 1)
        self.leg_box.blockSignals(False)
        first, second = graft.end_names()
        self.pedicle_box.blockSignals(True)
        self.pedicle_box.clear()
        self.pedicle_box.addItem("Automatic: the end towards the angle", "auto")
        self.pedicle_box.addItem(f"The {first}", "first")
        self.pedicle_box.addItem(f"The {second}", "second")
        index = self.pedicle_box.findData(graft.pedicle)
        self.pedicle_box.setCurrentIndex(max(index, 0))
        self.pedicle_box.blockSignals(False)
        self.count_box.blockSignals(True)
        self.count_box.setCurrentIndex(max(self.count_box.findData(graft.piece_count), 0))
        self.count_box.blockSignals(False)
        for box, value in ((self.face_box, graft.guide_face), (self.kind_box, graft.guide_kind),
                           (self.blade_box, graft.blade_id)):
            box.blockSignals(True)
            box.setCurrentIndex(max(box.findData(value), 0))
            box.blockSignals(False)
        self.custom_cut.setEnabled(graft.blade_id == "custom")
        self.drill_holes.blockSignals(True)
        self.drill_holes.setChecked(graft.drill_plate_holes)
        self.drill_holes.blockSignals(False)
        self._fill_screws()

    def _fill_screws(self) -> None:
        graft = self.graft
        asset = self.session.plate_asset
        own = asset.screw_diameter_mm if asset is not None else 0.0
        self.screw_box.blockSignals(True)
        self.screw_box.clear()
        sizes = drills_for(asset.brand) if asset is not None else []
        self.screw_box.addItem(
            f"The plate's own: {own:.1f} mm" if own else "The plate's own: not known", 0.0
        )
        if asset is not None and asset.screw_basis:
            self.screw_box.setItemData(0, asset.screw_basis, Qt.ItemDataRole.ToolTipRole)
        for size in sizes:
            self.screw_box.addItem(size.label, size.screw_mm)
            self.screw_box.setItemData(
                self.screw_box.count() - 1, f"{size.note} {' '.join(size.sources)}".strip(), Qt.ItemDataRole.ToolTipRole
            )
        index = self.screw_box.findData(graft.screw_mm) if graft.screw_mm else 0
        self.screw_box.setCurrentIndex(max(index, 0))
        self.screw_box.setEnabled(graft.drill_plate_holes)
        self.screw_box.blockSignals(False)

    def refresh(self) -> None:
        graft = self.graft
        self._fill_choices()
        self._refresh_leg_button()
        self.settings.setEnabled(graft.scan is not None)
        self.leg_view.setEnabled(graft.surface is not None)
        if graft.scan is None:
            _say(self.scan_info, "Open a CT of the lower legs to plan a fibula graft for the "
                 "resected jaw. It is optional: without one, plan the plate on the rebuilt jaw.", "empty")
        else:
            spacing = graft.scan.spacing
            found = ", ".join(f"{f.side} {f.length_mm:.0f} mm" for f in graft.fibulae) or "none"
            _say(
                self.scan_info,
                f"Leg CT at {spacing[0]:.2f} × {spacing[1]:.2f} × {spacing[2]:.2f} mm. "
                f"Fibulae found: {found} (from the tip of each, as far as it is bone at "
                f"{graft.threshold:.0f} HU).",
                "hint",
            )
        self._refresh_arteries()
        plan = graft.plan
        self.guide_button.setEnabled(plan is not None)
        self._refresh_guide_report()
        if plan is None:
            _say(self.summary, graft.problem if graft.scan is not None else "", "warning" if graft.problem else "hint")
            _say(self.vessels, "", "hint")
            _say(self.warnings, "", "warning")
            self.table.setRowCount(0)
            return
        fibula = graft.fibula
        taken = plan.harvest_length_mm
        many = len(plan.pieces) != 1
        _say(
            self.summary,
            f"{len(plan.pieces)} piece{'s' if many else ''} along "
            f"{graft.course.length_mm:.0f} mm of jaw, keeping within {plan.deviation_mm:.1f} mm of "
            f"the rebuilt shape. {'They take' if many else 'It takes'} {taken:.0f} mm of the "
            f"{fibula.side} fibula, from {plan.harvest_mm[0]:.0f} to {plan.harvest_mm[1]:.0f} mm "
            f"above the ankle tip; {plan.above_graft_mm:.0f} mm more is free above "
            f"{'them' if many else 'it'} for the vessels."
            + (
                f" With the guide on the {graft.other_face[0]} face they would take "
                f"{graft.other_face[1]:.0f} mm."
                if graft.other_face is not None and len(plan.pieces) > 1
                else ""
            ),
            "hint",
        )
        if graft.vessels is not None:
            up, out = graft.vessels
            height = "low" if up < -0.35 else "high" if up > 0.35 else "half-way up"
            side = "inner" if out < -0.35 else "outer" if out > 0.35 else "lower or upper"
            followed = graft.peroneal is not None
            _say(
                self.vessels,
                (
                    "The peroneal artery, as followed in the angiogram, lies "
                    if followed
                    else "The peroneal vessels run down the back of the fibula: in the jaw they lie "
                )
                + f"{height}{' in the jaw' if followed else ''}, on its {side} side. Turn the fibula "
                "or take the other leg to move them.",
                "hint",
            )
        _say(self.warnings, "\n".join(plan.warnings), "warning")
        self.table.setRowCount(len(plan.pieces))
        for row, piece in enumerate(plan.pieces):
            joint = plan.joint_angles_deg[row] if row < len(plan.joint_angles_deg) else None
            cells = (
                str(piece.number),
                f"{piece.length_mm:.1f} mm",
                f"{piece.s_distal:.0f} mm",
                f"{piece.distal_face.lean_deg:.0f}° / {piece.proximal_face.lean_deg:.0f}°",
                f"{joint:.0f}°" if joint is not None else "",
            )
            for column, text in enumerate(cells):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(row, column, item)
        self.table.resizeColumnsToContents()

    def _refresh_arteries(self) -> None:
        """The leg's arteries as its CT shows them, and the perforators entered."""
        graft = self.graft
        has_leg = graft.fibula is not None
        for widget in (self.runoff, self.perforator_entry, self.perforator_list, self.remove_perforator_button):
            widget.setEnabled(has_leg)
        self.runoff.blockSignals(True)
        self.runoff.setChecked(has_leg and graft.side in graft.runoff_confirmed)
        self.runoff.blockSignals(False)
        self.perforator_list.clear()
        if not has_leg:
            _say(self.arteries_text, "", "hint")
            _say(self.arteries_warnings, "", "warning")
            return
        for n, perforator in enumerate(graft.side_perforators, 1):
            self.perforator_list.addItem(
                f"{n}: {perforator.below_head_mm:.0f} mm below the head, ± {perforator.spread_mm:.0f} mm"
            )
        lines, warnings = graft.vessel_report()
        if graft.arteries is not None and graft.arteries.arteries:
            lines.append(
                "In the leg's view: the peroneal artery red, the anterior tibial orange, the "
                "posterior tibial purple; perforators blue."
            )
        _say(self.arteries_text, "\n".join(lines), "hint")
        _say(self.arteries_warnings, "\n".join(warnings), "warning")

    def _make_guide(self) -> None:
        self.graft.make_guide()

    def _refresh_guide_report(self) -> None:
        graft = self.graft
        if graft.plan is None:
            _say(self.guide_report, "", "hint")
            return
        blade = graft.blade_lean_lines()
        screws = self._screw_line()
        if not graft.guide_parts:
            text = (
                "The cutting guide is made for the plan as it stands; change the plan, the blade "
                "or the plate and it is made again."
            )
            _say(self.guide_report, "\n".join([text, *blade, *screws]), "hint")
            return
        lines = []
        for part in graft.guide_parts:
            check = part.check
            head = f"Followed in use, the {part.name} works:" if check.ok else (
                f"Followed in use, the {part.name} has a fault:"
            )
            lines.extend([head, *check.lines(), ""])
        for hole, reason in graft.refused_drills:
            lines.append(f"Plate hole {hole} is on the graft but not drilled: it {reason}.")
        lines.extend([*blade, *screws])
        _say(self.guide_report, "\n".join(lines).strip(), "hint" if graft.guide_ok else "warning")

    def _screw_line(self) -> list[str]:
        graft = self.graft
        if not graft.drill_plate_holes:
            return ["The plate's holes are not drilled through it."]
        screw, drill = graft.plate_screws()
        if self.session.bent_plate is None:
            return ["Bend the plate (step 4) to drill its holes through the guide."]
        if drill is None:
            return [f"No drill is listed for {screw:.1f} mm screws in this plate's system."]
        how = "" if drill.stated else ", read from the drills its maker lists for that size"
        return [f"The plate's holes are drilled {drill.drill_mm:.1f} mm, for {screw:.1f} mm screws{how}."]
