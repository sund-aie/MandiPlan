"""The MandiPlan main window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import QEventLoop, QSize, Qt
from PyQt6.QtGui import QAction, QActionGroup, QColor
from PyQt6.QtWidgets import (
    QApplication,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTabWidget,
    QToolBox,
    QVBoxLayout,
    QWidget,
)

from ..constants import APP_NAME, DISCLAIMER
from ..dicom_io import DicomLoadError
from ..exporting import (
    write_bend_csv,
    write_plate_stl,
    write_plan_summary_csv,
    write_steps_csv,
    write_surface_stl,
    write_bending_guide,
    write_fibula_guide,
    write_jaw_guide,
    write_fibula_pieces,
)
from ..geometry import cpr
from ..geometry.cpr import cross_section_world_point
from ..geometry.measure import angle_deg, distance_mm, format_mm
from .fibula_panel import FibulaPanel
from .image_view import ImageView, Overlay
from .modes import Mode
from .panels import (
    ArchPanel,
    ExportPanel,
    PlatePanel,
    ReconstructionPanel,
    ResectionPanel,
    VolumePanel,
)
from .icons import icon
from .session import Session
from .theme import set_role
from .view3d import View3D
from ..workflow import workflow_status

SEED_COLOUR = QColor(90, 220, 150)
CURVE_COLOUR = QColor(60, 190, 130)
MEASURE_COLOUR = QColor(255, 225, 80)
CUT_COLOUR = QColor(230, 90, 90)
CURSOR_COLOUR = QColor(120, 170, 255)
#: Half the length of a cut's line on the panoramic, mm: a body's height.
CUT_LINE_HALF_MM = 25.0

AXIS_LABELS = {
    "axial": ("x — patient left (mm)", "y — posterior (mm)"),
    "coronal": ("x — patient left (mm)", "z — superior (mm)"),
    "sagittal": ("y — posterior (mm)", "z — superior (mm)"),
}


class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(APP_NAME)
        self._size_to_screen()

        self.session = Session(self)
        self.mode = Mode.NAVIGATE
        self._measure_points: dict[str, list[tuple[float, float]]] = {}
        self._last_measurement = ""

        self._build_views()
        self._build_docks()
        self._build_actions()
        self._build_status_bar()
        self._connect_session()
        self.set_mode(Mode.NAVIGATE)

    def _size_to_screen(self) -> None:
        """Open at a usable size that still fits the display.

        A hard-coded 1500 x 950 is larger than the usable area of a 13-inch
        laptop, which leaves the window hanging off the screen.
        """
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1280, 860)
            return
        available = screen.availableGeometry()
        self.resize(
            min(1500, int(available.width() * 0.95)),
            min(950, int(available.height() * 0.95)),
        )
        self.move(available.center() - self.rect().center())

    # -- construction ------------------------------------------------------

    def _build_views(self) -> None:
        self.tabs = QTabWidget()
        self.view3d = View3D(self.session)
        self.tabs.addTab(self.view3d, "3-D bone")

        self.slice_views: dict[str, ImageView] = {}
        self.slice_sliders: dict[str, QSlider] = {}
        self.slice_labels: dict[str, QLabel] = {}
        slices = QWidget()
        grid = QGridLayout(slices)
        for column, name in enumerate(("axial", "coronal", "sagittal")):
            view = ImageView()
            view.title = name.capitalize()
            slider = QSlider(Qt.Orientation.Horizontal)
            label = QLabel("—")
            set_role(label, "hint")
            grid.addWidget(view, 0, column)
            grid.addWidget(slider, 1, column)
            grid.addWidget(label, 2, column)
            self.slice_views[name] = view
            self.slice_sliders[name] = slider
            self.slice_labels[name] = label
            view.picked.connect(lambda x, y, n=name: self._on_slice_pick(n, x, y))
            slider.valueChanged.connect(lambda _v, n=name: self.refresh_slices())
        self.tabs.addTab(slices, "Slices")

        self.panoramic_view = ImageView()
        self.panoramic_view.title = "Panoramic reformat"
        self.cross_view = ImageView()
        self.cross_view.title = "Buccolingual cross-section"
        self.s_slider = QSlider(Qt.Orientation.Horizontal)
        self.s_spin = QDoubleSpinBox()
        self.s_spin.setSuffix(" mm along curve")
        self.s_spin.setDecimals(1)
        self.s_spin.setSingleStep(1.0)

        cpr_tab = QWidget()
        cpr_layout = QVBoxLayout(cpr_tab)
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self.panoramic_view)
        splitter.addWidget(self.cross_view)
        splitter.setSizes([500, 380])
        cpr_layout.addWidget(splitter, 1)
        row = QHBoxLayout()
        row.addWidget(QLabel("Cross-section at"))
        row.addWidget(self.s_spin)
        row.addWidget(self.s_slider, 1)
        cpr_layout.addLayout(row)
        cpr_layout.addWidget(
            QLabel(
                "← / → step the cross-section along the curve (Shift for 5 mm steps)."
            )
        )
        self.tabs.addTab(cpr_tab, "Panoramic (CPR)")

        self.panoramic_view.picked.connect(
            lambda x, y: self._on_reformat_pick("panoramic", x, y)
        )
        self.cross_view.picked.connect(
            lambda x, y: self._on_reformat_pick("cross", x, y)
        )
        self.s_slider.valueChanged.connect(
            lambda v: self._set_cross_section(v / 10.0)
        )
        self.s_spin.valueChanged.connect(self._set_cross_section)
        self.setCentralWidget(self.tabs)

    def _build_docks(self) -> None:
        # The steps, in order, one page each. The page headers are the only
        # navigation and carry each step's tick; there is no second step bar.
        self.toolbox = QToolBox()
        self.volume_panel = VolumePanel(self.session)
        self.arch_panel = ArchPanel(self.session)
        self.resection_panel = ResectionPanel(self.session)
        self.reconstruction_panel = ReconstructionPanel(self.session)
        self.plate_panel = PlatePanel(self.session)
        self.fibula_panel = FibulaPanel(self.session)
        self.export_panel = ExportPanel(self.session)
        for panel in (
            self.volume_panel,
            self.arch_panel,
            self.resection_panel,
            self.reconstruction_panel,
            self.plate_panel,
            self.fibula_panel,
            self.export_panel,
        ):
            # Scrolled, so a long page never widens the dock under the view.
            page = QScrollArea()
            page.setWidget(panel)
            page.setWidgetResizable(True)
            page.setFrameShape(QFrame.Shape.NoFrame)
            page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.toolbox.addItem(page, "")
        self.export_panel.export_requested.connect(self.export_item)
        self._refresh_step_titles()
        for signal in (
            self.session.volume_changed,
            self.session.surface_changed,
            self.session.arch_changed,
            self.session.resection_changed,
            self.session.reconstruction_changed,
            self.session.plate_changed,
            self.session.mandible_changed,
            self.session.fibula.changed,
        ):
            signal.connect(self._refresh_step_titles)

        self.planning_dock = QDockWidget("Planning", self)
        self.planning_dock.setWidget(self.toolbox)
        self.planning_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.planning_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )
        # Width-limited and resizeable: the viewport is the subject of the
        # window, so the inspector may never grow to dominate it.
        self.planning_dock.setMinimumWidth(340)
        self.planning_dock.setMaximumWidth(560)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.planning_dock)

        self.toolbox.currentChanged.connect(self._leave_step_tool)
        self.toolbox.currentChanged.connect(self._open_plate_step)
        self.volume_panel.load_requested.connect(self.open_dicom_folder)
        self.fibula_panel.leg_requested.connect(self.open_leg_folder)
        for panel in (
            self.arch_panel, self.resection_panel, self.plate_panel, self.reconstruction_panel
        ):
            panel.mode_requested.connect(self.set_mode)
        self.plate_panel.overlays_changed.connect(self.view3d.set_plate_overlays)

    def _refresh_step_titles(self) -> None:
        """Number, name and a tick for each finished step; the step's state
        in full as its tooltip."""
        for status in workflow_status(self.session):
            mark = "  \u2713" if status.done and not status.skipped else ""
            self.toolbox.setItemText(status.index, f"{status.index + 1} · {status.title}{mark}")
            self.toolbox.setItemToolTip(status.index, status.summary)

    def _build_actions(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_action = QAction("&Open DICOM folder…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_dicom_folder)
        file_menu.addAction(open_action)
        sample_action = QAction("Open sample scan", self)
        sample_action.setToolTip("A public head CBCT bundled with MandiPlan, to try the workflow")
        sample_action.triggered.connect(self.open_sample_scan)
        file_menu.addAction(sample_action)
        file_menu.addSeparator()
        for text, slot in (
            ("Export plate bend table (CSV)…", self.export_bend_csv),
            ("Export bent plate (STL)…", self.export_plate_stl),
            ("Export bending guide (STL + table)…", self.export_bending_guide),
            ("Export bench steps (CSV)…", self.export_steps_csv),
            ("Prepare mandible print kit…", self.export_print_kit),
            ("Export mandible (STL)…", self.export_mandible_stl),
            ("Export reconstructed jaw (STL)…", self.export_graft_stl),
            ("Export mirrored segment only (STL)…", self.export_mirrored_segment_stl),
            ("Export resection summary (CSV)…", self.export_resection_csv),
            ("Export resected fragment (STL)…", self.export_fragment_stl),
        ):
            action = QAction(text, self)
            action.triggered.connect(slot)
            file_menu.addAction(action)
        file_menu.addSeparator()
        quit_action = QAction("&Quit", self)
        quit_action.setShortcut("Ctrl+Q")
        quit_action.triggered.connect(self.close)
        file_menu.addAction(quit_action)

        edit_menu = self.menuBar().addMenu("&Edit")
        undo_action = QAction("&Undo", self)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.triggered.connect(self.session.undo)
        edit_menu.addAction(undo_action)

        self._build_toolbar()

        help_menu = self.menuBar().addMenu("&Help")
        guide_action = QAction("Quick guide", self)
        guide_action.setShortcut("F1")
        guide_action.triggered.connect(self.show_guide)
        help_menu.addAction(guide_action)
        about = QAction("About MandiPlan", self)
        about.triggered.connect(self.show_about)
        help_menu.addAction(about)

    def _build_toolbar(self) -> None:
        """Compact command bar: identity, workflow tools, then view controls.

        Only primary workflow actions live here. Everything secondary belongs
        in the inspector, so the bar stays scannable at a glance.
        """
        toolbar = self.addToolBar("Workspace")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        toolbar.setIconSize(QSize(18, 18))

        wordmark = QLabel(APP_NAME)
        set_role(wordmark, "wordmark")
        toolbar.addWidget(wordmark)
        toolbar.addSeparator()

        # -- tools, mutually exclusive -------------------------------------
        # Every tool is in the Tools menu with its key. The toolbar carries
        # only the ones used in every step; a step's own tool is the button
        # in its panel, so it is not offered twice.
        self.mode_actions: dict[Mode, QAction] = {}
        group = QActionGroup(self)
        group.setExclusive(True)
        tools_menu = self.menuBar().addMenu("&Tools")
        mode_icons = {
            Mode.NAVIGATE: ("navigate", "1"),
            Mode.ARCH: ("arch", "2"),
            Mode.PLATE: ("plate", "3"),
            Mode.LANDMARK: ("landmark", "4"),
            Mode.MEASURE: ("measure", "5"),
            Mode.ANGLE: ("angle", "6"),
            Mode.SCULPT: ("sculpt", "7"),
        }
        for mode in Mode:
            glyph, key = mode_icons[mode]
            action = QAction(icon(glyph), mode.value, self)
            action.setCheckable(True)
            action.setShortcut(key)
            action.setToolTip(f"{mode.value} ({key}) — {mode.hint}")
            action.triggered.connect(lambda _c, m=mode: self.set_mode(m))
            group.addAction(action)
            tools_menu.addAction(action)
            if mode in (Mode.NAVIGATE, Mode.MEASURE, Mode.ANGLE):
                toolbar.addAction(action)
            self.mode_actions[mode] = action

        tools_menu.addSeparator()
        add_plane = QAction(icon("resection"), "Add cut", self)
        add_plane.setShortcut("Ctrl+Shift+A")
        add_plane.setToolTip("Add a resection cutting plane (Ctrl+Shift+A)")
        add_plane.triggered.connect(self.add_cut_plane)
        tools_menu.addAction(add_plane)
        self.resection_panel.add_plane.clicked.connect(self.add_cut_plane)

        # -- right-hand group: history, view, help, panel -------------------
        spacer = QWidget()
        spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        spacer.setStyleSheet("background: transparent;")
        toolbar.addWidget(spacer)

        for label, direction, key in (
            ("Front", "anterior", "Ctrl+1"),
            ("Left", "left", "Ctrl+2"),
            ("Right", "right", "Ctrl+3"),
            ("Top", "superior", "Ctrl+4"),
        ):
            action = QAction(label, self)
            action.setShortcut(key)
            action.setToolTip(f"Look from the {label.lower()} ({key})")
            action.triggered.connect(
                lambda _c, d=direction: self.view3d.set_view_direction(d)
            )
            toolbar.addAction(action)

        toolbar.addSeparator()
        self.undo_action_tb = QAction(icon("undo"), "", self)
        self.undo_action_tb.setToolTip("Undo the last planning step (Ctrl+Z)")
        self.undo_action_tb.triggered.connect(self.session.undo)
        toolbar.addAction(self.undo_action_tb)

        fit_action = QAction(icon("fit"), "", self)
        fit_action.setShortcut("Ctrl+0")
        fit_action.setToolTip("Fit the whole model in the view (Ctrl+0)")
        fit_action.triggered.connect(self.view3d.reset_camera)
        toolbar.addAction(fit_action)

        help_action = QAction(icon("help"), "", self)
        help_action.setToolTip("Quick guide (F1)")
        help_action.triggered.connect(self.show_guide)
        toolbar.addAction(help_action)

        self.panel_action = QAction(icon("panel"), "", self)
        self.panel_action.setCheckable(True)
        self.panel_action.setChecked(True)
        self.panel_action.setShortcut("Ctrl+B")
        self.panel_action.setToolTip(
            "Hide the inspector and give the whole window to the 3-D view (Ctrl+B)"
        )
        self.panel_action.toggled.connect(self.planning_dock.setVisible)
        self.planning_dock.visibilityChanged.connect(self.panel_action.setChecked)
        toolbar.addAction(self.panel_action)

    def _build_status_bar(self) -> None:
        self.hint_label = QLabel("")
        self.measure_label = QLabel("")
        set_role(self.measure_label, "value")
        bar = self.statusBar()
        # The hint shares its slot with transient messages, which is fine; the
        # measurement is permanent, because Qt hides normal status-bar widgets
        # for as long as a message is showing.
        bar.addWidget(self.hint_label, 1)
        bar.addPermanentWidget(self.measure_label)
        bar.setSizeGripEnabled(False)

    def _connect_session(self) -> None:
        session = self.session
        # Ranges first, then the slices: drawn the other way round, a new scan
        # is first shown at the old scan's slice positions.
        session.volume_changed.connect(self._reset_slice_sliders)
        session.arch_changed.connect(self.refresh_slices)
        session.arch_laid.connect(self._show_axial_level)
        session.reformat_changed.connect(self.refresh_reformats)
        session.resection_changed.connect(self.refresh_reformats)
        session.message.connect(self.show_message)
        session.busy.connect(self.set_busy)
        self.view3d.surface_picked.connect(self._on_surface_pick)
        self.view3d.plane_translated.connect(self._on_plane_translated)

    def start(self) -> None:
        self.view3d.start()

    def closeEvent(self, event):  # noqa: N802
        self.view3d.shutdown()
        super().closeEvent(event)

    # -- modes and messages ------------------------------------------------

    def set_mode(self, mode: Mode) -> None:
        if getattr(self, "_setting_mode", False):
            return
        self._setting_mode = True
        try:
            self.mode = mode
            self.view3d.set_mode(mode)
            self._measure_points.clear()
            self.mode_actions[mode].setChecked(True)
            # Un-checking a panel's toggle button would otherwise bounce back
            # into set_mode and reset the mode that was just chosen.
            for button, owner in (
                (self.arch_panel.place_button, Mode.ARCH),
                (self.plate_panel.draw_button, Mode.PLATE),
                (self.resection_panel.landmark_button, Mode.LANDMARK),
                (self.reconstruction_panel.sculpt_button, Mode.SCULPT),
            ):
                button.blockSignals(True)
                button.setChecked(mode == owner)
                button.blockSignals(False)
            self.hint_label.setText(f"{mode.value}: {mode.hint}")
            # Each tool works in one view: show it.
            if mode == Mode.ARCH:
                self.tabs.setCurrentIndex(1)
            elif mode in (Mode.PLATE, Mode.LANDMARK, Mode.SCULPT):
                self.tabs.setCurrentIndex(0)
        finally:
            self._setting_mode = False

    #: The step each step-specific tool belongs to.
    STEP_OF_MODE = {Mode.ARCH: 1, Mode.LANDMARK: 2, Mode.SCULPT: 3, Mode.PLATE: 4}

    def _open_plate_step(self, index: int) -> None:
        """Arriving at the plate step with nothing placed, place the chosen plate."""
        session = self.session
        if index == self.STEP_OF_MODE[Mode.PLATE] and not session.plate_points and session.plate_method == "auto":
            session.place_plate_automatically(quiet=True)

    def _leave_step_tool(self, page: int) -> None:
        """Moving to another step puts its predecessor's tool down, so a
        click or drag there no longer adds plate points or curve points."""
        step = self.STEP_OF_MODE.get(self.mode)
        if step is not None and step != page:
            self.set_mode(Mode.NAVIGATE)

    def set_busy(self, busy: bool) -> None:
        """Show progress without entering macOS's unstable busy-cursor path."""
        import sys

        # Qt's macOS wait cursor can crash in CoreGraphics while registering
        # its bitmap, including when restoreOverrideCursor is called. Keep
        # the status indication on macOS without replacing the native cursor.
        use_cursor = sys.platform != "darwin"
        if busy:
            if use_cursor:
                QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            self.statusBar().showMessage("Working…")
            # Paint the cursor and message now, but take no clicks: a click
            # handled in the middle of the computation would re-enter it.
            QApplication.processEvents(
                QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents
            )
        else:
            if use_cursor:
                QApplication.restoreOverrideCursor()
            self.statusBar().clearMessage()

    def show_message(self, text: str) -> None:
        self.statusBar().showMessage(text, 8000)

    def show_error(self, text: str) -> None:
        """An action failed; say so plainly and leave the plan as it was."""
        self.statusBar().showMessage(text, 15000)
        try:
            # Leave the view consistent with whatever state survived.
            self.view3d.render()
        except Exception:  # noqa: BLE001 - reporting must not raise
            pass

    def show_guide(self) -> None:
        """The steps in order, and the mouse, in one short page."""
        QMessageBox.information(
            self,
            f"{APP_NAME} — quick guide",
            "1  Scan: File › Open DICOM folder (or Open sample scan). Set the bone "
            "threshold with the slider until the bone looks right. The mandible is "
            "separated from the skull by itself.\n"
            "2  Arch curve: laid along the mandible, condyle to condyle, by itself. "
            "Draw your own on the axial slice only if it is wrong.\n"
            "3  Cuts: Add cut twice, drag each cut along the jaw, check the red "
            "segment, Execute cut.\n"
            "4  Reconstruction: Reconstruct from the healthy side. Optionally smooth "
            "the junctions or brush on the jaw (key 7).\n"
            "5  Plate: pick the plate; it places itself, and a sign says if it will do. Read the "
            "verdict.\n"
            "6  Export: the jaw in parts for your printer, the bent plate, a printed key for each bend, "
            "and the tables.\n\n"
            "Mouse: left-drag rotates, right-drag zooms, middle-drag pans; in Refine "
            "jaw mode left-drag sculpts and right-drag rotates. Ctrl+Z undoes.",
        )

    def show_about(self) -> None:
        QMessageBox.information(
            self,
            f"About {APP_NAME}",
            f"{APP_NAME} — CBCT mandibular resection and reconstruction-plate "
            "planning.\n\n"
            f"{DISCLAIMER}\n\n"
            "All measurements are derived from DICOM voxel spacing in millimetres. "
            "The application makes no network connections.",
        )

    # -- loading -----------------------------------------------------------

    def open_dicom_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open DICOM folder")
        if not folder:
            return
        self.load_folder(folder)

    def open_leg_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Open the leg CT")
        if not folder:
            return
        self.load_leg_folder(folder)

    def load_leg_folder(self, folder: str) -> None:
        try:
            self.session.fibula.load_leg_folder(folder)
        except DicomLoadError as error:
            QMessageBox.critical(self, "Cannot load this series", str(error))
            return
        self.show_message(f"Loaded the leg CT {Path(folder).name}")

    def open_sample_scan(self) -> None:
        self.session.load_sample_scan()
        self.show_message("Opened the bundled sample scan.")

    def load_folder(self, folder: str) -> None:
        try:
            self.session.load_dicom_folder(folder)
        except DicomLoadError as error:
            QMessageBox.critical(self, "Cannot load this series", str(error))
            return
        self.show_message(f"Loaded {Path(folder).name}")

    # -- slice views -------------------------------------------------------

    def _reset_slice_sliders(self) -> None:
        volume = self.session.scan
        if volume is None:
            return
        for name, axis in (("axial", 2), ("coronal", 1), ("sagittal", 0)):
            slider = self.slice_sliders[name]
            slider.blockSignals(True)
            slider.setRange(0, int(volume.size_xyz[axis]) - 1)
            slider.setValue(int(volume.size_xyz[axis]) // 2)
            slider.blockSignals(False)
        self.refresh_slices()

    def _show_axial_level(self, z_mm: float) -> None:
        """Move the axial slice to a height, mm (the mandibular body's)."""
        volume = self.session.scan
        if volume is None:
            return
        index = int(round((z_mm - float(volume.origin[2])) / float(volume.spacing[2])))
        slider = self.slice_sliders["axial"]
        slider.setValue(int(np.clip(index, slider.minimum(), slider.maximum())))

    def _slice_world_coord(self, name: str) -> float:
        volume = self.session.scan
        axis = {"axial": 2, "coronal": 1, "sagittal": 0}[name]
        return float(
            volume.origin[axis] + self.slice_sliders[name].value() * volume.spacing[axis]
        )

    def refresh_slices(self) -> None:
        # The whole scan, as loaded; a CT's mandible is drawn from a box of it.
        volume = self.session.scan
        if volume is None:
            return
        sx, sy, sz = (float(v) for v in volume.spacing)
        ox, oy, oz = (float(v) for v in volume.origin)
        for name in ("axial", "coronal", "sagittal"):
            index = self.slice_sliders[name].value()
            view = self.slice_views[name]
            x_label, y_label = AXIS_LABELS[name]
            if name == "axial":
                image, px, py, x0, y0, up = (
                    volume.orthogonal_slice(2, index), sx, sy, ox, oy, False,
                )
            elif name == "coronal":
                image, px, py, x0, y0, up = (
                    volume.orthogonal_slice(1, index), sx, sz, ox, oz, True,
                )
            else:
                image, px, py, x0, y0, up = (
                    volume.orthogonal_slice(0, index), sy, sz, oy, oz, True,
                )
            view.set_image(
                image, px, py, x0, y0, x_label, y_label, row_axis_up=up, keep_view=True
            )
            self.slice_labels[name].setText(
                f"slice {index} · {self._slice_world_coord(name):.2f} mm"
            )
        self._update_slice_overlays()

    def _update_slice_overlays(self) -> None:
        session = self.session
        axial = self.slice_views["axial"]
        overlays: list[Overlay] = []
        # The automatic curve's points were not clicked; only drawn ones show.
        if session.arch_seeds and session.arch_source == "drawn":
            overlays.append(
                Overlay(
                    points=np.vstack(session.arch_seeds)[:, :2],
                    colour=SEED_COLOUR,
                    kind="points",
                )
            )
        if session.arch_curve is not None:
            overlays.append(
                Overlay(
                    points=session.arch_curve.dense_points[:, :2],
                    colour=CURVE_COLOUR,
                    kind="line",
                    width=2.0,
                )
            )
        overlays.extend(self._measure_overlays("axial"))
        axial.overlays = overlays
        axial.update()
        for name in ("coronal", "sagittal"):
            view = self.slice_views[name]
            view.overlays = self._measure_overlays(name)
            view.update()

    # -- reformats ---------------------------------------------------------

    def refresh_reformats(self) -> None:
        session = self.session
        if session.panoramic is None:
            self.panoramic_view.clear()
            self.cross_view.clear()
            return
        self.panoramic_view.set_reformat(session.panoramic, keep_view=True)
        if session.cross_section is not None:
            self.cross_view.set_reformat(session.cross_section, keep_view=True)

        length = session.frames.length_mm
        self.s_slider.blockSignals(True)
        self.s_spin.blockSignals(True)
        self.s_slider.setRange(0, int(length * 10))
        self.s_slider.setValue(int(session.cross_section_s * 10))
        self.s_spin.setRange(0.0, length)
        self.s_spin.setValue(session.cross_section_s)
        self.s_slider.blockSignals(False)
        self.s_spin.blockSignals(False)

        frames = session.frames
        overlays = self._measure_overlays("panoramic")
        # The curve itself, where it runs through the jaw.
        overlays.append(
            Overlay(
                points=np.column_stack([cpr.sheet_x(frames), frames.points[:, 2]]),
                colour=CURVE_COLOUR,
                kind="line",
                width=1.0,
            )
        )
        # The cross-section shown on the right, and each cut, where they
        # cross the panoramic: upright on the body, level up a ramus.
        index = frames.index_of(session.cross_section_s)
        overlays.append(
            Overlay(
                points=cpr.sheet_line(
                    frames, session.cross_section_s, frames.points[index],
                    frames.tangents[index], 0.5 * session.cpr.cross_width_mm,
                ),
                colour=CURSOR_COLOUR,
                kind="line",
                width=1.5,
            )
        )
        for placement, plane in zip(session.placements, session.planes):
            overlays.append(
                Overlay(
                    points=cpr.sheet_line(
                        frames, placement.s_mm, plane.origin, plane.normal, CUT_LINE_HALF_MM
                    ),
                    colour=CUT_COLOUR,
                    kind="line",
                    width=2.0,
                )
            )
        self.panoramic_view.overlays = overlays
        self.panoramic_view.update()
        self.cross_view.overlays = self._measure_overlays("cross")
        self.cross_view.update()

    def _set_cross_section(self, s_mm: float) -> None:
        if self.session.frames is None:
            return
        self.session.update_cross_section(s_mm)
        self.refresh_reformats()

    def keyPressEvent(self, event):  # noqa: N802
        if self.tabs.currentIndex() == 2 and self.session.frames is not None:
            step = 5.0 if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
            if event.key() == Qt.Key.Key_Left:
                self._set_cross_section(self.session.cross_section_s - step)
                return
            if event.key() == Qt.Key.Key_Right:
                self._set_cross_section(self.session.cross_section_s + step)
                return
        super().keyPressEvent(event)

    # -- picking and measurement -------------------------------------------

    def _on_slice_pick(self, name: str, x_mm: float, y_mm: float) -> None:
        volume = self.session.scan
        if volume is None:
            return
        if self.mode == Mode.ARCH and name == "axial":
            self.session.add_arch_seed(
                [x_mm, y_mm, self._slice_world_coord("axial")]
            )
            return
        if self.mode in (Mode.MEASURE, Mode.ANGLE):
            self._record_measure_point(name, x_mm, y_mm)

    def _on_reformat_pick(self, name: str, x_mm: float, y_mm: float) -> None:
        session = self.session
        if self.mode in (Mode.MEASURE, Mode.ANGLE):
            self._record_measure_point(name, x_mm, y_mm)
        elif self.mode == Mode.LANDMARK and name == "cross" and session.frames is not None:
            session.add_landmark(
                cross_section_world_point(
                    session.frames, session.cross_section_s, x_mm, y_mm
                )
            )
        elif name == "panoramic" and session.frames is not None:
            self._set_cross_section(cpr.s_on_sheet(session.frames, x_mm, y_mm))

    def _record_measure_point(self, name: str, x_mm: float, y_mm: float) -> None:
        wanted = 3 if self.mode == Mode.ANGLE else 2
        points = self._measure_points.setdefault(name, [])
        if len(points) >= wanted:
            points.clear()
        points.append((x_mm, y_mm))
        if len(points) == wanted:
            if wanted == 3:
                self._report_2d_angle(name, points)
            else:
                self._report_2d_measurement(name, points)
        self.refresh_slices()
        self.refresh_reformats()

    def _report_2d_measurement(self, name: str, points) -> None:
        (x0, y0), (x1, y1) = points
        dx, dy = x1 - x0, y1 - y0
        planar = float(np.hypot(dx, dy))
        if name == "panoramic":
            text = (
                f"arc length along arch curve {format_mm(abs(dx))} · "
                f"superior-inferior {format_mm(abs(dy))} · "
                f"flattened distance {format_mm(planar)} "
                "(x-axis is arc length, not a straight line)"
            )
        else:
            text = f"straight-line distance in this plane: {format_mm(planar)}"
        self._last_measurement = text
        self.measure_label.setText(text)

    def _report_2d_angle(self, name: str, points) -> None:
        a, b, c = (np.array([x, y, 0.0]) for x, y in points)
        text = f"angle at the middle point: {angle_deg(a, b, c):.1f}°"
        if name == "panoramic":
            text += " (in the flattened view, whose x-axis is arc length)"
        self._last_measurement = text
        self.measure_label.setText(text)

    def _measure_overlays(self, name: str) -> list[Overlay]:
        points = self._measure_points.get(name, [])
        if not points:
            return []
        array = np.array(points, dtype=float)
        overlays = [Overlay(points=array, colour=MEASURE_COLOUR, kind="points", radius=4)]
        if len(points) >= 2:
            overlays.append(
                Overlay(points=array, colour=MEASURE_COLOUR, kind="line", width=2.0)
            )
        return overlays

    def _on_surface_pick(self, point) -> None:
        if self.mode == Mode.PLATE:
            self.session.add_plate_point(point)
        elif self.mode == Mode.LANDMARK:
            self.session.add_landmark(point)
        elif self.mode in (Mode.MEASURE, Mode.ANGLE):
            picks = self.view3d.measure_points
            text = ""
            if self.mode == Mode.MEASURE and len(picks) == 2:
                text = (
                    "straight-line distance in 3-D: "
                    f"{format_mm(distance_mm(picks[0], picks[1]))}"
                )
            elif self.mode == Mode.ANGLE and len(picks) == 3:
                text = f"angle at the middle point: {angle_deg(*picks):.1f}°"
            if text:
                self._last_measurement = text
                self.measure_label.setText(text)

    # -- resection ---------------------------------------------------------

    def add_cut_plane(self) -> None:
        if self.session.add_default_cut():
            plane = self.session.planes[-1]
            self.show_message(
                f"{plane.label} added. Drag it along the jaw in the 3-D view, or set "
                "its position and angles in the panel."
            )
        self.view3d.render()

    def _on_plane_translated(self, index: int, origin) -> None:
        self.session.set_plane_origin(index, origin)

    # -- export ------------------------------------------------------------

    def _save_path(self, title: str, filters: str, suggested: str) -> str | None:
        path, _ = QFileDialog.getSaveFileName(self, title, suggested, filters)
        return path or None

    def export_bend_csv(self) -> None:
        plan = self.session.fitted_hole_plan or self.session.plate_plan
        if plan is None:
            self.show_message("Choose a plate first, so it can be placed on the jaw.")
            return
        path = self._save_path(
            "Export bend table", "CSV files (*.csv)", "plate_bends.csv"
        )
        if path:
            write_bend_csv(
                path,
                plan,
                self.session.plate.width_mm,
                self.session.plate.thickness_mm,
                asset=self.session.active_plate_asset,
                fitted=self.session.fitted_plate,
                bent=self.session.bent_plate,
                contact=self.session.plate_contact,
            )
            self.session.note_export("bend table")
            self.show_message(f"Bend table written to {path}")

    def export_item(self, key: str) -> None:
        {
            "print-kit": self.export_print_kit,
            "mandible": self.export_mandible_stl,
            "jaw": self.export_graft_stl,
            "segment": self.export_mirrored_segment_stl,
            "fragment": self.export_fragment_stl,
            "plate": self.export_plate_stl,
            "guide": self.export_bending_guide,
            "bends": self.export_bend_csv,
            "steps": self.export_steps_csv,
            "resection": self.export_resection_csv,
            "jaw-guide": self.export_jaw_guide,
            "fibula-guide": self.export_fibula_guide,
            "fibula-pieces": self.export_fibula_pieces,
        }[key]()

    def export_jaw_guide(self) -> None:
        """Export the guide for the jaw's cuts, checked in use, and its table."""
        jaw = self.session.jaw_guide
        if not self.session.planes:
            self.show_message("Place the resection's cuts first.")
            return
        path = self._save_path("Export jaw cutting guide", "STL files (*.stl)", "jaw-cutting-guide.stl")
        if not path:
            return
        self.set_busy(True)
        try:
            stls, table = write_jaw_guide(path, jaw)
        except (ValueError, OSError) as error:
            self.show_message(f"Could not export the jaw's guide: {error}")
            return
        finally:
            self.set_busy(False)
        self.session.note_export("jaw guide")
        verdict = "checked in use" if jaw.ok else "with a fault the check found"
        names = " and ".join(str(stl) for stl in stls)
        self.show_message(f"Jaw guide ({verdict}) written to {names}; its table in {table.name}")

    def export_fibula_guide(self) -> None:
        """Export the fibula cutting guide, checked in use, and its cut list."""
        graft = self.session.fibula
        if graft.plan is None:
            self.show_message(graft.problem or "Plan the fibula graft first.")
            return
        path = self._save_path("Export fibula cutting guide", "STL files (*.stl)", "fibula-cutting-guide.stl")
        if not path:
            return
        self.set_busy(True)
        try:
            stls, table = write_fibula_guide(path, graft)
        except (ValueError, OSError) as error:
            self.show_message(f"Could not export the fibula guide: {error}")
            return
        finally:
            self.set_busy(False)
        self.session.note_export("fibula guide")
        verdict = "checked in use" if graft.guide_ok else "with a fault the check found"
        names = " and ".join(str(stl) for stl in stls)
        self.show_message(f"Fibula guide ({verdict}) written to {names}; the cuts in {table.name}")

    def export_fibula_pieces(self) -> None:
        graft = self.session.fibula
        if graft.plan is None:
            self.show_message(graft.problem or "Plan the fibula graft first.")
            return
        path = self._save_path("Export fibula pieces", "STL files (*.stl)", "fibula-pieces-in-jaw.stl")
        if not path:
            return
        try:
            write_fibula_pieces(path, graft)
        except (ValueError, OSError) as error:
            self.show_message(f"Could not export the fibula pieces: {error}")
            return
        self.session.note_export("fibula pieces")
        self.show_message(f"Fibula pieces written to {path}")

    def export_bending_guide(self) -> None:
        """Export the bend keys, ready to print, and their table."""
        from .print_setup import KeysPrinterDialog

        try:
            guide = self.session.bending_guide()
        except ValueError as error:
            self.show_message(str(error))
            return
        if guide is None:
            return
        if not guide.keys:
            self.show_message("This plate needs no bends here, so it needs no keys.")
            return
        setup = KeysPrinterDialog(self.session, self)
        if not setup.exec():
            return
        setup.choice.remember(self.session)
        asset = self.session.active_plate_asset
        default = f"{asset.id}-bending-keys.stl" if asset else "bending_keys.stl"
        path = self._save_path("Export bending guide", "STL files (*.stl)", default)
        if not path:
            return
        self.set_busy(True)
        try:
            stl, table = write_bending_guide(
                path, guide, asset, bed=setup.choice.build_mm(), printer_name=setup.choice.printer.currentText()
            )
            written = self._write_instructions(stl, table, guide, asset)
        except (ValueError, OSError) as error:
            self.show_message(f"Could not export the guide: {error}")
            return
        finally:
            self.set_busy(False)
        self.session.note_export("bending guide")
        if written is None:
            self.show_message(
                f"Bend keys written to {stl}. The written guide could not be made, so the order and what to do "
                f"with each piece are in {table.name}"
            )
        else:
            self.show_message(
                f"Bend keys written to {stl}. What to do with each piece, in order, with the plate at full size: "
                f"{written.name}. The figures: {table.name}"
            )

    def _write_instructions(self, stl, table, guide, asset):
        """The written guide beside the keys, ``<keys>-instructions.pdf``; None if it could
        not be written, the keys and their table standing without it."""
        from ..exporting import write_bending_instructions

        session = self.session
        cache: dict = {}
        try:
            return write_bending_instructions(
                stl.with_name(f"{stl.stem}-instructions.pdf"), guide, asset, session.plate_asset,
                session.first_kept_hole,
                scene=lambda key, done: session.guide_scene(guide, key, done, cache),
                files={"keys": stl.name, "fit_test": f"{stl.stem}-fit-test.stl", "folder": f"{stl.stem}-keys",
                       "table": table.name},
            )
        except (OSError, RuntimeError, ValueError):
            return None

    def export_plate_stl(self) -> None:
        """Export the fitted plate: the real asset mesh, as displayed."""
        fitted = self.session.plate_mesh()
        if fitted is None:
            self.show_message(
                "Choose a plate, so it can be placed on the jaw, before exporting the plate."
            )
            return
        asset = self.session.active_plate_asset
        default = f"{asset.id}-bent.stl" if asset else "plate_bent.stl"
        path = self._save_path("Export bent plate", "STL files (*.stl)", default)
        if path:
            write_plate_stl(path, fitted)
            status = asset.status_label.lower() if asset else "plate"
            self.session.note_export("bent plate")
            self.show_message(f"Bent plate ({status}) written to {path}")

    def export_steps_csv(self) -> None:
        if not self.session.steps:
            self.show_message("Choose a plate first, so it can be placed on the jaw.")
            return
        path = self._save_path(
            "Export bench steps", "CSV files (*.csv)", "plate_bending_steps.csv"
        )
        if path:
            write_steps_csv(
                path,
                self.session.steps,
                self.session.plate_system,
                self.session.bending_kit,
                self.session.fit,
            )
            self.session.note_export("bench steps")
            self.show_message(f"Bench steps written to {path}")

    def export_print_kit(self) -> None:
        """Export printable jaw pieces in a new folder, preserving the work site."""
        from ..printing import export_print_kit
        from .print_setup import PrintSetupDialog, plate_points, protection_points, working_boundary

        session = self.session
        session.ensure_mandible()
        if session.mandible is None or session.surface is None:
            self.show_message(session.mandible_problem or "Separate the mandible before preparing a print kit.")
            return
        setup = PrintSetupDialog(session, self)
        if not setup.exec():
            return
        setup.choice.remember(session)
        folder = QFileDialog.getExistingDirectory(self, "Save print kit inside folder")
        if not folder:
            return
        surface = (session.reconstructed_surface if setup.model.currentData() == "reconstructed"
                   else session.surface)
        self.set_busy(True)
        try:
            protected = protection_points(session)
            keep = setup.keep.currentData()
            plane = session.symmetry_plane
            boundary = float(plane.point[0]) if plane is not None else None
            if keep in ("left", "right"):
                _, boundary = working_boundary(session, surface, keep, protected)
            files = export_print_kit(
                folder, surface, tuple(s.value() for s in setup.dims),
                keep_whole=keep, cut_points=protected, plate_points=plate_points(session), midline_x=boundary,
                printer_name=setup.printer.currentText(), clearance_mm=setup.clearance.value(),
                frames=getattr(session, "frames", None), split_for=setup.split.currentData(),
                fill=setup.fill.currentData(),
            )
        except (ValueError, OSError, RuntimeError) as error:
            self.show_message(str(error))
            QMessageBox.warning(self, "Print kit could not be exported", str(error))
            return
        finally:
            self.set_busy(False)
        session.note_export("print kit")
        self.show_message(f"Print kit written to {files[0].parent}")

    def export_mandible_stl(self) -> None:
        """The patient's mandible alone, as separated from the skull."""
        session = self.session
        session.ensure_mandible()
        if session.mandible is None or session.surface is None:
            self.show_message(session.mandible_problem or "Open a scan first.")
            return
        path = self._save_path("Export mandible", "STL files (*.stl)", "mandible.stl")
        if path:
            write_surface_stl(path, session.surface)
            self.session.note_export("mandible")
            self.show_message(f"Mandible written to {path}")

    def export_graft_stl(self) -> None:
        """Export the reconstructed mandible: retained bone and mirror, flush."""
        surface = self.session.reconstructed_surface
        if surface is None:
            self.show_message("Reconstruct the defect first.")
            return
        path = self._save_path(
            "Export reconstructed jaw", "STL files (*.stl)", "reconstructed_mandible.stl"
        )
        if path:
            write_surface_stl(path, surface)
            self.session.note_export("reconstructed jaw")
            self.show_message(f"Reconstructed jaw written to {path}")

    def export_mirrored_segment_stl(self) -> None:
        """Export only the mirrored segment that fills the defect."""
        surface = self.session.graft_surface
        if surface is None:
            self.show_message("Reconstruct the defect first.")
            return
        path = self._save_path(
            "Export mirrored segment", "STL files (*.stl)", "mirrored_segment.stl"
        )
        if path:
            write_surface_stl(path, surface)
            self.session.note_export("mirrored segment")
            self.show_message(f"Mirrored segment written to {path}")

    def export_resection_csv(self) -> None:
        rows = self.resection_panel.summary_rows()
        if not rows:
            self.show_message("Place a cutting plane first.")
            return
        if self._last_measurement:
            rows.append(("last measurement", self._last_measurement))
        path = self._save_path(
            "Export resection summary", "CSV files (*.csv)", "resection_summary.csv"
        )
        if path:
            write_plan_summary_csv(path, rows, "MandiPlan resection summary")
            self.session.note_export("resection summary")
            self.show_message(f"Resection summary written to {path}")

    def export_fragment_stl(self) -> None:
        if self.session.fragment_surface is None:
            self.show_message("Execute the cut first.")
            return
        path = self._save_path(
            "Export resected fragment", "STL files (*.stl)", "resected_fragment.stl"
        )
        if path:
            write_surface_stl(path, self.session.fragment_surface)
            self.session.note_export("resected segment")
            self.show_message(f"Fragment written to {path}")
