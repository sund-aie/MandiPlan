"""The fibula graft: the leg's CT, its fibula, and the plan of pieces for the jaw.

Held beside the session (``session.fibula``), which owns the jaw: the cuts, the
reconstruction and the arch the plan is made against. The leg's scan is a
second scan in its own patient millimetres; nothing of it is moved into the
jaw's except the planned pieces, each by its own rigid transform.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal
from vtkmodules.util.numpy_support import vtk_to_numpy

from ..dicom_io import load_folder
from ..geometry.fibula import DEFAULT_THRESHOLD_HU, find_fibulae
from ..geometry.fibula_guide import (
    BASE_MM,
    CAGE_GAP_MM,
    CAGE_TOWER_MM,
    GAP_MM,
    REACH_MM,
    SLOT_PLAY_MM,
    SLOT_REACH_MM,
    TOWER_MM,
    check_guide,
    guide_field_on,
    plan_guide,
    plate_drills,
)
from ..geometry.fibula_plan import (
    COURSE_TOLERANCE_MM,
    DISTAL_KEEP_MM,
    MAX_PIECES,
    MIN_PIECE_MM,
    PROXIMAL_KEEP_MM,
    choose_joints,
    defect_course,
    plan_fibula,
    section_rim,
    vessels_in_jaw,
    with_guide,
)
from ..geometry.leg_vessels import (
    DEFAULT_CONTRAST_HU,
    PERFORATOR_SPREAD_MM,
    Perforator,
    arteries_report,
    find_leg_arteries,
    perforator_point,
    perforator_report,
)
from ..instruments import DEFAULT_BLADE, blade_by_id, custom_blade, drill_for, lean_deg
from ..render.fibula_guide_mesh import clearance_to_bone, guide_grid, guide_polydata
from ..render.fibula_mesh import coloured, cut_faces, cut_piece, fibula_surface, moved
from ..render.leg_vessels_mesh import arteries_polydata

#: The settings the panel may change, and their kinds.
SETTINGS = {
    "distal_keep_mm": float,
    "proximal_keep_mm": float,
    "min_piece_mm": float,
    "piece_count": int,  # 0: chosen automatically
    "raise_mm": float,
    "roll_deg": float,
    "pedicle": str,  # "auto", "first" or "second"
    "guide_face": str,  # "lateral" or "anterior": the face the cutting guide sits on
    "blade_id": str,  # a blade from mandiplan.instruments, or "custom"
    "custom_cut_mm": float,  # the cut a measured blade makes, for "custom"
    "slot_play_mm": float,  # room each side of the blade's cut in a slot
    "guide_kind": str,  # "in_situ": every cut in the leg; "harvest": a harvest guide and a cage
    "drill_plate_holes": bool,  # drill the bent plate's holes through the guide
    "screw_mm": float,  # the plate's screws; 0: the size the plate takes
}

#: The settings that change only the cutting guide, not the plan of pieces:
#: changing one drops the guide made, and nothing else.
GUIDE_SETTINGS = frozenset(
    ("blade_id", "custom_cut_mm", "slot_play_mm", "guide_kind", "drill_plate_holes", "screw_mm")
)


class GuidePart:
    """One printed part of the cutting guide: the guide, its mesh, and what
    following its use found."""

    NAMES = {"in_situ": "cutting guide", "harvest": "harvest guide", "cage": "cage"}

    def __init__(self, kind, guide, mesh, check):
        self.kind, self.guide, self.mesh, self.check = kind, guide, mesh, check

    @property
    def name(self) -> str:
        return self.NAMES[self.kind]


class FibulaGraft(QObject):
    changed = pyqtSignal()
    #: The plan of pieces changed (and with it where they lie in the jaw).
    plan_changed = pyqtSignal()
    leg_view_changed = pyqtSignal()

    def __init__(self, session):
        super().__init__(session)
        self.session = session
        self.scan = None
        self.geometry = None
        self.series = None
        self.folder = ""
        self.threshold = DEFAULT_THRESHOLD_HU
        #: Contrast is seen in the leg's arteries above this, HU.
        self.contrast_hu = DEFAULT_CONTRAST_HU
        #: The chosen leg's arteries, as its CT shows them (``LegArteries``).
        self.arteries = None
        self._arteries_mesh = None
        #: The skin perforators the radiologist reports, leg by leg.
        self.perforators: dict[str, list[Perforator]] = {}
        #: The legs whose runoff the user says the radiologist has confirmed.
        self.runoff_confirmed: set[str] = set()
        self.fibulae = []
        self.side = ""
        self.surface = None  # the chosen fibula alone, in the leg's space (vtkPolyData)
        self._surface_points = None
        self.distal_keep_mm = DISTAL_KEEP_MM
        self.proximal_keep_mm = PROXIMAL_KEEP_MM
        self.min_piece_mm = MIN_PIECE_MM
        self.piece_count = 0
        self.raise_mm = 0.0
        self.roll_deg = 0.0
        self.pedicle = "auto"
        self.guide_face = "lateral"
        self.blade_id = DEFAULT_BLADE
        self.custom_cut_mm = 0.6
        self.slot_play_mm = SLOT_PLAY_MM
        self.guide_kind = "in_situ"
        self.drill_plate_holes = True
        self.screw_mm = 0.0
        #: The cutting guide, made on demand for the plan as it stands, in its
        #: parts (one used in the leg; or a harvest guide and a cage), each
        #: followed in use. Dropped when the plan, the guide's settings or the
        #: plate whose holes it drills change.
        self.guide_parts: list[GuidePart] = []
        #: The plate's holes on the graft that could not be drilled: (hole, why).
        self.refused_drills: list = []
        self.course = None
        self.plan = None
        #: The guide's other face, and how much fibula the plan would take with it there, mm.
        self.other_face = None
        #: Why there is no plan, when there is none.
        self.problem = ""
        #: Where the vessels lie round the fibula in the jaw: (up, out), each -1 to 1.
        self.vessels = None
        self.pieces_in_leg = []
        self.pieces_in_jaw = []
        self.leg_view = False
        session.resection_changed.connect(self._jaw_changed)
        session.reconstruction_changed.connect(self._jaw_changed)
        session.reconstruction_edited.connect(self._jaw_changed)
        session.plate_changed.connect(self._plate_changed)

    # -- the leg's scan ---------------------------------------------------------

    def load_leg_folder(self, folder: str, series_uid: str | None = None) -> None:
        """Open a CT of the legs. Nothing is cropped to the jaws in it."""
        self.session.busy.emit(True)
        try:
            volume, geometry, series = load_folder(folder, series_uid, find_jaws=False)
        finally:
            self.session.busy.emit(False)
        self.set_scan(volume, geometry, series, folder)

    def set_scan(self, volume, geometry=None, series=None, folder: str = "") -> None:
        self.scan = volume
        self.geometry = geometry
        self.series = series
        self.folder = folder
        self.side = ""
        # What was entered for another scan's legs is not this one's.
        self.perforators = {}
        self.runoff_confirmed = set()
        self.find()

    def set_threshold(self, value: float) -> None:
        self.threshold = float(value)
        self.find()

    def find(self) -> None:
        """Find the fibulae at the threshold, keep the leg chosen, and replan."""
        self.fibulae = find_fibulae(self.scan, self.threshold) if self.scan is not None else []
        sides = [f.side for f in self.fibulae]
        if self.side not in sides:
            self.side = self._default_side(sides)
        self._make_surface()
        self._find_arteries()
        self.replan()

    def _default_side(self, sides: list[str]) -> str:
        if not sides:
            return ""
        if len(sides) == 1:
            return sides[0]
        # The leg on the side the vessels will be joined: for a defect of the
        # body the same side (Wei; Weyh), and the surgeon says otherwise.
        end = self._pedicle_point()
        if end is None:
            return sides[0]
        return "left" if end[0] > self._midline_x() else "right"

    def choose_side(self, side: str) -> None:
        if side == self.side or side not in [f.side for f in self.fibulae]:
            return
        self.side = side
        self._make_surface()
        self._find_arteries()
        self.replan()

    @property
    def fibula(self):
        for fibula in self.fibulae:
            if fibula.side == self.side:
                return fibula
        return None

    def _make_surface(self) -> None:
        fibula = self.fibula
        if fibula is None or self.scan is None:
            self.surface = None
            self._surface_points = None
            return
        self.surface = fibula_surface(self.scan, fibula, self.threshold)
        points = self.surface.GetPoints()
        self._surface_points = vtk_to_numpy(points.GetData()).astype(float) if points is not None else None

    # -- the leg's arteries --------------------------------------------------------

    def _find_arteries(self) -> None:
        fibula = self.fibula
        self.arteries = (
            find_leg_arteries(self.scan, fibula, self.threshold, self.contrast_hu)
            if fibula is not None and self.scan is not None
            else None
        )
        self._arteries_mesh = None

    def set_contrast(self, value: float) -> None:
        """Move the threshold contrast is seen above in the leg's arteries."""
        self.contrast_hu = float(value)
        self._find_arteries()
        self.replan()

    @property
    def peroneal(self):
        """The chosen leg's peroneal artery, if its CT shows it."""
        return self.arteries.arteries.get("peroneal") if self.arteries is not None else None

    @property
    def side_perforators(self) -> list[Perforator]:
        return self.perforators.get(self.side, [])

    def add_perforator(self, below_head_mm: float, spread_mm: float = PERFORATOR_SPREAD_MM) -> None:
        """A perforator of the chosen leg, ``below_head_mm`` below the tip of the
        fibula's head as the radiologist reports it."""
        if not self.side:
            return
        mine = self.perforators.setdefault(self.side, [])
        mine.append(Perforator(float(below_head_mm), float(spread_mm)))
        mine.sort(key=lambda p: p.below_head_mm)
        self.changed.emit()

    def remove_perforator(self, index: int) -> None:
        mine = self.perforators.get(self.side, [])
        if 0 <= index < len(mine):
            del mine[index]
            self.changed.emit()

    def set_runoff_confirmed(self, confirmed: bool) -> None:
        """The radiologist has confirmed the chosen leg's runoff, says the user."""
        if not self.side:
            return
        (self.runoff_confirmed.add if confirmed else self.runoff_confirmed.discard)(self.side)
        self.changed.emit()

    def vessel_report(self) -> tuple[list[str], list[str]]:
        """What the leg's CT shows of its arteries, and where the perforators are
        against the plan's cuts: findings, and warnings."""
        lines, warnings = arteries_report(self.arteries, self.plan)
        more, worse = perforator_report(self.plan, self.fibula, self.side_perforators)
        return lines + more, warnings + worse

    def arteries_mesh(self):
        """The chosen leg's arteries as tubes, in the leg's space; None if not seen."""
        if self._arteries_mesh is None and self.arteries is not None:
            self._arteries_mesh = arteries_polydata(self.arteries)
        return self._arteries_mesh

    def perforator_points(self) -> np.ndarray:
        """Where the chosen leg's perforators leave the septum, (N, 3) in the leg's space."""
        fibula = self.fibula
        if fibula is None:
            return np.zeros((0, 3))
        return np.array([perforator_point(fibula, p) for p in self.side_perforators]).reshape(-1, 3)

    # -- the plan ----------------------------------------------------------------

    def set_setting(self, name: str, value) -> None:
        if name not in SETTINGS:
            raise KeyError(name)
        setattr(self, name, SETTINGS[name](value))
        if name in GUIDE_SETTINGS:
            self.drop_guide()
            self.changed.emit()
        else:
            self.replan()

    def drop_guide(self) -> None:
        self.guide_parts = []
        self.refused_drills = []

    def _plate_changed(self) -> None:
        # A guide that drills the plate's holes was made for the plate as it was.
        if self.guide_parts and self.drill_plate_holes:
            self.drop_guide()
            self.changed.emit()

    def _jaw_changed(self) -> None:
        if self.fibula is not None:
            self.replan()

    def _jaw_vertices(self):
        session = self.session
        surface = session.reconstructed_surface
        if surface is None:
            surface = session.surface
        if surface is None or surface.GetNumberOfPoints() == 0:
            return None
        return vtk_to_numpy(surface.GetPoints().GetData()).astype(float)

    def _midline_x(self) -> float:
        plane = getattr(self.session, "symmetry_plane", None)
        if plane is not None:
            return float(plane.point[0])
        frames = self.session.frames
        return float(frames.points[:, 0].mean()) if frames is not None else 0.0

    def _pedicle_point(self):
        """The end of the defect the vessels leave from, in the jaw, if known."""
        session = self.session
        if session.frames is None or len(session.planes) != 2:
            return None
        end = self._pedicle_end_for(session.frames, session.planes)
        planes = sorted(session.planes, key=lambda p: _arc_of(session.frames, p.origin))
        return planes[0 if end == "first" else 1].origin

    def _pedicle_end_for(self, frames, planes) -> str:
        if self.pedicle in ("first", "second"):
            return self.pedicle
        # By default the end further round the jaw from the chin: towards the
        # angle, where the neck's vessels are reached.
        middle = 0.5 * frames.length_mm
        arcs = sorted(_arc_of(frames, p.origin) for p in planes)
        return "second" if abs(arcs[1] - middle) >= abs(arcs[0] - middle) else "first"

    def replan(self) -> None:
        try:
            self._replan()
        finally:
            self.plan_changed.emit()

    def _replan(self) -> None:
        self.drop_guide()
        self.course = None
        self.plan = None
        self.other_face = None
        self.vessels = None
        self.pieces_in_leg = []
        self.pieces_in_jaw = []
        self.problem = ""
        session = self.session
        fibula = self.fibula
        if self.scan is None:
            self.problem = "Open a CT of the legs."
        elif fibula is None:
            self.problem = (
                f"No fibula found at {self.threshold:.0f} HU. Check this is a CT of the "
                "lower legs, or move the threshold."
            )
        elif session.frames is None:
            self.problem = "The jaw's arch is needed: lay it in step 2."
        elif len(session.planes) != 2:
            self.problem = "Place the resection's two cuts first (step 3)."
        if self.problem:
            self.changed.emit()
            return
        vertices = self._jaw_vertices()
        if vertices is None:
            self.problem = "No jaw surface to plan against."
            self.changed.emit()
            return
        harvest = (fibula.s >= self.distal_keep_mm) & (fibula.s <= fibula.length_mm - self.proximal_keep_mm)
        radius = float(np.median(fibula.radius_mm[harvest] if harvest.any() else fibula.radius_mm))
        self.course = defect_course(vertices, session.frames, session.planes, radius, self.raise_mm)
        if self.course is None:
            self.problem = "The jaw between the cuts could not be read to lay the fibula along."
            self.changed.emit()
            return
        count = self.piece_count if self.piece_count > 0 else None
        fit = choose_joints(self.course.points, self.min_piece_mm, MAX_PIECES, COURSE_TOLERANCE_MM, count)
        if fit is None:
            self.problem = (
                f"{self.piece_count} pieces of at least {self.min_piece_mm:.0f} mm do not fit "
                f"the {self.course.length_mm:.0f} mm defect."
                if count
                else f"The defect, {self.course.length_mm:.0f} mm, is shorter than one piece of "
                f"{self.min_piece_mm:.0f} mm."
            )
            self.changed.emit()
            return
        joints, deviation = fit
        self.plan = self._plan_for(self.guide_face, joints, deviation)
        # What the guide on the other face would cost: which face takes less
        # fibula depends on which way the bends go.
        other = "anterior" if self.guide_face == "lateral" else "lateral"
        self.other_face = (other, self._plan_for(other, joints, deviation).harvest_length_mm)
        self.vessels = vessels_in_jaw(self.plan, fibula, self.course, artery=self.peroneal)
        if self.surface is not None:
            self.pieces_in_leg = [cut_piece(self.surface, piece) for piece in self.plan.pieces]
            self.pieces_in_jaw = [
                moved(mesh, piece.to_jaw) for mesh, piece in zip(self.pieces_in_leg, self.plan.pieces)
            ]
        self.changed.emit()

    def _plan_for(self, face: str, joints, deviation):
        """The plan with its pieces spaced for a cutting guide on ``face``."""
        fibula = self.fibula
        points = self._surface_points
        rim_at = None
        if points is not None and len(points):
            # The cuts of a joint kept apart through the bone, along each slot's
            # length past it, and through the guide's depth on its face.
            def rim_at(s, frame):
                return with_guide(
                    section_rim(points, fibula, s, frame),
                    fibula.side_at(s, face),
                    frame[:, 0],
                    REACH_MM,
                    SLOT_REACH_MM + 0.5,
                )
        return plan_fibula(
            self.course,
            fibula,
            joints,
            deviation,
            pedicle_end=self._pedicle_end_for(self.session.frames, self.session.planes),
            roll_deg=self.roll_deg,
            distal_keep_mm=self.distal_keep_mm,
            proximal_keep_mm=self.proximal_keep_mm,
            rim_at=rim_at,
            min_piece_mm=self.min_piece_mm,
        )

    # -- the cutting guide ---------------------------------------------------------

    def blade(self):
        """The blade the guide's slots are sized to."""
        if self.blade_id == "custom":
            return custom_blade(self.custom_cut_mm)
        try:
            return blade_by_id(self.blade_id)
        except KeyError:
            return blade_by_id(DEFAULT_BLADE)

    @property
    def slot_mm(self) -> float:
        return self.blade().slot_mm(self.slot_play_mm)

    def blade_lean_lines(self) -> list[str]:
        """How far the blade can lean in its slots, by the guide's depth there: a
        bound from the slot's room over the blade's body."""
        blade = self.blade()
        slot = self.slot_mm
        depths = [("in the leg", GAP_MM + BASE_MM + TOWER_MM)]
        if self.guide_kind == "harvest":
            depths = [("in the harvest guide", GAP_MM + BASE_MM + TOWER_MM),
                      ("in the cage", CAGE_GAP_MM + BASE_MM + CAGE_TOWER_MM)]
        parts = [
            f"{lean_deg(slot, blade.body_mm, depth):.1f}° {where} ({depth:.0f} mm of guide)"
            for where, depth in depths
        ]
        return [
            f"Slots {slot:.2f} mm: the blade's {blade.cut_mm:.2f} mm cut and {self.slot_play_mm:.2f} mm each side.",
            f"A {blade.body_mm:.2f} mm blade body can lean in them at most " + " and ".join(parts) + ".",
            blade.basis(),
        ]

    def plate_screws(self):
        """The plate's screws, mm, and the drill for them (a ``DrillSize``, or None
        when the plate's system does not list one)."""
        asset = self.session.plate_asset
        screw = self.screw_mm or (asset.screw_diameter_mm if asset is not None else 0.0)
        brand = asset.brand if asset is not None else ""
        return screw, (drill_for(brand, screw) if screw else None)

    def _plate_holes(self):
        """The bent plate's holes in the jaw, and why there are none to drill."""
        if not self.drill_plate_holes:
            return None, ""
        bent = self.session.bent_plate
        if bent is None:
            return None, "No plate is bent yet (step 4): the guide is made without the plate's holes."
        screw, drill = self.plate_screws()
        if drill is None:
            return None, (
                f"No drill is listed for {screw:.1f} mm screws in this plate's system: choose the "
                "screws, and the guide is made without the plate's holes until then."
            )
        return (bent.hole_centres, bent.hole_axes, drill.drill_mm), ""

    def make_guide(self) -> bool:
        """Make the cutting guide for the plan, at printing resolution, and follow
        its use: seat it, lift it off, run the blade down every slot, drive every
        screw and drill. A harvest guide and its cage are made together. Kept
        until the plan, the guide's settings or the plate change."""
        fibula = self.fibula
        if self.plan is None or fibula is None or self.surface is None:
            return False
        blade = self.blade()
        holes, why = self._plate_holes()
        drills, refused = [], []
        if holes is not None:
            centres, axes, drill_mm = holes
            drills, refused = plate_drills(self.plan, self._surface_points, centres, axes, drill_mm)
        if self.guide_kind == "harvest" and not drills:
            self.session.message.emit(
                "A cage holds the graft by the plate's holes drilled through the harvest guide, and "
                "there are none to drill: " + (why or "none of the plate's holes lands on the graft.")
            )
            return False
        kinds = ("harvest", "cage") if self.guide_kind == "harvest" else ("in_situ",)
        parts = []
        self.session.busy.emit(True)
        try:
            for kind in kinds:
                # The cage is pinned through the holes the harvest guide drilled.
                held = parts[0].guide.drills if kind == "cage" else drills
                guide = plan_guide(
                    self.plan, fibula, self._surface_points, self.guide_face,
                    blade_mm=blade.cut_mm, slot_mm=self.slot_mm, drills=held, kind=kind,
                )
                grid = guide_grid(guide, self.scan, fibula, self.threshold)
                solid = guide_field_on(guide, grid)
                mesh = guide_polydata(guide, grid, solid)
                clear = clearance_to_bone(mesh, self.surface)
                parts.append(GuidePart(kind, guide, mesh, check_guide(guide, self.plan, grid, solid, clear)))
        except ValueError as error:
            self.session.message.emit(f"The cutting guide could not be made: {error}")
            return False
        finally:
            self.session.busy.emit(False)
        self.guide_parts, self.refused_drills = parts, list(refused)
        if why:
            self.session.message.emit(why)
        self.changed.emit()
        return True

    @property
    def guide(self):
        return self.guide_parts[0].guide if self.guide_parts else None

    @property
    def guide_check(self):
        return self.guide_parts[0].check if self.guide_parts else None

    @property
    def guide_ok(self) -> bool:
        return bool(self.guide_parts) and all(part.check.ok for part in self.guide_parts)

    def guide_mesh(self):
        """The guide's parts together, as the leg view shows them."""
        meshes = [part.mesh for part in self.guide_parts]
        if len(meshes) <= 1:
            return meshes[0] if meshes else None
        from vtkmodules.vtkFiltersCore import vtkAppendPolyData

        append = vtkAppendPolyData()
        for mesh in meshes:
            append.AddInputData(mesh)
        append.Update()
        return append.GetOutput()

    # -- what the view shows -------------------------------------------------------

    def jaw_pieces_mesh(self):
        return coloured(self.pieces_in_jaw) if self.pieces_in_jaw else None

    def leg_pieces_mesh(self):
        return coloured(self.pieces_in_leg) if self.pieces_in_leg else None

    def cut_squares(self):
        return cut_faces(self.plan) if self.plan is not None else None

    def set_leg_view(self, shown: bool) -> None:
        shown = bool(shown) and self.surface is not None
        if shown == self.leg_view:
            return
        self.leg_view = shown
        self.leg_view_changed.emit()

    def end_names(self) -> tuple[str, str]:
        """What to call the defect's first and second ends: by the patient's side."""
        session = self.session
        if session.frames is None or len(session.planes) != 2:
            return "first cut", "second cut"
        planes = sorted(session.planes, key=lambda p: _arc_of(session.frames, p.origin))
        middle = self._midline_x()
        names = []
        for plane in planes:
            names.append("patient-left cut" if plane.origin[0] > middle else "patient-right cut")
        if names[0] == names[1]:
            # Both on one side: the one nearer the chin, and the one further back.
            centre = 0.5 * session.frames.length_mm
            arcs = [_arc_of(session.frames, p.origin) for p in planes]
            if abs(arcs[0] - centre) < abs(arcs[1] - centre):
                return "front cut", "back cut"
            return "back cut", "front cut"
        return names[0], names[1]


def _arc_of(frames, point) -> float:
    return float(frames.s[int(np.argmin(np.linalg.norm(frames.points - np.asarray(point), axis=1)))])
