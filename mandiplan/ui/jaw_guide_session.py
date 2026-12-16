"""The jaw's cutting guide in the session: its settings, the guide made for the
resection's cuts and the bent plate's holes, and what following its use found.

The guide is made on the jaw as the scan has it, whole: it goes on before any
cut. It is kept until the cuts, the plate, the scan, its threshold or one of
its own settings change. A new plan of the fibula's pieces changes only how the
gap it leaves is said to meet them.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal

from ..geometry.auto_plate import SCREW
from ..geometry.fibula_guide import PREVIEW_GRID_MM, SLOT_PLAY_MM, distance_to_bone, guide_field_on
from ..geometry.jaw_guide import (
    JOINS,
    NOT_TRACED,
    PLAY_MM,
    SCREWS_PER_END,
    PlateHoles,
    check_jaw_guide,
    defect_fit,
    plan_jaw_guide,
    planning_box,
)
from ..instruments import DEFAULT_BLADE, blade_by_id, custom_blade

#: The settings that change the guide; changing one drops the guide made.
JAW_GUIDE_SETTINGS = ("blade_id", "custom_cut_mm", "slot_play_mm", "join", "drill_plate_holes", "screws_per_end")


class JawGuidePart:
    """One printed piece of the jaw's guide, its mesh, and what following its use found."""

    def __init__(self, guide, mesh, check):
        self.guide, self.mesh, self.check = guide, mesh, check

    @property
    def name(self) -> str:
        return self.guide.name


class JawGuideSession(QObject):
    changed = pyqtSignal()

    def __init__(self, session):
        super().__init__(session)
        self.session = session
        self.blade_id = DEFAULT_BLADE
        self.custom_cut_mm = 0.6
        self.slot_play_mm = SLOT_PLAY_MM
        self.join = "bar"
        self.drill_plate_holes = True
        self.screws_per_end = SCREWS_PER_END
        self.parts: list[JawGuidePart] = []
        self.plan = None
        #: Why the plate's holes were not drilled, when they were not.
        self.note = ""
        for signal in (
            session.volume_changed,
            session.surface_changed,
            session.arch_changed,
            session.resection_changed,
            session.plate_changed,
            session.mandible_changed,
        ):
            signal.connect(self.clear)
        session.fibula.plan_changed.connect(self.changed)

    # -- settings ---------------------------------------------------------------------

    def set(self, name: str, value) -> None:
        """Change one of the guide's settings; the guide made is dropped."""
        if name not in JAW_GUIDE_SETTINGS:
            raise KeyError(name)
        if name == "join" and value not in JOINS:
            raise ValueError(f"unknown way to join the jaw's guide: {value}")
        if getattr(self, name) == value:
            return
        setattr(self, name, value)
        self.clear()

    def blade(self):
        if self.blade_id == "custom":
            return custom_blade(self.custom_cut_mm)
        try:
            return blade_by_id(self.blade_id)
        except KeyError:
            return blade_by_id(DEFAULT_BLADE)

    @property
    def slot_mm(self) -> float:
        return self.blade().slot_mm(self.slot_play_mm)

    def clear(self) -> None:
        if not self.parts and self.plan is None:
            return
        self.parts, self.plan, self.note = [], None, ""
        self.changed.emit()

    # -- making it ----------------------------------------------------------------------

    def _plate_holes(self):
        """The bent plate's holes as the plan screws them, and why there are none."""
        if not self.drill_plate_holes:
            return None, ""
        session = self.session
        bent = session.bent_plate
        if bent is None:
            return None, "No plate is bent yet (step 4): the jaw's guide is made without the plate's holes."
        screw, drill = session.fibula.plate_screws()
        if drill is None:
            return None, (
                f"No drill is listed for {screw:.1f} mm screws in this plate's system: the jaw's guide is made "
                "without the plate's holes."
            )
        centres = np.asarray(bent.hole_centres, dtype=float)
        screwed = None
        verdict = session.plate_verdict
        if verdict is not None and verdict.holes and len(verdict.holes) == len(centres):
            states = {h.index: h.state for h in verdict.holes}
            screwed = np.array([states.get(i) == SCREW for i in range(len(centres))])
        asset = session.active_plate_asset
        width = float(getattr(asset, "width_mm", 0.0) or 0.0) if asset is not None else 0.0
        return PlateHoles(centres, np.asarray(bent.hole_axes, dtype=float), float(drill.drill_mm), screwed, width), ""

    def make(self) -> bool:
        """Make the guide for the resection's cuts at printing resolution, and
        follow its use: seat it, lift it off, run the blade down each slot,
        drive each screw and drill."""
        from ..render.jaw_guide_mesh import guide_polydata, jaw_guide_grid

        session = self.session
        planes = list(session.planes)
        volume = session.bone_volume
        if not planes or session.frames is None or volume is None:
            session.message.emit("Place the resection's cuts first (step 3): the jaw's guide is made for them.")
            return False
        blade = self.blade()
        holes, why = self._plate_holes()
        session.busy.emit(True)
        try:
            lo, hi = planning_box(planes, session.frames)
            bone = distance_to_bone(volume, session.threshold, lo, hi, PREVIEW_GRID_MM)
            plan = plan_jaw_guide(
                planes, session.frames, bone, blade.cut_mm, blade.body_mm, self.slot_mm, holes,
                join=self.join, screws_per_end=int(self.screws_per_end),
            )
            parts = []
            for guide in plan.parts:
                grid = jaw_guide_grid(guide, volume, session.threshold)
                solid = guide_field_on(guide, grid)
                mesh = guide_polydata(guide, grid, solid)
                parts.append(JawGuidePart(guide, mesh, check_jaw_guide(guide, grid, solid)))
        except ValueError as error:
            session.message.emit(f"The jaw's guide could not be made: {error}")
            return False
        finally:
            session.busy.emit(False)
        self.parts, self.plan, self.note = parts, plan, why
        if why:
            session.message.emit(why)
        self.changed.emit()
        return True

    # -- what it found ------------------------------------------------------------------------

    @property
    def ok(self) -> bool:
        return bool(self.parts) and all(part.check.ok for part in self.parts)

    def fit(self):
        """The gap the cuts leave, and how the fibula's planned pieces meet it."""
        if self.plan is None:
            return None
        return defect_fit(self.plan.cuts, self.session.fibula.plan)

    def lines(self) -> list[str]:
        """What following the guide's use found, piece by piece, then the gap."""
        if self.plan is None:
            return []
        out = []
        for part in self.parts:
            if len(self.parts) > 1:
                out.append(f"The {part.name}:")
            out.extend(part.check.lines())
        plays = [part.check.play.mm for part in self.parts if part.check.play is not None]
        if len(self.parts) == 2 and len(plays) == 2 and sum(plays) > PLAY_MM:
            out.append(
                f"Placed apart, each piece can land off the plan on its own: the gap between the cuts can come "
                f"out up to {sum(plays):.1f} mm longer or shorter than the fibula's pieces fill."
            )
        for hole, reason in self.plan.refused_drills:
            out.append(f"Plate hole {hole} is not drilled through the guide: it {reason}.")
        if self.plan.later_drills:
            many = len(self.plan.later_drills) > 1
            out.append(
                "Plate hole" + ("s " if many else " ") + ", ".join(map(str, self.plan.later_drills))
                + (" are" if many else " is") + " drilled through the plate once it is on."
            )
        if self.note:
            out.append(self.note)
        fit = self.fit()
        if fit is not None:
            report = self.session.report
            out.extend(fit.lines(getattr(report, "arc_length_mm", None) if report is not None else None))
        out.append(NOT_TRACED)
        return out

    def mesh(self):
        """The guide's pieces together, as the jaw view shows them."""
        meshes = [part.mesh for part in self.parts]
        if len(meshes) <= 1:
            return meshes[0] if meshes else None
        from vtkmodules.vtkFiltersCore import vtkAppendPolyData

        append = vtkAppendPolyData()
        for mesh in meshes:
            append.AddInputData(mesh)
        append.Update()
        return append.GetOutput()
