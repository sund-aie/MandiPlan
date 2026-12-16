"""The calf's arteries and the skin's perforators, drawn in the leg's view.

Each artery is a tube along its line, as wide as its lumen, in its own colour;
where it is not seen the tube breaks. Each perforator is a small ball where it
leaves the septum behind the fibula, inside a faint one as big as the distance
it may be off.
"""

from __future__ import annotations

import numpy as np
import vtk
from vtkmodules.util.numpy_support import numpy_to_vtk

#: The arteries' colours, 0 to 255: the peroneal, taken with the graft, red.
ARTERY_COLOURS = {
    "peroneal": (205, 45, 45),
    "anterior tibial": (230, 140, 40),
    "posterior tibial": (150, 70, 175),
    "": (150, 150, 150),
}
#: The perforators', 0 to 1.
PERFORATOR_COLOUR = (0.16, 0.59, 0.84)


def arteries_polydata(found) -> vtk.vtkPolyData | None:
    """The arteries of a ``LegArteries``, as coloured tubes; None if there are none."""
    if found is None or not found.arteries:
        return None
    append = vtk.vtkAppendPolyData()
    for name, artery in found.arteries.items():
        for stretch in _stretches(artery):
            if len(stretch) < 2:
                continue
            append.AddInputData(_tube(artery.points[stretch], artery.radius_mm[stretch], ARTERY_COLOURS.get(name)))
    if append.GetTotalNumberOfInputConnections() == 0:
        return None
    append.Update()
    out = vtk.vtkPolyData()
    out.ShallowCopy(append.GetOutput())
    return out


def _stretches(artery) -> list[np.ndarray]:
    """The runs of an artery's points between the gaps it is not seen along."""
    cuts = [0]
    for low, _high in artery.gaps:
        k = int(np.searchsorted(artery.s, low, side="right"))
        if 0 < k < len(artery.s):
            cuts.append(k)
    cuts.append(len(artery.s))
    cuts = sorted(set(cuts))
    return [np.arange(a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def _tube(points: np.ndarray, radii: np.ndarray, colour) -> vtk.vtkPolyData:
    line = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.ascontiguousarray(points, dtype=float), deep=True))
    line.SetPoints(vtk_points)
    cell = vtk.vtkCellArray()
    cell.InsertNextCell(len(points))
    for k in range(len(points)):
        cell.InsertCellPoint(k)
    line.SetLines(cell)
    radius = numpy_to_vtk(np.asarray(radii, dtype=float), deep=True)
    radius.SetName("radius")
    line.GetPointData().AddArray(radius)
    line.GetPointData().SetActiveScalars("radius")
    tube = vtk.vtkTubeFilter()
    tube.SetInputData(line)
    tube.SetNumberOfSides(12)
    tube.SetVaryRadiusToVaryRadiusByAbsoluteScalar()
    tube.CappingOn()
    tube.Update()
    out = tube.GetOutput()
    colours = np.tile(np.array(colour, dtype=np.uint8), (out.GetNumberOfPoints(), 1))
    array = numpy_to_vtk(colours, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    array.SetName("Colors")
    out.GetPointData().SetScalars(array)
    return out


def perforators_polydata(points, radius_mm: float = 1.5) -> vtk.vtkPolyData | None:
    """A small ball at each perforator; with ``radius_mm`` its spread, the faint
    ball round it, drawn see-through."""
    if not len(points):
        return None
    append = vtk.vtkAppendPolyData()
    radii = np.broadcast_to(np.asarray(radius_mm, dtype=float), (len(points),))
    for point, radius in zip(points, radii):
        ball = vtk.vtkSphereSource()
        ball.SetCenter(*np.asarray(point, dtype=float))
        ball.SetRadius(float(radius))
        ball.SetThetaResolution(16)
        ball.SetPhiResolution(12)
        append.AddInputConnection(ball.GetOutputPort())
    append.Update()
    out = vtk.vtkPolyData()
    out.ShallowCopy(append.GetOutput())
    return out
