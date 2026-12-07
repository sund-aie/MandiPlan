"""Bone surface extraction, surface picking and plane clipping.

Segmentation here is threshold plus one morphological step (keep the largest
connected component).  No smoothing is applied to a scan on its own grid: a
smoothed isosurface no longer coincides with the gray-value boundary that was
thresholded, and every distance in this application is taken off that
surface.

The one exception is a volume interpolated from slices thicker than its
voxels (a medical CT's jaws, ``Volume.resampled_from_mm``). Its isosurface
steps at the slice spacing whatever the interpolation, because a nearly
horizontal edge sits at a different place in each slice and nothing between
them says where it runs; on 2 mm slices that is a ledge 2 mm high every few
millimetres along the lower border. Those ledges are the scanner's, not the
bone's, so that surface is low-pass filtered with a windowed-sinc filter,
which does not shrink it. On the 2 mm CT it was tuned on, vertices moved
0.3 mm on average and under 0.7 mm for 95 % of them, well inside the slice
spacing the scan resolves.
"""

from __future__ import annotations

import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

from ..geometry.resection import CutPlane, resected_mask
from .convert import volume_to_vtk


#: Iterations of the slice-ledge filter. Its passband is set by how much
#: coarser the slices were than the voxels (``slice_smoothing``).
SLICE_SMOOTHING_ITERATIONS = 60
#: Slices this many times the voxel size or more are filtered.
SLICE_SMOOTHING_FROM = 1.5


def slice_smoothing(volume) -> float | None:
    """Windowed-sinc passband for ``volume``'s surface; None for a volume on
    its scan's own grid. Thicker slices, relative to the voxels, take a
    lower passband: their ledges are longer."""
    ratio = float(getattr(volume, "resampled_from_mm", 0.0)) / float(np.min(volume.spacing))
    if ratio < SLICE_SMOOTHING_FROM:
        return None
    return float(np.clip(0.12 / ratio**2, 0.003, 0.1))


class SurfaceExtractor:
    """Threshold-to-isosurface pipeline, built once per volume.

    Dragging the threshold slider only changes the contour value; the volume
    is uploaded to VTK once rather than on every update.
    """

    def __init__(self, volume):
        self._image = volume_to_vtk(volume)
        self._contour = vtk.vtkFlyingEdges3D()
        self._contour.SetInputData(self._image)
        self._contour.ComputeNormalsOff()
        self._contour.ComputeGradientsOff()
        self._contour.ComputeScalarsOff()

        self._connectivity = vtk.vtkPolyDataConnectivityFilter()
        self._connectivity.SetInputConnection(self._contour.GetOutputPort())
        self._connectivity.SetExtractionModeToLargestRegion()
        # The connectivity filter drops the other pieces' triangles but keeps
        # every point of the contour: without this their points would still be
        # read as the bone's surface wherever its points are used.
        self._used = vtk.vtkCleanPolyData()
        self._used.SetInputConnection(self._connectivity.GetOutputPort())
        self._used.PointMergingOff()
        self._used.ConvertPolysToLinesOff()
        self._used.ConvertLinesToPointsOff()

        self._triangles = vtk.vtkTriangleFilter()
        self._triangles.PassLinesOff()
        self._triangles.PassVertsOff()
        last = self._triangles

        #: Passband of the slice-ledge filter, or None for none (see the
        #: module docstring).
        self.smoothing = slice_smoothing(volume)
        if self.smoothing is not None:
            self._smoother = vtk.vtkWindowedSincPolyDataFilter()
            self._smoother.SetInputConnection(last.GetOutputPort())
            self._smoother.SetNumberOfIterations(SLICE_SMOOTHING_ITERATIONS)
            self._smoother.SetPassBand(self.smoothing)
            self._smoother.BoundarySmoothingOff()
            self._smoother.FeatureEdgeSmoothingOff()
            self._smoother.NonManifoldSmoothingOn()
            self._smoother.NormalizeCoordinatesOn()
            last = self._smoother

        self._normals = vtk.vtkPolyDataNormals()
        self._normals.SetInputConnection(last.GetOutputPort())
        self._normals.SplittingOff()
        self._normals.ConsistencyOn()
        self._normals.AutoOrientNormalsOn()
        self._normals.ComputePointNormalsOn()

    def update(
        self,
        threshold: float,
        largest_component: bool = True,
        keep_fraction: float | None = None,
    ) -> vtk.vtkPolyData:
        """The isosurface at ``threshold``.

        ``largest_component`` keeps only the largest connected piece.
        ``keep_fraction`` instead keeps every piece at least that fraction of
        the largest: specks of noise go, but a mandible scanned with the mouth
        open is not thrown away for being smaller than the skull.
        """
        self._contour.SetValue(0, float(threshold))
        self._contour.Update()
        has_points = self._contour.GetOutput().GetNumberOfPoints() > 0
        if keep_fraction is not None and has_points:
            self._select_significant(keep_fraction)
            self._triangles.SetInputConnection(self._used.GetOutputPort())
        elif largest_component and has_points:
            self._connectivity.SetExtractionModeToLargestRegion()
            self._triangles.SetInputConnection(self._used.GetOutputPort())
        else:
            self._triangles.SetInputConnection(self._contour.GetOutputPort())
        self._normals.Update()
        result = vtk.vtkPolyData()
        result.DeepCopy(self._normals.GetOutput())
        return result


    def _select_significant(self, fraction: float) -> None:
        connectivity = self._connectivity
        connectivity.SetExtractionModeToAllRegions()
        connectivity.Update()
        sizes = vtk_to_numpy(connectivity.GetRegionSizes())
        connectivity.SetExtractionModeToSpecifiedRegions()
        connectivity.InitializeSpecifiedRegionList()
        if sizes.size:
            for region in np.flatnonzero(sizes >= fraction * sizes.max()):
                connectivity.AddSpecifiedRegion(int(region))


def extract_isosurface(
    volume, threshold: float, largest_component: bool = True
) -> vtk.vtkPolyData:
    """Isosurface of ``volume`` at ``threshold`` (native gray values)."""
    return SurfaceExtractor(volume).update(threshold, largest_component)


def mesh_volume_mm3(polydata: vtk.vtkPolyData) -> float:
    """Enclosed volume of a closed triangle mesh, in mm³."""
    if polydata.GetNumberOfPolys() == 0:
        return 0.0
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(polydata)
    triangles.Update()
    mass = vtk.vtkMassProperties()
    mass.SetInputData(triangles.GetOutput())
    mass.Update()
    return float(mass.GetVolume())


def _vtk_plane(plane: CutPlane, invert: bool) -> vtk.vtkPlane:
    p = vtk.vtkPlane()
    p.SetOrigin(*(float(v) for v in plane.origin))
    normal = -plane.normal if invert else plane.normal
    p.SetNormal(*(float(v) for v in normal))
    return p


def clip_closed(
    polydata: vtk.vtkPolyData, planes: list[CutPlane], keep_resected: bool
) -> vtk.vtkPolyData:
    """Clip a closed surface with cut planes and cap the openings.

    ``CutPlane.normal`` points into the fragment being removed, and
    ``vtkClipClosedSurface`` keeps the half-space the plane normal points
    into, so the resected fragment is the intersection of the planes as given
    and the retained bone needs them flipped.

    With ``keep_resected=False`` and two planes the retained bone is the union
    of the two outer pieces, which is not a single half-space intersection; it
    is produced by clipping with each plane separately and appending.
    """
    if not planes:
        return polydata

    if planes[0].reach is not None:
        return _clip_along_jaw(polydata, planes, keep_resected)

    if keep_resected:
        collection = vtk.vtkPlaneCollection()
        for plane in planes:
            collection.AddItem(_vtk_plane(plane, invert=False))
        return _clip_with_collection(polydata, collection)

    pieces = vtk.vtkAppendPolyData()
    for plane in planes:
        collection = vtk.vtkPlaneCollection()
        collection.AddItem(_vtk_plane(plane, invert=True))
        pieces.AddInputData(_clip_with_collection(polydata, collection))
    pieces.Update()
    return pieces.GetOutput()


def _clip_along_jaw(polydata: vtk.vtkPolyData, planes, keep_resected: bool) -> vtk.vtkPolyData:
    """The side of the resection asked for, with the cuts where the saw makes them.

    Each plane parts the whole surface, also where it crosses the far side of
    the arch. Each connected piece then goes wholly to the side most of it
    lies on along the jaw; the walls a plane left where both sides of it went
    the same way are taken out again, so the jaw is whole there.
    """
    cells = [polydata]
    for plane in planes:
        parted = []
        for cell in cells:
            for invert in (False, True):
                collection = vtk.vtkPlaneCollection()
                collection.AddItem(_vtk_plane(plane, invert=invert))
                parted.append(_clip_with_collection(cell, collection))
        cells = parted

    pieces = vtk.vtkAppendPolyData()
    any_piece = False
    for cell in cells:
        if cell.GetNumberOfPoints() == 0:
            continue
        connectivity = vtk.vtkPolyDataConnectivityFilter()
        connectivity.SetInputData(cell)
        connectivity.SetExtractionModeToAllRegions()
        connectivity.ColorRegionsOn()
        connectivity.Update()
        labelled = connectivity.GetOutput()
        regions = vtk_to_numpy(labelled.GetPointData().GetArray("RegionId"))
        points = vtk_to_numpy(labelled.GetPoints().GetData())
        removed = resected_mask(planes, points)
        chosen = [
            int(r) for r in np.unique(regions)
            if (removed[regions == r].mean() >= 0.5) == keep_resected
        ]
        if chosen:
            pieces.AddInputData(_without_walls(_regions(labelled, chosen), planes))
            any_piece = True
    if not any_piece:
        return vtk.vtkPolyData()
    pieces.Update()
    clean = vtk.vtkCleanPolyData()
    clean.SetInputConnection(pieces.GetOutputPort())
    clean.ToleranceIsAbsoluteOn()
    clean.SetAbsoluteTolerance(1e-4)
    clean.ConvertLinesToPointsOff()
    clean.ConvertPolysToLinesOff()
    clean.ConvertStripsToPolysOff()
    clean.Update()
    out = vtk.vtkPolyData()
    out.ShallowCopy(clean.GetOutput())
    return out


def _without_walls(piece: vtk.vtkPolyData, planes) -> vtk.vtkPolyData:
    """``piece`` without the faces on a plane where both sides of it are the
    same part of the jaw."""
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputData(piece)
    triangles.Update()
    tri = triangles.GetOutput()
    if tri.GetNumberOfCells() == 0:
        return tri
    points = vtk_to_numpy(tri.GetPoints().GetData())
    faces = vtk_to_numpy(tri.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    corners = points[faces]
    drop = np.zeros(len(faces), dtype=bool)
    for plane in planes:
        on_plane = np.abs((corners - plane.origin) @ plane.normal).max(axis=1) < 1e-4
        if not on_plane.any():
            continue
        centres = corners[on_plane].mean(axis=1)
        step = 0.05 * plane.normal
        wall = resected_mask(planes, centres + step) == resected_mask(planes, centres - step)
        drop[np.flatnonzero(on_plane)[wall]] = True
    if not drop.any():
        return tri
    kept = vtk.vtkPolyData()
    kept.SetPoints(tri.GetPoints())
    cells = vtk.vtkCellArray()
    for a, b, c in faces[~drop]:
        cells.InsertNextCell(3)
        cells.InsertCellPoint(int(a))
        cells.InsertCellPoint(int(b))
        cells.InsertCellPoint(int(c))
    kept.SetPolys(cells)
    return kept


def _regions(labelled: vtk.vtkPolyData, regions) -> vtk.vtkPolyData:
    """The cells of ``labelled`` whose points belong to ``regions``."""
    out = vtk.vtkAppendPolyData()
    for region in regions:
        threshold = vtk.vtkThreshold()
        threshold.SetInputData(labelled)
        threshold.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "RegionId")
        threshold.SetLowerThreshold(float(region) - 0.5)
        threshold.SetUpperThreshold(float(region) + 0.5)
        threshold.SetThresholdFunction(vtk.vtkThreshold.THRESHOLD_BETWEEN)
        surface = vtk.vtkDataSetSurfaceFilter()
        surface.SetInputConnection(threshold.GetOutputPort())
        surface.Update()
        out.AddInputData(surface.GetOutput())
    if not regions:
        return vtk.vtkPolyData()
    out.Update()
    return out.GetOutput()


def _clip_with_collection(
    polydata: vtk.vtkPolyData, collection: vtk.vtkPlaneCollection
) -> vtk.vtkPolyData:
    clip = vtk.vtkClipClosedSurface()
    clip.SetInputData(polydata)
    clip.SetClippingPlanes(collection)
    clip.GenerateFacesOn()
    clip.TriangulationErrorDisplayOff()
    clip.Update()
    return clip.GetOutput()


def reflect_polydata(polydata: vtk.vtkPolyData, plane) -> vtk.vtkPolyData:
    """Reflect a surface in a :class:`~mandiplan.geometry.mirror.MidSagittalPlane`.

    Reflection reverses handedness, so the triangles are re-wound afterwards
    and the normals recomputed; otherwise the mirrored graft renders inside-out
    and its enclosed volume comes out negative.
    """
    n = np.asarray(plane.normal, dtype=float)
    p = np.asarray(plane.point, dtype=float)
    matrix = vtk.vtkMatrix4x4()
    householder = np.eye(3) - 2.0 * np.outer(n, n)
    translation = 2.0 * np.dot(p, n) * n
    for r in range(3):
        for c in range(3):
            matrix.SetElement(r, c, float(householder[r, c]))
        matrix.SetElement(r, 3, float(translation[r]))

    transform = vtk.vtkTransform()
    transform.SetMatrix(matrix)
    filt = vtk.vtkTransformFilter()
    filt.SetTransform(transform)
    filt.SetInputData(polydata)
    filt.Update()

    reverse = vtk.vtkReverseSense()
    reverse.SetInputData(filt.GetPolyDataOutput())
    reverse.ReverseCellsOn()
    reverse.ReverseNormalsOn()
    reverse.Update()

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(reverse.GetOutput())
    normals.SplittingOff()
    normals.ConsistencyOn()
    normals.AutoOrientNormalsOn()
    normals.Update()
    return normals.GetOutput()


class SurfaceProjector:
    """Projects arbitrary world points onto the bone surface, with normals."""

    def __init__(self, polydata: vtk.vtkPolyData):
        self.polydata = polydata
        self.locator = vtk.vtkCellLocator()
        self.locator.SetDataSet(polydata)
        self.locator.BuildLocator()
        normals = polydata.GetPointData().GetNormals()
        self._normals = normals
        self._point_locator = None
        self._ray_tree = None

    def footprint_normal(self, point, radius_mm: float) -> np.ndarray:
        """The bone's outward normal averaged over a plate-sized patch.

        A plate does not rest on one vertex of the bone surface but on the
        patch under its footprint. On a real scan the surface is rough at the
        scale of a voxel, and a single-vertex normal swings by tens of degrees
        from one click to the next; a plane fitted to the patch is what the
        plate actually lies against.
        """
        closest, normal = self.project(point)
        if self._point_locator is None:
            self._point_locator = vtk.vtkStaticPointLocator()
            self._point_locator.SetDataSet(self.polydata)
            self._point_locator.BuildLocator()
        ids = vtk.vtkIdList()
        self._point_locator.FindPointsWithinRadius(float(radius_mm), closest, ids)
        if ids.GetNumberOfIds() < 6:
            return normal
        patch = np.array([self.polydata.GetPoint(ids.GetId(i)) for i in range(ids.GetNumberOfIds())])
        if self._normals is not None:
            # Only the side of the bone the click is on: a thin plate of bone
            # has its far face inside the radius too.
            facing = np.array(
                [self._normals.GetTuple3(ids.GetId(i)) for i in range(ids.GetNumberOfIds())]
            )
            same_side = facing @ normal > 0.3
            if same_side.sum() >= 6:
                patch = patch[same_side]
        centred = patch - patch.mean(axis=0)
        _, vectors = np.linalg.eigh(centred.T @ centred)
        fitted = vectors[:, 0]
        return fitted if fitted @ normal >= 0 else -fitted

    def through_bone(self, point, direction, reach_mm: float = 30.0) -> float:
        """Bone along a line from ``point``, first surface to last, mm; NaN if none.

        The far side of the jaw counts, the marrow between included, as a screw
        goes through both cortices. The far side of the arch is out of reach.
        """
        if self._ray_tree is None:
            self._ray_tree = vtk.vtkOBBTree()
            self._ray_tree.SetDataSet(self.polydata)
            self._ray_tree.BuildLocator()
        start = np.asarray(point, dtype=float)
        direction = np.asarray(direction, dtype=float)
        hits = vtk.vtkPoints()
        self._ray_tree.IntersectWithLine(
            [float(v) for v in start], [float(v) for v in start + reach_mm * direction], hits, None
        )
        count = hits.GetNumberOfPoints()
        if count == 0:
            return float("nan")
        along = sorted(float((np.array(hits.GetPoint(i)) - start) @ direction) for i in range(count))
        # A jump this wide is soft tissue, and what lies past it another bone.
        last = along[0]
        for value in along[1:]:
            if value - last > 12.0:
                break
            last = value
        return last - along[0]

    def project(self, point) -> tuple[np.ndarray, np.ndarray]:
        """Closest point on the surface and the interpolated outward normal."""
        closest = [0.0, 0.0, 0.0]
        cell_id = vtk.reference(-1)
        sub_id = vtk.reference(0)
        dist2 = vtk.reference(0.0)
        self.locator.FindClosestPoint(
            [float(v) for v in point], closest, cell_id, sub_id, dist2
        )
        closest = np.asarray(closest, dtype=float)
        return closest, self._normal_at(int(cell_id), closest)

    def _normal_at(self, cell_id: int, point: np.ndarray) -> np.ndarray:
        cell = self.polydata.GetCell(cell_id)
        ids = [cell.GetPointId(i) for i in range(cell.GetNumberOfPoints())]
        pts = np.array([self.polydata.GetPoint(i) for i in ids])
        if self._normals is not None and len(ids) == 3:
            weights = _barycentric(pts, point)
            normals = np.array([self._normals.GetTuple3(i) for i in ids])
            n = weights @ normals
        else:
            n = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        length = np.linalg.norm(n)
        return n / length if length > 0 else np.array([0.0, 0.0, 1.0])


def _barycentric(triangle: np.ndarray, point: np.ndarray) -> np.ndarray:
    a, b, c = triangle
    v0, v1, v2 = b - a, c - a, point - a
    d00 = np.dot(v0, v0)
    d01 = np.dot(v0, v1)
    d11 = np.dot(v1, v1)
    d20 = np.dot(v2, v0)
    d21 = np.dot(v2, v1)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-20:
        return np.array([1.0, 0.0, 0.0])
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    return np.array([1.0 - v - w, v, w])
