"""Distal cutting changes the solid and the actual holes, without changing stock."""
import numpy as np
import pytest

from mandiplan.plate_assets import asset_by_id, load_assets, load_asset_mesh
from mandiplan.render.plate_trim import trim_stock


@pytest.mark.parametrize("stock", [
    "levelone-reconstruction-plate-2-7-3-straight-n-0-8h",
    "medartis-modus2-1-5-anatomical-lcl-6-19-6-31h",
    "synthes-angled-square-left-24h",
    next(a.id for a in load_assets() if a.brand == "KLS Martin LevelOne" and a.hole_count >= 18),
])
def test_cut_stock_retains_full_proximal_holes_and_is_closed(stock):
    original = asset_by_id(stock)
    count = original.hole_count // 2
    active, mesh = trim_stock(original, count)
    assert np.array_equal(active.hole_centres_mm, original.hole_centres_mm[:count])
    assert 0 < active.length_mm < original.length_mm
    assert active.hole_count == count
    # Every retained hole is still a through-hole: genus counts handles.
    edges = np.sort(np.vstack([mesh.triangles[:, [0, 1]], mesh.triangles[:, [1, 2]],
                               mesh.triangles[:, [2, 0]]]), axis=1)
    unique, incidences = np.unique(edges, axis=0, return_counts=True)
    assert np.all(incidences == 2)
    assert len(mesh.points) - len(unique) + len(mesh.triangles) == 2 - 2 * count
    assert len(load_asset_mesh(original).triangles) > len(mesh.triangles)


def test_stock_can_be_cut_at_either_end_or_both():
    original = asset_by_id("levelone-reconstruction-plate-2-7-3-straight-n-0-12h")
    for first, count in ((3, 9), (2, 6)):
        active, mesh = trim_stock(original, count, first)
        assert np.array_equal(active.hole_centres_mm, original.hole_centres_mm[first : first + count])
        assert active.hole_count == count
        edges = np.sort(np.vstack([mesh.triangles[:, [0, 1]], mesh.triangles[:, [1, 2]],
                                   mesh.triangles[:, [2, 0]]]), axis=1)
        unique, incidences = np.unique(edges, axis=0, return_counts=True)
        assert np.all(incidences == 2), "still closed"
        assert len(mesh.points) - len(unique) + len(mesh.triangles) == 2 - 2 * count
        # Nothing of the cut holes is left.
        for gone in np.vstack([original.hole_centres_mm[:first], original.hole_centres_mm[first + count :]]):
            assert np.linalg.norm(mesh.points - gone, axis=1).min() > 0.5 * original.hole_pitch_mm - 0.5
    cut_one_end = trim_stock(original, 6, 0)[0]
    cut_both = trim_stock(original, 6, 2)[0]
    # A cut end is half a pitch past its hole; the maker's end is the lobe's radius.
    assert cut_both.length_mm == pytest.approx(
        cut_one_end.length_mm + 0.5 * (original.hole_pitch_mm - original.width_mm), abs=1e-6
    )
    with pytest.raises(ValueError):
        trim_stock(original, 11, 3)


def test_actual_jaw_projection_corrects_path_standoff_and_keeps_pitch():
    from mandiplan.geometry.plate_bend import seat_plate_chain
    from mandiplan.render.surface import SurfaceProjector
    import vtk
    # Deliberately hand the fitter a bad path proxy: it floats 1.2 mm above
    # a known flat jaw surface. Every retained stock hole must seat on bone.
    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(-50, -25, 0)
    plane.SetPoint1(50, -25, 0)
    plane.SetPoint2(-50, 25, 0)
    plane.SetXResolution(20)
    plane.SetYResolution(10)
    tri = vtk.vtkTriangleFilter()
    tri.SetInputConnection(plane.GetOutputPort())
    tri.Update()
    projector = SurfaceProjector(tri.GetOutput())
    stock = np.column_stack([np.arange(6) * 8., np.zeros((6, 2))])
    up = np.tile([0., 0., 1.], (6, 1))
    path = stock + [0., 0., 2.9]   # desired midplane = 1.2 + 0.5 mm
    centres, axes = seat_plate_chain(projector, path, up, np.full(5, 8.), 2.4, .5, 8.)
    np.testing.assert_allclose(centres[:,2], 1.7, atol=.03)
    np.testing.assert_allclose(np.linalg.norm(np.diff(centres, axis=0),axis=1), 8., atol=.01)
    np.testing.assert_allclose(axes, up, atol=.001)


def _rippled_jaw(amplitude):
    """A curved jaw whose surface carries a ripple shorter than a hole pitch."""
    import vtk
    from vtkmodules.util.numpy_support import numpy_to_vtk

    theta = np.radians(np.arange(-50, 50.01, 0.5))
    heights = np.arange(-15.0, 15.01, 0.5)
    tt, hh = np.meshgrid(theta, heights)
    radius = 50.0 + amplitude * np.sin(2 * np.pi * (50.0 * tt) / 5.0)
    grid = np.column_stack([(radius * np.sin(tt)).ravel(), (radius * np.cos(tt)).ravel(), hh.ravel()])
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(grid, deep=True))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    cells = vtk.vtkCellArray()
    nx = len(theta)
    for row in range(len(heights) - 1):
        for col in range(nx - 1):
            a = row * nx + col
            cells.InsertNextCell(3, [a, a + 1, a + nx])
            cells.InsertNextCell(3, [a + 1, a + nx + 1, a + nx])
    mesh.SetPolys(cells)
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(mesh)
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()
    normals.Update()
    return normals.GetOutput()


def test_a_plate_on_a_rough_jaw_is_fair_exactly_spaced_and_seated():
    """The bone's texture must not reach the plate; its form must."""
    from mandiplan.geometry.plate_bend import seat_plate_chain
    from mandiplan.render.surface import SurfaceProjector

    projector = SurfaceProjector(_rippled_jaw(0.4))
    # A hand-drawn route: seven clicks scattered across the bone by a millimetre.
    t = np.radians(np.linspace(-40, 40, 7))
    scatter = np.array([0.0, 1.0, -1.0, 1.0, -1.0, 1.0, 0.0])
    path = np.column_stack([50 * np.sin(t), 50 * np.cos(t), scatter])
    normals = np.column_stack([np.sin(t), np.cos(t), np.zeros(7)])
    spacing = np.full(9, 8.0)
    centres, axes = seat_plate_chain(projector, path, normals, spacing, 2.4, 0.5, 8.0)

    np.testing.assert_allclose(np.linalg.norm(np.diff(centres, axis=0), axis=1), 8.0, atol=1e-3)
    # Neighbouring holes turn together, by what the jaw's own curve asks: 8 mm
    # on a 50 mm radius is about 9 degrees, not the tens a ripple would give.
    turns = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", axes[:-1], axes[1:]), -1, 1)))
    assert turns.max() < 12.0
    # The scatter across the bone is gone.
    assert np.ptp(centres[:, 2]) < 0.8
    # No hole is in the bone, and none stands off it by more than the ripple.
    radii = np.hypot(centres[:, 0], centres[:, 1])
    assert radii.min() > 50.0 + 1.2
    assert radii.max() < 50.0 + 1.2 + 0.5 + 1.2


def test_plate_holes_past_the_drawn_route_still_follow_the_jaw():
    from mandiplan.geometry.plate_bend import seat_plate_chain
    from mandiplan.render.surface import SurfaceProjector

    projector = SurfaceProjector(_rippled_jaw(0.0))
    t = np.radians(np.array([-10.0, 0.0, 10.0]))
    path = np.column_stack([50 * np.sin(t), 50 * np.cos(t), np.zeros(3)])
    normals = np.column_stack([np.sin(t), np.cos(t), np.zeros(3)])
    centres, _ = seat_plate_chain(projector, path, normals, np.full(7, 8.0), 2.4, 0.5, 8.0)
    radii = np.hypot(centres[:, 0], centres[:, 1])
    np.testing.assert_allclose(radii, 50.0 + 1.7, atol=0.4)


@pytest.mark.parametrize("degrees", [(-37.3, 41.9), (-35.0, 35.0), (-30.2, 44.6)])
def test_a_plate_is_seated_the_same_whichever_end_is_hole_1(degrees):
    """A straight, evenly spaced plate turned end for end lies on the same places: only its
    holes' numbers change. Laid from one end the route's samples, and so the middle the
    holes are centred on, moved with the end counted from: on a real jaw the same plate
    came out up to 0.35 mm and 1.9 degrees apart, and a hole near the edge of good bone
    landed on either side of it."""
    from mandiplan.geometry.plate import fair_plate_path
    from mandiplan.geometry.plate_bend import seat_plate_chain
    from mandiplan.render.surface import SurfaceProjector

    projector = SurfaceProjector(_rippled_jaw(0.4))
    # A route as the plan lays one: dense along the jaw, not a whole number of mm long.
    t = np.radians(np.linspace(*degrees, 140))
    route = np.column_stack([50.0 * np.sin(t), 50.0 * np.cos(t), 0.3 * np.sin(3 * t)])
    outward = np.column_stack([np.sin(t), np.cos(t), np.zeros_like(t)])
    spacing = np.full(9, 7.955)
    path, normals = fair_plate_path(route, outward, smoothing_mm=0.5)
    back_path, back_normals = fair_plate_path(route[::-1], outward[::-1], smoothing_mm=0.5)
    np.testing.assert_allclose(back_path[::-1], path, atol=1e-6)
    centres, axes = seat_plate_chain(projector, path, normals, spacing, 3.0, 0.5, 7.84, hold_course_across=True)
    back, back_axes = seat_plate_chain(
        projector, back_path, back_normals, spacing, 3.0, 0.5, 7.84, hold_course_across=True
    )
    np.testing.assert_allclose(back[::-1], centres, atol=1e-4)
    np.testing.assert_allclose(back_axes[::-1], axes, atol=1e-5)
