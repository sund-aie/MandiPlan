"""Pictures for the written guide: each key with the plate on it at its stop, and the
bender's jaws, drawn off screen the way the rehearsal shows them.

The scenes are the rehearsal's own (:meth:`mandiplan.ui.session.Session.guide_scene`),
in each key's frame: along the plate on x, across it on y, and the bender's arch up z.
"""

from __future__ import annotations

import numpy as np
import vtk
from vtkmodules.util.numpy_support import vtk_to_numpy

#: The key as on screen, a light blue; the bender's jaws a see-through steel.
KEY_COLOUR = (0.45, 0.6, 0.8)
TOOL_COLOUR = (0.62, 0.64, 0.68)
TOOL_OPACITY = 0.28
PICTURE_PX = (960, 720)


def _actor(mesh, colour, opacity=1.0, specular=0.2):
    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(mesh)
    normals.SplittingOn()
    normals.ConsistencyOff()
    normals.Update()
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(normals.GetOutput())
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*colour)
    prop.SetOpacity(opacity)
    prop.SetSpecular(specular)
    prop.SetSpecularPower(30)
    return actor


#: The one off-screen window every picture is drawn in, made at the first picture and kept
#: for the life of the app. A window made and dropped per picture crashed the app on macOS:
#: Cocoa releases the window's view later, from the event loop, and the view calls back
#: into the VTK window that was already freed.
_WINDOW = None


def _window(size) -> vtk.vtkRenderWindow:
    global _WINDOW
    if _WINDOW is None:
        _WINDOW = vtk.vtkRenderWindow()
        _WINDOW.SetOffScreenRendering(1)
    _WINDOW.SetSize(int(size[0]), int(size[1]))
    return _WINDOW


def _bounds(meshes) -> np.ndarray:
    found = [np.array(m.GetBounds()).reshape(3, 2) for m in meshes if m is not None and m.GetNumberOfPoints()]
    if not found:
        return np.zeros((3, 2))
    stack = np.stack(found)
    return np.column_stack([stack[:, :, 0].min(axis=0), stack[:, :, 1].max(axis=0)])


def render_scene(parts, view: str, size=PICTURE_PX, focus=None) -> np.ndarray | None:
    """``parts`` as ``(polydata, colour, opacity)`` drawn off screen: an ``(h, w, 3)``
    image, or None if nothing could be drawn. ``view`` is "press" (from the side, a
    little above), "tray" (from above, tilted) or "plate" (three-quarters). The camera
    frames ``focus``, a list of meshes, or else everything."""
    parts = [(m, c, o) for m, c, o in parts if m is not None and m.GetNumberOfPoints()]
    if not parts:
        return None
    renderer = vtk.vtkRenderer()
    renderer.SetBackground(1.0, 1.0, 1.0)
    renderer.UseFXAAOn()
    for mesh, colour, opacity in parts:
        renderer.AddActor(_actor(mesh, colour, opacity))
    window = _window(size)
    window.AddRenderer(renderer)
    box = _bounds(focus if focus else [m for m, _, _ in parts])
    centre = box.mean(axis=1)
    camera = renderer.GetActiveCamera()
    direction = {
        "press": np.array([-0.45, -1.0, 0.32]),
        "tray": np.array([-0.35, -0.75, 1.0]),
        "plate": np.array([-0.3, -1.0, 0.45]),
    }.get(view, np.array([-0.5, -1.0, 0.6]))
    direction = direction / np.linalg.norm(direction)
    camera.SetFocalPoint(*centre)
    camera.SetPosition(*(centre + 300.0 * direction))
    camera.SetViewUp(0.0, 0.0, 1.0)
    camera.SetViewAngle(24.0)
    renderer.ResetCamera(*box.ravel())
    camera.Zoom(1.25 if view == "press" else 1.1)
    renderer.ResetCameraClippingRange()
    try:
        window.Render()
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(window)
        grab.SetInputBufferTypeToRGB()
        grab.ReadFrontBufferOff()
        grab.Update()
        image = grab.GetOutput()
        width, height, _ = image.GetDimensions()
        pixels = vtk_to_numpy(image.GetPointData().GetScalars()).reshape(height, width, -1)[::-1, :, :3]
    finally:
        window.RemoveRenderer(renderer)
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    # A blank picture means the drawing failed: none is better than an empty box.
    return pixels if int(pixels.max()) - int(pixels.min()) > 8 else None


def key_picture(solid, head, plate, plate_colour, view: str = "press", size=PICTURE_PX):
    """A key with the plate on it at its stop, and the bender's head if it has one."""
    parts = [(plate, plate_colour, 1.0), (solid, KEY_COLOUR, 1.0)]
    if head is not None:
        parts.append((head, TOOL_COLOUR, TOOL_OPACITY))
    focus = [solid] if solid is not None else [plate]
    if head is not None and view == "press":
        focus = [solid, head]
    return render_scene(parts, view, size, focus=focus)


def plate_picture(plate, plate_colour, size=PICTURE_PX):
    """The plate alone, as the bends leave it."""
    return render_scene([(plate, plate_colour, 1.0)], "plate", size)
