"""Marquee and lasso Segment Editor effect for imzDesk images.

Draw a shape on the MSI and its pixels get the selected class (Shift at the
start removes them from it instead). The shape is the ``Shape`` parameter:

- ``rectangle`` / ``ellipse`` (marquee): drag across the pixels; Ctrl keeps it
  square or round;
- ``freehand`` (lasso): drag around the region; releasing closes it;
- ``polygon`` (polygonal lasso): click the corners; double-click, Enter or a
  click on the first corner closes it;
- ``magnetic`` (magnetic lasso): click on an edge, then move along it; the
  outline snaps to the edges of the displayed image and fastens itself as it
  goes. Clicking fastens it by hand; double-click, Enter or a click on the
  first point closes it.

Backspace or Delete removes the last corner or fastening point, Esc drops the
shape. While drawing, the pixels that will change are shown filled: a pixel
counts when its centre is inside the shape. The image's crop is respected, and
locked classes keep their pixels.
"""

from __future__ import annotations

import logging

import numpy as np
import qt
import vtk
from ImzDeskWidgets.effects import apply_mask, imzdesk_logic, segment_color
from SegmentEditorEffects import AbstractScriptedSegmentEditorEffect
from slicer.i18n import tr as _
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

log = logging.getLogger(__name__)

EFFECT_NAME = "Selection"
SHAPES = ("rectangle", "ellipse", "freehand", "polygon", "magnetic")
DRAGGED = ("rectangle", "ellipse", "freehand")
CLOSE_DISTANCE = 8  # display pixels from the first point that close a lasso
FILL_OPACITY = 0.45
REMOVE_FILL = (0.0, 0.0, 0.0)


class SelectionEffect(AbstractScriptedSegmentEditorEffect):
    """Label the pixels inside a rectangle, an ellipse or a lasso outline."""

    def __init__(self, scriptedEffect):
        scriptedEffect.name = EFFECT_NAME
        scriptedEffect.title = _("Selection")
        scriptedEffect.perSegment = True
        scriptedEffect.requireSegments = True
        AbstractScriptedSegmentEditorEffect.__init__(self, scriptedEffect)
        self.previews = {}  # slice widget -> (fill actor, fill data, outline actor, outline data)
        self.logic = None  # the imzDesk logic, set by the Labels page (else the module panel's)
        self.panning = False  # the right button is down: the view pans, the shape waits
        self._reset()

    def clone(self):
        import qSlicerSegmentationsEditorEffectsPythonQt as effects

        cloned = effects.qSlicerSegmentEditorScriptedEffect(None)
        cloned.setPythonSource(__file__.replace("\\", "/"))
        return cloned

    def icon(self):
        return qt.QIcon()

    def helpText(self):
        return _(
            "<html>Draw a rectangle, an ellipse or a lasso outline to label its pixels.</html>"
        )

    def setupOptionsFrame(self):
        pass

    def setMRMLDefaults(self):
        self.scriptedEffect.setParameterDefault("Shape", "rectangle")

    def shape(self) -> str:
        shape = self.scriptedEffect.parameter("Shape")
        return shape if shape in SHAPES else "rectangle"

    def deactivate(self):
        self.cancel()
        for widget, (fill, _fd, outline, _od) in self.previews.items():
            self.scriptedEffect.removeActor2D(widget, fill)
            self.scriptedEffect.removeActor2D(widget, outline)
        self.previews = {}

    # -- state -----------------------------------------------------------------------------
    def _reset(self) -> None:
        self.active = None  # shape being drawn
        self.view = None  # slice widget it is drawn in
        self.remove = False
        self.start = None  # (y, x) where a marquee drag began
        self.current = None  # (y, x) of the cursor
        self.square = False
        self.points = []  # lasso outline, (y, x)
        self.anchors = []  # magnetic: indices of the fastening points in ``points``
        self.wire = None
        self.wire_path = None  # magnetic: live wire from the last anchor to the cursor

    def drawing(self) -> bool:
        """Whether a shape is being drawn."""
        return self.active is not None

    def cancel(self) -> bool:
        """Drop the shape being drawn; ``False`` if there was none."""
        if not self.drawing():
            return False
        view = self.view
        self._reset()
        self._hide(view)
        return True

    def finish(self) -> bool:
        """Close the shape being drawn and label its pixels; ``False`` if there was none."""
        if not self.drawing():
            return False
        shape, view, remove = self.active, self.view, self.remove
        try:
            mask = self.mask(closing=True)
        except Exception:
            log.exception("selection failed")
            mask = None
        self._reset()
        self._hide(view)
        source = self.source()
        logic = self.logic or imzdesk_logic()
        if mask is None or source is None or logic is None or logic.image is None:
            return True
        mask &= logic.image.crop_mask
        if mask.any():
            apply_mask(self.scriptedEffect, source, mask, remove)
        log.debug("%s selection: %d pixels", shape, int(mask.sum()))
        return True

    def undo_point(self) -> bool:
        """Remove the last corner (polygon) or fastening point (magnetic)."""
        if self.active == "polygon" and self.points:
            self.points.pop()
            if not self.points:
                return self.cancel()
        elif self.active == "magnetic" and self.anchors:
            self.anchors.pop()
            if not self.anchors:
                return self.cancel()
            # back to the previous fastening point
            self.points = self.points[: self.anchors[-1] + 1]
            self.wire.set_anchor(self.points[-1])
            self._follow(self.current)
        else:
            return False
        self._show()
        return True

    def source(self):
        """The MSI raster as the editor sees it (built from the source volume when the
        editor has not prepared it yet, e.g. before any view was used)."""
        source = self.scriptedEffect.sourceVolumeImageData()
        if source is not None:
            return source
        node = self.scriptedEffect.parameterSetNode()
        volume = node.GetSourceVolumeNode() if node is not None else None
        if volume is None or volume.GetImageData() is None:
            return None
        import slicer

        source = slicer.vtkOrientedImageData()
        source.SetExtent(volume.GetImageData().GetExtent())
        m = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(m)
        source.SetImageToWorldMatrix(m)
        return source

    def raster_shape(self) -> tuple[int, int]:
        ext = self.source().GetExtent()
        return ext[3] - ext[2] + 1, ext[1] - ext[0] + 1

    def mask(self, closing: bool = False) -> np.ndarray | None:
        """The pixels the shape covers (``closing``: as it will be applied)."""
        from ImzDeskLib import selection as sel

        shape = self.raster_shape()
        if self.active in ("rectangle", "ellipse"):
            span = sel.box(self.start, self.current, shape, square=self.square)
            fn = sel.rectangle_mask if self.active == "rectangle" else sel.ellipse_mask
            return fn(shape, span)
        if self.active == "freehand":
            return sel.polygon_mask(shape, self.points)
        if self.active == "polygon":
            pts = self.points if closing or self.current is None else [*self.points, self.current]
            return sel.polygon_mask(shape, pts)
        if self.active == "magnetic":
            return sel.lasso_mask(shape, self._magnetic_outline(closing), include_path=True)
        return None

    def _magnetic_outline(self, closing: bool) -> np.ndarray:
        pts = np.asarray(self.points, dtype=np.float64).reshape(-1, 2)
        if self.wire_path is not None and len(self.wire_path) > 1:
            pts = np.concatenate([pts, self.wire_path[1:]])
        if closing and len(pts) > 2:
            # close along the edges too: from the last point back to the first
            self.wire.set_anchor(tuple(int(v) for v in pts[-1]))
            back = self.wire.path_to(tuple(int(v) for v in pts[0]))
            pts = np.concatenate([pts, back[1:]])
        return pts

    def _follow(self, p) -> None:
        """Magnetic: the live wire to ``p``, fastening its start once it is long."""
        from ImzDeskLib.selection import clamp, cool

        if p is None:
            self.wire_path = None
            return
        target = clamp(p, self.raster_shape())
        path = self.wire.path_to(target)
        k = cool(path)
        while k:
            self.points += [tuple(int(v) for v in q) for q in path[1 : k + 1]]
            self.anchors.append(len(self.points) - 1)
            self.wire.set_anchor(self.points[-1])
            path = self.wire.path_to(target)
            k = cool(path)
        self.wire_path = path

    # -- interaction -----------------------------------------------------------------------
    def processInteractionEvents(self, callerInteractor, eventId, viewWidget):
        if viewWidget.className() != "qMRMLSliceWidget":
            return False
        if self.drawing() and viewWidget is not self.view:
            return False
        source = self.source()
        logic = self.logic or imzdesk_logic()
        if source is None or logic is None or logic.image is None:
            return False
        xy = callerInteractor.GetEventPosition()
        if eventId in (
            vtk.vtkCommand.RightButtonPressEvent,
            vtk.vtkCommand.RightButtonReleaseEvent,
        ):
            self.panning = eventId == vtk.vtkCommand.RightButtonPressEvent
            return False  # the view pans
        try:
            if eventId == vtk.vtkCommand.LeftButtonPressEvent:
                if callerInteractor.GetAltKey():
                    return False
                return self._press(xy, viewWidget, callerInteractor.GetShiftKey(), logic)
            if eventId == vtk.vtkCommand.LeftButtonDoubleClickEvent:
                if self.active in ("polygon", "magnetic"):
                    self.finish()
                    return True
                return self.drawing()
            if eventId == vtk.vtkCommand.MouseMoveEvent and self.drawing() and not self.panning:
                return self._move(xy, viewWidget, callerInteractor.GetControlKey())
            if eventId == vtk.vtkCommand.LeftButtonReleaseEvent and self.active in DRAGGED:
                self.current = self.to_yx(xy, viewWidget)
                self.finish()
                return True
            if eventId == vtk.vtkCommand.KeyPressEvent and self.drawing():
                key = callerInteractor.GetKeySym()
                if key in ("BackSpace", "Delete"):
                    return self.undo_point()
                if key in ("Return", "KP_Enter"):
                    return self.finish()
                if key == "Escape":
                    return self.cancel()
        except Exception:
            log.exception("selection failed")
            self.cancel()
            return True
        return False

    def _press(self, xy, view, shift: bool, logic) -> bool:
        from ImzDeskLib.selection import LiveWire, clamp, edge_cost

        p = self.to_yx(xy, view)
        if not self.drawing():
            shape = self.shape()
            confirmed = self.scriptedEffect.confirmCurrentSegmentVisible()
            if confirmed in (
                self.scriptedEffect.NotConfirmed,
                self.scriptedEffect.ConfirmedWithDialog,
            ):
                return True
            self._reset()
            self.active, self.view, self.remove = shape, view, shift
            self.current = p
            if shape in ("rectangle", "ellipse"):
                self.start = p
            elif shape in ("freehand", "polygon"):
                self.points = [p]
            else:
                anchor = clamp(p, self.raster_shape())
                self.wire = LiveWire(edge_cost(logic.displayed_values(view)))
                self.wire.set_anchor(anchor)
                self.points, self.anchors = [anchor], [0]
                self._follow(p)
            self._show()
            return True
        if self.active not in ("polygon", "magnetic"):
            return True
        if len(self.points) > 2 and self._near_start(xy, view):
            return self.finish()
        if self.active == "polygon":
            self.points.append(p)
        else:
            self._follow(p)
            if self.wire_path is not None and len(self.wire_path) > 1:
                self.points += [tuple(int(v) for v in q) for q in self.wire_path[1:]]
                self.anchors.append(len(self.points) - 1)
                self.wire.set_anchor(self.points[-1])
                self.wire_path = None
        self._show()
        return True

    def _move(self, xy, view, ctrl: bool) -> bool:
        p = self.to_yx(xy, view)
        self.current = p
        if self.active in ("rectangle", "ellipse"):
            self.square = ctrl
        elif self.active == "freehand":
            last = self.points[-1]
            if abs(p[0] - last[0]) + abs(p[1] - last[1]) < 0.25:
                return True
            self.points.append(p)
        elif self.active == "magnetic":
            self._follow(p)
        self._show()
        return self.active in DRAGGED

    def _near_start(self, xy, view) -> bool:
        first = self.to_xy(np.array([self.points[0]], dtype=np.float64), view)[0]
        return np.hypot(first[0] - xy[0], first[1] - xy[1]) <= CLOSE_DISTANCE

    def processViewNodeEvents(self, callerViewNode, eventId, viewWidget):
        if self.drawing() and viewWidget is self.view:
            self._show()  # panned or zoomed: redraw at the new place

    # -- coordinates -----------------------------------------------------------------------
    def _matrices(self, view):
        source = self.source()
        m = vtk.vtkMatrix4x4()
        source.GetImageToWorldMatrix(m)
        ijk_to_ras = np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)])
        x = view.sliceLogic().GetSliceNode().GetXYToRAS()
        xy_to_ras = np.array([[x.GetElement(r, c) for c in range(4)] for r in range(4)])
        return source.GetExtent(), ijk_to_ras, xy_to_ras

    def to_yx(self, xy, view) -> tuple[float, float]:
        """Display position → MSI ``(y, x)``, continuous (pixel centres at integers)."""
        ext, ijk_to_ras, xy_to_ras = self._matrices(view)
        ras = xy_to_ras @ np.array([xy[0], xy[1], 0.0, 1.0])
        i, j, _k, _w = np.linalg.solve(ijk_to_ras, ras)
        return float(j - ext[2]), float(i - ext[0])

    def to_xy(self, yx: np.ndarray, view) -> np.ndarray:
        """MSI ``(n, 2)`` ``(y, x)`` → display ``(n, 2)`` ``(x, y)``."""
        ext, ijk_to_ras, xy_to_ras = self._matrices(view)
        n = len(yx)
        ijk = np.stack([yx[:, 1] + ext[0], yx[:, 0] + ext[2], np.full(n, ext[4]), np.ones(n)])
        xy = np.linalg.solve(xy_to_ras, ijk_to_ras @ ijk)
        return xy[:2].T

    # -- preview ---------------------------------------------------------------------------
    def _pipeline(self, view):
        if view not in self.previews:
            actors = []
            for _i in range(2):
                data = vtk.vtkPolyData()
                mapper = vtk.vtkPolyDataMapper2D()
                mapper.SetInputData(data)
                actor = vtk.vtkActor2D()
                actor.SetMapper(mapper)
                actor.VisibilityOff()
                self.scriptedEffect.addActor2D(view, actor)
                actors += [actor, data]
            actors[2].GetProperty().SetLineWidth(1.5)
            self.previews[view] = tuple(actors)
        return self.previews[view]

    def _hide(self, view) -> None:
        if view is None or view not in self.previews:
            return
        fill, _fd, outline, _od = self.previews[view]
        fill.VisibilityOff()
        outline.VisibilityOff()
        view.sliceView().scheduleRender()

    def _show(self) -> None:
        from ImzDeskLib.selection import box, runs

        view = self.view
        if view is None or not self.drawing():
            return
        fill, fill_data, outline, outline_data = self._pipeline(view)
        color = segment_color(self.scriptedEffect)

        # the pixels that will change, as one quad per run of pixels
        mask = self.mask()
        r = runs(mask) if mask is not None else np.zeros((0, 3))
        if len(r):
            y, x0, x1 = (r[:, 0] - 0.5), r[:, 1] - 0.5, r[:, 2] + 0.5
            corners = np.stack(
                [
                    np.stack([y, x0], 1),
                    np.stack([y, x1], 1),
                    np.stack([y + 1, x1], 1),
                    np.stack([y + 1, x0], 1),
                ],
                axis=1,
            ).reshape(-1, 2)
            _set_cells(fill_data, self.to_xy(corners, view), 4, polys=True)
            fill.GetProperty().SetColor(*(REMOVE_FILL if self.remove else color))
            fill.GetProperty().SetOpacity(FILL_OPACITY)
            fill.VisibilityOn()
        else:
            fill.VisibilityOff()

        # the outline as drawn
        if self.active in ("rectangle", "ellipse"):
            y0, x0, y1, x1 = box(self.start, self.current, self.raster_shape(), square=self.square)
            if self.active == "rectangle":
                line = np.array(
                    [
                        [y0 - 0.5, x0 - 0.5],
                        [y0 - 0.5, x1 + 0.5],
                        [y1 + 0.5, x1 + 0.5],
                        [y1 + 0.5, x0 - 0.5],
                    ]
                )
            else:
                t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
                cy, cx = (y0 + y1) / 2, (x0 + x1) / 2
                ry, rx = (y1 - y0 + 1) / 2, (x1 - x0 + 1) / 2
                line = np.stack([cy + ry * np.sin(t), cx + rx * np.cos(t)], 1)
            closed = True
        elif self.active == "magnetic":
            line, closed = self._magnetic_outline(closing=False), False
        else:
            pts = list(self.points)
            if self.active == "polygon" and self.current is not None:
                pts.append(self.current)
            line, closed = (
                np.asarray(pts, dtype=np.float64).reshape(-1, 2),
                self.active == "freehand",
            )
        if len(line) > 1:
            _set_polyline(outline_data, self.to_xy(line, view), closed)
            outline.GetProperty().SetColor(*color)
            outline.VisibilityOn()
        else:
            outline.VisibilityOff()
        view.sliceView().scheduleRender()


def _points(xy: np.ndarray) -> vtk.vtkPoints:
    pts = vtk.vtkPoints()
    pts.SetData(
        numpy_to_vtk(np.column_stack([xy, np.zeros(len(xy))]).astype(np.float64), deep=True)
    )
    return pts


def _set_cells(data, xy: np.ndarray, size: int, polys: bool) -> None:
    """Fill ``data`` with consecutive ``size``-point cells of ``xy``."""
    n = len(xy) // size
    offsets = numpy_to_vtkIdTypeArray(np.arange(0, (n + 1) * size, size, dtype=np.int64), deep=True)
    conn = numpy_to_vtkIdTypeArray(np.arange(n * size, dtype=np.int64), deep=True)
    cells = vtk.vtkCellArray()
    cells.SetData(offsets, conn)
    data.Initialize()
    data.SetPoints(_points(xy))
    if polys:
        data.SetPolys(cells)
    else:
        data.SetLines(cells)
    data.Modified()


def _set_polyline(data, xy: np.ndarray, closed: bool) -> None:
    if closed:
        xy = np.concatenate([xy, xy[:1]])
    _set_cells(data, xy, len(xy), polys=False)
