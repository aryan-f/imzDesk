"""Slice views that behave like an image viewer.

- Clean views: no controller bar, corner text or orientation marker; a dark
  background and a scale bar.
- Left-drag pans, the wheel zooms at the cursor, and a click without dragging
  is handed to the current tool.
- The red and yellow views can be linked so they pan and zoom together.
- The cursor position is reported for the status bar.
"""

from __future__ import annotations

import time

import qt
import vtk

import slicer

from .style import VIEW_BACKGROUND

VIEWS = ("Red", "Yellow")
CLICK_SLOP = 4  # pixels the mouse may move for a press-release to count as a click
CLICK_TIME = 0.6  # seconds


class _ViewFilter(qt.QObject):
    """Turns plain wheel events into Slicer's zoom (Ctrl+wheel) at the cursor, and
    reports resizes so fitted views stay fitted."""

    def __init__(self, view, name: str, owner) -> None:
        qt.QObject.__init__(self, view)
        self.view = view
        self.name = name
        self.owner = owner

    def eventFilter(self, obj, event):
        if event.type() == qt.QEvent.Resize:
            self.owner._on_resize(self.name)
            return False
        if event.type() != qt.QEvent.Wheel or event.modifiers() & qt.Qt.ControlModifier:
            return False
        self.owner.user_moved(self.name)
        delta = event.angleDelta().y()
        if delta == 0:
            return False
        inter = self.view.interactor()
        pos = event.position() if hasattr(event, "position") else event.posF()
        ratio = self.view.devicePixelRatioF() if hasattr(self.view, "devicePixelRatioF") else 1.0
        x = int(pos.x() * ratio)
        y = int(pos.y() * ratio)
        inter.SetEventInformationFlipY(x, y, 1, 0)
        inter.InvokeEvent(vtk.vtkCommand.MouseMoveEvent)
        inter.InvokeEvent(
            vtk.vtkCommand.MouseWheelForwardEvent
            if delta > 0
            else vtk.vtkCommand.MouseWheelBackwardEvent
        )
        inter.SetControlKey(0)
        return True


def style_marker(display, label: bool = False, scale: float = 3.0) -> None:
    """A bold cross (drawn antialiased, see ``_configure_view``) and, with ``label``,
    the point's number on a dark badge beside it."""
    display.SetGlyphType(slicer.vtkMRMLMarkupsDisplayNode.ThickCross2D)
    display.SetGlyphScale(scale)
    display.SetPointLabelsVisibility(label)
    display.SetTextScale(2.4 if label else 0)
    text = display.GetTextProperty()
    if text is not None:
        text.SetBold(True)
        text.SetShadow(False)
        text.SetFrame(False)
        text.SetBackgroundColor(0.08, 0.08, 0.1)
        text.SetBackgroundOpacity(0.8 if label else 0.0)


def _intersection_widget(slice_widget):
    dm = slice_widget.sliceView().displayableManagerByClassName(
        "vtkMRMLCrosshairDisplayableManager"
    )
    return dm.GetSliceIntersectionWidget() if dm is not None else None


def _bind_drag(
    iw, press_event, state=None, start=None, end=None, modifier=vtk.vtkEvent.NoModifier
) -> None:
    """Make a drag with ``press_event``'s button and ``modifier`` do ``state``
    (``None``: nothing).

    VTK appends translations and uses the first that matches, so the old one is
    removed first."""
    iw.SetEventTranslation(iw.WidgetStateIdle, press_event, modifier, iw.WidgetEventNone)
    if state is not None:
        iw.SetEventTranslationClickAndDrag(
            iw.WidgetStateIdle, press_event, modifier, state, start, end
        )


def _bind_modified_left(iw, free: bool) -> None:
    """Shift- and Ctrl-left-drag: Slicer's (pan, blend the layers), or nothing so a
    tool can use the modifiers."""
    press = vtk.vtkCommand.LeftButtonPressEvent
    if free:
        for modifier in (vtk.vtkEvent.ShiftModifier, vtk.vtkEvent.ControlModifier):
            _bind_drag(iw, press, modifier=modifier)
        return
    _bind_drag(
        iw,
        press,
        iw.WidgetStateTranslateSlice,
        iw.WidgetEventTranslateSliceStart,
        iw.WidgetEventTranslateSliceEnd,
        vtk.vtkEvent.ShiftModifier,
    )
    _bind_drag(
        iw,
        press,
        iw.WidgetStateBlend,
        iw.WidgetEventBlendStart,
        iw.WidgetEventBlendEnd,
        vtk.vtkEvent.ControlModifier,
    )


def _bind_pan(iw, press_event) -> None:
    _bind_drag(
        iw,
        press_event,
        iw.WidgetStateTranslateSlice,
        iw.WidgetEventTranslateSliceStart,
        iw.WidgetEventTranslateSliceEnd,
    )


class ViewInteraction:
    """Configures the slice views and routes clicks and cursor moves.

    Parameters
    ----------
    on_click : callable(view_name, ras, shift)
        A left click (press and release without dragging) in a view.
    on_cursor : callable(view_name or None, ras or None)
        The mouse moved over a view (or left it).
    """

    def __init__(self, on_click=None, on_cursor=None, on_resize=None) -> None:
        self.on_click = on_click
        self.on_cursor = on_cursor
        self.on_resize = on_resize
        self.autofit: set[str] = set()
        self.click_enabled = True
        self.left_pans = True  # left-drag pans the view (else a tool paints with it)
        self._modifiers_free: dict[str, bool] = {}
        self._configured: dict[str, object] = {}
        self._observers: list[tuple[object, int]] = []
        self._filters: list[tuple[object, object]] = []
        self._press: dict[str, tuple[int, int, float]] = {}
        self._right_press: dict[str, tuple[int, int]] = {}
        self._crosshair = None
        self._crosshair_tag = None
        self._link_tags: list[tuple[object, int]] = []
        self._linking = False
        self.linked = False

    # -- views -------------------------------------------------------------------------------
    def configure(self) -> None:
        """Style the slice views of the current layout (idempotent)."""
        lm = slicer.app.layoutManager()
        if lm is None:
            return
        for name in VIEWS:
            widget = lm.sliceWidget(name)
            if widget is None or self._configured.get(name) is widget:
                continue
            self._configure_view(name, widget)
            self._configured[name] = widget
            self._modifiers_free[name] = False
        for i in range(lm.plotViewCount):
            pw = lm.plotWidget(i)
            if pw is not None:
                pw.plotController().setVisible(False)
        self._observe_crosshair()

    def _configure_view(self, name: str, widget) -> None:
        widget.sliceController().setVisible(False)
        view = widget.sliceView()
        # smooth markers and outlines; image pixels are textures and stay crisp
        window = view.renderWindow()
        if window is not None and window.GetMultiSamples() < 8:
            window.SetMultiSamples(8)
        view.setBackgroundColor(qt.QColor(VIEW_BACKGROUND))
        view.setBackgroundColor2(qt.QColor(VIEW_BACKGROUND))
        node = widget.mrmlSliceNode()
        node.SetOrientationToAxial()
        node.SetOrientationMarkerType(slicer.vtkMRMLAbstractViewNode.OrientationMarkerTypeNone)
        node.SetRulerType(slicer.vtkMRMLAbstractViewNode.RulerTypeThin)
        node.SetRulerColor(slicer.vtkMRMLAbstractViewNode.RulerColorWhite)
        iw = _intersection_widget(widget)
        if iw is not None:
            _bind_pan(iw, vtk.vtkCommand.LeftButtonPressEvent)
            _bind_pan(iw, vtk.vtkCommand.RightButtonPressEvent)  # whatever the tool
        filt = _ViewFilter(view, name, self)
        view.installEventFilter(filt)
        self._filters.append((view, filt))
        inter = view.interactor()
        for event in (
            vtk.vtkCommand.LeftButtonPressEvent,
            vtk.vtkCommand.LeftButtonReleaseEvent,
            vtk.vtkCommand.RightButtonPressEvent,
            vtk.vtkCommand.RightButtonReleaseEvent,
        ):
            tag = inter.AddObserver(
                event, lambda caller, ev, name=name: self._on_mouse(name, caller, ev), 1.0
            )
            self._observers.append((inter, tag))
        self.clear_annotations(widget)

    @staticmethod
    def clear_annotations(widget=None) -> None:
        """Remove the corner text (layer names) Slicer draws in slice views."""
        try:
            slicer.modules.DataProbeInstance.infoWidget.sliceAnnotations.sliceViewAnnotationsEnabled = False
        except AttributeError:
            pass
        lm = slicer.app.layoutManager()
        widgets = [widget] if widget is not None else [lm.sliceWidget(n) for n in VIEWS]
        for w in widgets:
            if w is None:
                continue
            ca = w.sliceView().cornerAnnotation()
            if ca is not None:
                ca.ClearAllTexts()
            w.sliceView().scheduleRender()

    def restore(self) -> None:
        """Give the views back their Slicer behaviour (when leaving imzDesk)."""
        for inter, tag in self._observers:
            inter.RemoveObserver(tag)
        self._observers = []
        for view, filt in self._filters:
            view.removeEventFilter(filt)
        self._filters = []
        lm = slicer.app.layoutManager()
        for widget in self._configured.values():
            try:
                widget.sliceController().setVisible(True)
                iw = _intersection_widget(widget)
                if iw is not None:
                    _bind_drag(iw, vtk.vtkCommand.LeftButtonPressEvent)
                    _bind_modified_left(iw, False)
                    _bind_drag(  # Slicer's own right-drag: zoom
                        iw,
                        vtk.vtkCommand.RightButtonPressEvent,
                        iw.WidgetStateZoomSlice,
                        iw.WidgetEventZoomSliceStart,
                        iw.WidgetEventZoomSliceEnd,
                    )
                node = widget.mrmlSliceNode()
                node.SetOrientationMarkerType(
                    slicer.vtkMRMLAbstractViewNode.OrientationMarkerTypeCube
                )
                node.SetRulerType(slicer.vtkMRMLAbstractViewNode.RulerTypeNone)
            except (AttributeError, ValueError):
                pass
        self._configured = {}
        self._modifiers_free = {}
        if lm is not None:
            for i in range(lm.plotViewCount):
                lm.plotWidget(i).plotController().setVisible(True)
        try:
            slicer.modules.DataProbeInstance.infoWidget.sliceAnnotations.sliceViewAnnotationsEnabled = True
        except AttributeError:
            pass
        self.set_linked(False)
        if self._crosshair is not None and self._crosshair_tag is not None:
            self._crosshair.RemoveObserver(self._crosshair_tag)
        self._crosshair = self._crosshair_tag = None

    def set_pan(self, on: bool, free_modifiers: bool = False) -> None:
        """Left-drag pans (``True``) or is left to the active tool, e.g. painting.
        Right-drag always pans. ``free_modifiers`` also leaves Shift- and
        Ctrl-left-drag to the tool."""
        self.left_pans = on
        lm = slicer.app.layoutManager()
        for name in self._configured:
            widget = lm.sliceWidget(name) if lm is not None else None
            iw = _intersection_widget(widget) if widget is not None else None
            if iw is None:
                continue
            if on:
                _bind_pan(iw, vtk.vtkCommand.LeftButtonPressEvent)
            else:
                _bind_drag(iw, vtk.vtkCommand.LeftButtonPressEvent)
            if free_modifiers != self._modifiers_free.get(name, False):
                _bind_modified_left(iw, free_modifiers)
                self._modifiers_free[name] = free_modifiers

    # -- clicks ------------------------------------------------------------------------------
    def _on_mouse(self, name: str, inter, event: str) -> None:
        x, y = inter.GetEventPosition()
        if event == "RightButtonPressEvent":
            self._right_press[name] = (x, y)
            return
        if event == "RightButtonReleaseEvent":
            press = self._right_press.pop(name, None)
            if press is not None and max(abs(x - press[0]), abs(y - press[1])) > CLICK_SLOP:
                self.user_moved(name)  # panned
            return
        if event == "LeftButtonPressEvent":
            self._press[name] = (x, y, time.monotonic())
            return
        press = self._press.pop(name, None)
        if press is None:
            return
        px, py, t = press
        if abs(x - px) > CLICK_SLOP or abs(y - py) > CLICK_SLOP:
            if self.left_pans:
                self.user_moved(name)
            return
        if not self.click_enabled or self.on_click is None or time.monotonic() - t > CLICK_TIME:
            return
        widget = slicer.app.layoutManager().sliceWidget(name)
        if widget is None:
            return
        m = widget.mrmlSliceNode().GetXYToRAS()
        ras = m.MultiplyPoint((x, y, 0, 1))[:3]
        shift = bool(inter.GetShiftKey())
        qt.QTimer.singleShot(0, lambda: self.on_click(name, ras, shift))

    # -- cursor ------------------------------------------------------------------------------
    def _observe_crosshair(self) -> None:
        node = slicer.mrmlScene.GetFirstNodeByClass("vtkMRMLCrosshairNode")
        if node is self._crosshair:
            return
        if self._crosshair is not None and self._crosshair_tag is not None:
            self._crosshair.RemoveObserver(self._crosshair_tag)
        self._crosshair = node
        self._crosshair_tag = None
        if node is not None:
            self._crosshair_tag = node.AddObserver(
                slicer.vtkMRMLCrosshairNode.CursorPositionModifiedEvent, self._on_cursor
            )

    def _on_cursor(self, caller=None, event=None) -> None:
        if self.on_cursor is None or self._crosshair is None:
            return
        ras = [0.0, 0.0, 0.0]
        inside = self._crosshair.GetCursorPositionRAS(ras)
        slice_node = self._crosshair.GetCursorPositionXYZ([0.0, 0.0, 0.0])
        name = slice_node.GetLayoutName() if (inside and slice_node is not None) else None
        self.on_cursor(name if name in VIEWS else None, ras if name in VIEWS else None)

    # -- fitting and linking -----------------------------------------------------------------
    def user_moved(self, name: str) -> None:
        """The user panned or zoomed: stop refitting the view (and its linked partner)."""
        self.autofit.discard(name)
        if self.linked:
            self.autofit.difference_update(VIEWS)

    def _on_resize(self, name: str) -> None:
        if name in self.autofit and self.on_resize is not None:
            qt.QTimer.singleShot(0, lambda: self.on_resize(name))

    @staticmethod
    def fit(bounds, names=VIEWS, margin: float = 0.04) -> None:
        """Zoom the views so the RAS rectangle ``(R0, R1, A0, A1)`` fills them."""
        lm = slicer.app.layoutManager()
        if lm is None or bounds is None:
            return
        r0, r1, a0, a1 = bounds
        width, height = abs(r1 - r0), abs(a1 - a0)
        if width <= 0 or height <= 0:
            return
        for name in names:
            widget = lm.sliceWidget(name)
            if widget is None or not widget.isVisible():
                continue
            node = widget.mrmlSliceNode()
            dims = node.GetDimensions()
            if dims[0] <= 1 or dims[1] <= 1:
                continue
            aspect = dims[0] / dims[1]
            fx = max(width, height * aspect) * (1 + margin)
            fy = fx / aspect
            node.SetFieldOfView(fx, fy, node.GetFieldOfView()[2])
            node.SetXYZOrigin(0.0, 0.0, 0.0)
            m = node.GetSliceToRAS()
            m.SetElement(0, 3, (r0 + r1) / 2)
            m.SetElement(1, 3, (a0 + a1) / 2)
            node.UpdateMatrices()

    def set_linked(self, on: bool) -> None:
        """Pan and zoom the red and yellow views together."""
        for node, tag in self._link_tags:
            node.RemoveObserver(tag)
        self._link_tags = []
        self.linked = on
        if not on:
            return
        red = slicer.mrmlScene.GetSingletonNode("Red", "vtkMRMLSliceNode")
        yellow = slicer.mrmlScene.GetSingletonNode("Yellow", "vtkMRMLSliceNode")
        if red is None or yellow is None:
            return
        for src, dst in ((red, yellow), (yellow, red)):
            tag = src.AddObserver(
                vtk.vtkCommand.ModifiedEvent, lambda caller, ev, dst=dst: self._sync(caller, dst)
            )
            self._link_tags.append((src, tag))
        self._sync(red, yellow)

    def _sync(self, src, dst) -> None:
        if self._linking:
            return
        self._linking = True
        try:
            sd, dd = src.GetDimensions(), dst.GetDimensions()
            if sd[0] > 1 and dd[0] > 1 and sd[1] > 1 and dd[1] > 1:
                # same scale (mm per pixel) and centre, whatever the view sizes
                scale = src.GetFieldOfView()[0] / sd[0]
                fx, fy = scale * dd[0], scale * dd[1]
                if abs(dst.GetFieldOfView()[0] - fx) > 1e-9 * max(fx, 1):
                    dst.SetFieldOfView(fx, fy, dst.GetFieldOfView()[2])
                # both views are axial: the same slice-to-RAS translation and origin
                # (panning moves the origin) put the same point in the centre
                so, do = src.GetXYZOrigin(), dst.GetXYZOrigin()
                if abs(so[0] - do[0]) > 1e-9 or abs(so[1] - do[1]) > 1e-9:
                    dst.SetXYZOrigin(so[0], so[1], do[2])
                sm, dm = src.GetSliceToRAS(), dst.GetSliceToRAS()
                cx, cy = sm.GetElement(0, 3), sm.GetElement(1, 3)
                if abs(dm.GetElement(0, 3) - cx) > 1e-9 or abs(dm.GetElement(1, 3) - cy) > 1e-9:
                    dm.SetElement(0, 3, cx)
                    dm.SetElement(1, 3, cy)
                    dst.UpdateMatrices()
        finally:
            self._linking = False
