"""Spectrum plot: the spectra of picked pixels (up to eight, each in its own
colour with a matching marker on the image) and the mean spectrum.

The plot zooms along m/z only, with the intensity axis fitted to what is visible:
drag across a range to zoom to it, scroll to zoom at the cursor, drag with the
middle button to pan, double-click to see the whole spectrum. A single click
shows the ion image at that m/z. Spectra can be shown raw or normalised, each
on its own, the way the models see them.
"""

from __future__ import annotations

import numpy as np
import qt
import vtk
from slicer.i18n import tr as _

import slicer

from .style import SERIES
from .viewer import style_marker
from .views import slice_node_id

MAX_PROBES = len(SERIES)
MEAN_COLOR = "#868E96"
MARKER_COLOR = "#4C6EF5"


def _rgb(color: str) -> tuple[float, float, float]:
    c = color.lstrip("#")
    return tuple(int(c[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


class _Series:
    """A table and a plot series showing one spectrum."""

    def __init__(self, name: str, color: str) -> None:
        scene = slicer.mrmlScene
        self.color = color
        self.table = scene.AddNewNodeByClass("vtkMRMLTableNode", f"imzDesk {name}")
        self.series = scene.AddNewNodeByClass("vtkMRMLPlotSeriesNode", name)
        self.series.SetAndObserveTableNodeID(self.table.GetID())
        self.series.SetXColumnName("m/z")
        self.series.SetYColumnName("Intensity")
        self.series.SetPlotType(slicer.vtkMRMLPlotSeriesNode.PlotTypeScatter)
        self.series.SetMarkerStyle(slicer.vtkMRMLPlotSeriesNode.MarkerStyleNone)
        self.series.SetLineStyle(slicer.vtkMRMLPlotSeriesNode.LineStyleSolid)
        self.series.SetLineWidth(1)
        self.series.SetColor(*_rgb(color))
        self.mz = np.zeros(0)
        self.intensity = np.zeros(0)
        self.raw = None

    def peak(self, lo: float, hi: float) -> float:
        """Highest intensity with m/z in ``[lo, hi]``."""
        a = int(np.searchsorted(self.mz, lo, side="left"))
        b = int(np.searchsorted(self.mz, hi, side="right"))
        return float(self.intensity[a:b].max()) if b > a else 0.0

    def set(self, mz, intensity, spectrum_type: str, normalization: str | None = None) -> None:
        """Show a spectrum; ``normalization`` (``"tic"``, ``"rms"``, ``"max"``) scales it."""
        self.raw = (
            np.asarray(mz, dtype=np.float64),
            np.asarray(intensity, dtype=np.float64),
            spectrum_type,
        )
        self.render(normalization)

    def render(self, normalization: str | None) -> None:
        """Redraw the stored spectrum, raw or normalised."""
        if self.raw is None:
            return
        mz, intensity, spectrum_type = self.raw
        if normalization and intensity.size:
            from ImzDeskLib.processing import normalize

            intensity = normalize(intensity[np.newaxis], normalization)[0].astype(np.float64)
        order = np.argsort(mz, kind="stable")
        mz, intensity = mz[order], intensity[order]
        self.mz, self.intensity = mz, intensity
        if spectrum_type == "centroid" and mz.size:
            # draw each peak as a stick from zero
            mz = np.repeat(mz, 3)
            stick = np.zeros(intensity.size * 3)
            stick[1::3] = intensity
            intensity = stick
        if mz.size == 0:
            mz, intensity = np.zeros(1), np.zeros(1)
        slicer.util.updateTableFromArray(self.table, [mz, intensity], ["m/z", "Intensity"])

    def nodes(self):
        return (self.series, self.table)


class _PlotFilter(qt.QObject):
    """Mouse handling of the plot view: zoom and pan along m/z only."""

    def __init__(self, view, owner) -> None:
        qt.QObject.__init__(self, view)
        self.view = view
        self.owner = owner
        self.band = None
        self.press_x = None
        self.pan_x = None
        self.pan_range = None
        self.pending_mz = None
        self.click_timer = qt.QTimer(self)
        self.click_timer.setSingleShot(True)
        self.click_timer.connect("timeout()", self._on_click_timeout)

    def _on_click_timeout(self) -> None:
        mz, self.pending_mz = self.pending_mz, None
        if mz is not None:
            self.owner.pick_mz(mz)

    # pixel <-> m/z through the chart's bottom axis
    def _axis(self):
        chart = self.view.chart()
        return chart.GetAxis(vtk.vtkAxis.BOTTOM) if chart is not None else None

    def _ratio(self) -> float:
        return self.view.devicePixelRatioF() if hasattr(self.view, "devicePixelRatioF") else 1.0

    def _plot_span(self) -> tuple[float, float] | None:
        axis = self._axis()
        if axis is None:
            return None
        r = self._ratio()
        x1, x2 = axis.GetPoint1()[0] / r, axis.GetPoint2()[0] / r
        return (x1, x2) if x2 - x1 > 1 else None

    def mz_at(self, px: float) -> float | None:
        axis, span = self._axis(), self._plot_span()
        if axis is None or span is None:
            return None
        lo, hi = axis.GetMinimum(), axis.GetMaximum()
        return lo + (px - span[0]) / (span[1] - span[0]) * (hi - lo)

    def _plot_rect(self):
        axis = self._axis()
        span = self._plot_span()
        if axis is None or span is None:
            return None
        left = self.view.chart().GetAxis(vtk.vtkAxis.LEFT)
        r = self._ratio()
        h = self.view.height
        top = h - left.GetPoint2()[1] / r
        bottom = h - left.GetPoint1()[1] / r
        return span[0], span[1], top, bottom

    @staticmethod
    def _x(event) -> float:
        pos = event.position() if hasattr(event, "position") else event.localPos()
        return pos.x()

    def eventFilter(self, obj, event):
        t = event.type()
        if t == qt.QEvent.Wheel:
            delta = event.angleDelta().y()
            mz = self.mz_at(self._x(event))
            if delta and mz is not None:
                self.owner.zoom_at(mz, 0.8 ** (delta / 120))
            return True
        if t == qt.QEvent.MouseButtonDblClick:
            if event.button() == qt.Qt.LeftButton:
                self.click_timer.stop()
                self.pending_mz = None
                self.owner.reset_zoom()
            return True
        if t == qt.QEvent.MouseButtonPress:
            if event.button() == qt.Qt.LeftButton:
                rect = self._plot_rect()
                if rect is None:
                    return True
                self.press_x = min(max(self._x(event), rect[0]), rect[1])
                if self.band is None:
                    self.band = qt.QRubberBand(qt.QRubberBand.Rectangle, self.view)
                self.band.setGeometry(int(self.press_x), int(rect[2]), 1, int(rect[3] - rect[2]))
                self.band.show()
            elif event.button() in (qt.Qt.MiddleButton, qt.Qt.RightButton):
                self.pan_x = self._x(event)
                self.pan_range = self.owner.x_range()
            return True
        if t == qt.QEvent.MouseMove:
            if self.press_x is not None and self.band is not None:
                rect = self._plot_rect()
                if rect is not None:
                    x = min(max(self._x(event), rect[0]), rect[1])
                    a, b = sorted((self.press_x, x))
                    self.band.setGeometry(
                        int(a), int(rect[2]), max(1, int(b - a)), int(rect[3] - rect[2])
                    )
                return True
            if self.pan_x is not None and self.pan_range is not None:
                span = self._plot_span()
                if span is not None:
                    lo, hi = self.pan_range
                    shift = (self._x(event) - self.pan_x) / (span[1] - span[0]) * (hi - lo)
                    self.owner.set_x_range(lo - shift, hi - shift)
                return True
            return False  # hover: let the plot show its tooltips
        if t == qt.QEvent.MouseButtonRelease:
            if self.press_x is not None:
                start, self.press_x = self.press_x, None
                if self.band is not None:
                    self.band.hide()
                end = self._x(event)
                if abs(end - start) > 4:
                    a, b = self.mz_at(min(start, end)), self.mz_at(max(start, end))
                    if a is not None and b is not None:
                        self.owner.set_x_range(a, b)
                else:
                    # a click: wait out a possible double-click, then pick the m/z
                    self.pending_mz = self.mz_at(end)
                    self.click_timer.start(slicer.app.doubleClickInterval)  # a property in PythonQt
            self.pan_x = self.pan_range = None
            return True
        return False


class Probe:
    """A picked pixel: its spectrum and its marker in the red view."""

    def __init__(self, y: int, x: int, color: str, number: int) -> None:
        self.y, self.x = y, x
        self.spectrum = _Series(_("x {x}, y {y}").format(x=x, y=y), color)
        self.marker = slicer.mrmlScene.AddNewNodeByClass(
            "vtkMRMLMarkupsFiducialNode", f"Probe {number}"
        )
        self.marker.CreateDefaultDisplayNodes()
        self.marker.SetLocked(True)
        self.marker.SetMarkupLabelFormat(str(number))
        d = self.marker.GetDisplayNode()
        d.SetSelectedColor(*_rgb(color))
        d.SetColor(*_rgb(color))
        style_marker(d, label=False, scale=2.6)
        red = slice_node_id("Red")
        if red:
            d.SetViewNodeIDs([red])

    def nodes(self):
        return (self.marker, *self.spectrum.nodes())


class SpectrumView:
    """Owns the nodes of the spectrum plot.

    Parameters
    ----------
    logic : ImzDeskLogic
        For the current image and its geometry.
    """

    def __init__(self, logic) -> None:
        self.logic = logic
        self.chart = None
        self.probes: list[Probe] = []
        self.mean: _Series | None = None
        self.point = None
        self.placeholder: _Series | None = None
        self._number = 0
        self._filters: dict[int, _PlotFilter] = {}
        self.zoom: tuple[float, float] | None = None  # m/z range, None for everything
        self.normalization: str | None = None  # None (raw), "tic", "rms" or "max"
        self.marker: _Series | None = None  # the ion image's m/z
        self.marker_mz: float | None = None
        self.header = None  # SpectrumHeader placed above the plot
        self.on_pick = None  # callable(mz): a click on the plot
        self.on_change = None  # callable(): what the plot shows changed

    @property
    def pixel(self) -> tuple[int, int] | None:
        """The most recently picked pixel ``(y, x)``."""
        return (self.probes[-1].y, self.probes[-1].x) if self.probes else None

    @property
    def table(self):
        """Table of the most recent spectrum."""
        if self.probes:
            return self.probes[-1].spectrum.table
        return self.mean.table if self.mean is not None else None

    # -- nodes -----------------------------------------------------------------------------
    def ensure_chart(self) -> None:
        """Create the chart (empty until a pixel is picked) and show it in the plot view."""
        self._ensure_chart()
        self._update_title()

    def _update_title(self) -> None:
        empty = not self.probes and self.mean is None
        self.chart.SetTitle(
            _("Pick the Probe tool (P) and click a pixel to plot its spectrum") if empty else ""
        )
        self.chart.SetTitleVisibility(empty)
        self.chart.SetLegendVisibility(not empty)
        if empty:
            # an empty chart is not drawn at all: show its axes with an invisible series
            if self.placeholder is None or not slicer.mrmlScene.IsNodePresent(
                self.placeholder.series
            ):
                self.placeholder = _Series(" ", MEAN_COLOR)
                self.placeholder.series.SetLineStyle(slicer.vtkMRMLPlotSeriesNode.LineStyleNone)
            image = self.logic.image
            lo, hi = image.mz_range if image is not None else (0.0, 1000.0)
            self.placeholder.set([lo, hi], [0.0, 1.0], "profile")
            if not self.chart.HasPlotSeriesNodeID(self.placeholder.series.GetID()):
                self.chart.AddAndObservePlotSeriesNodeID(self.placeholder.series.GetID())

    def _ensure_chart(self) -> None:
        scene = slicer.mrmlScene
        if self.chart is None or not scene.IsNodePresent(self.chart):
            self.chart = scene.AddNewNodeByClass("vtkMRMLPlotChartNode", "imzDesk spectrum")
            self.chart.SetXAxisTitle("m/z")
            self.chart.SetYAxisTitle(_("Intensity"))
            self.chart.SetLegendVisibility(True)
            self.chart.SetTitleVisibility(False)
            self.chart.SetGridVisibility(True)
            for setter, size in (
                ("SetTitleFontSize", 13),
                ("SetLegendFontSize", 11),
                ("SetAxisTitleFontSize", 12),
                ("SetAxisLabelFontSize", 10),
            ):
                if hasattr(self.chart, setter):
                    getattr(self.chart, setter)(size)
        self.show_in_view()

    def show_in_view(self) -> None:
        """Show the chart in the layout's plot view (if there is one)."""
        lm = slicer.app.layoutManager()
        if self.chart is not None and lm is not None and lm.plotViewCount > 0:
            view = lm.plotWidget(0).mrmlPlotViewNode()
            if view.GetPlotChartNodeID() != self.chart.GetID():
                view.SetPlotChartNodeID(self.chart.GetID())
            widget = lm.plotWidget(0)
            if self.header is not None and self.header.parent() is not widget:
                layout = widget.layout()
                if layout is not None:
                    layout.insertWidget(0, self.header)
                    self.header.show()
            plot = widget.plotView()
            key = id(plot)
            if key not in self._filters:
                f = _PlotFilter(plot, self)
                plot.installEventFilter(f)
                self._filters[key] = f

    # -- zoom ------------------------------------------------------------------------------
    def _series(self) -> list[_Series]:
        out = [p.spectrum for p in self.probes]
        if self.mean is not None:
            out.append(self.mean)
        return out

    def full_range(self) -> tuple[float, float]:
        """m/z range of everything plotted (or of the image)."""
        spans = [(s.mz[0], s.mz[-1]) for s in self._series() if s.mz.size]
        if spans:
            lo, hi = min(a for a, _b in spans), max(b for _a, b in spans)
        elif self.logic.image is not None:
            lo, hi = self.logic.image.mz_range
        else:
            lo, hi = 0.0, 1000.0
        if hi <= lo:
            hi = lo + 1.0
        return float(lo), float(hi)

    def x_range(self) -> tuple[float, float]:
        return self.zoom if self.zoom is not None else self.full_range()

    def set_x_range(self, lo: float, hi: float) -> None:
        """Show m/z ``lo``–``hi`` (clamped to the data), fitting the intensity axis to it."""
        full_lo, full_hi = self.full_range()
        width = min(max(hi - lo, 1e-3), full_hi - full_lo)
        lo = min(max(lo, full_lo), full_hi - width)
        hi = lo + width
        self.zoom = None if width >= (full_hi - full_lo) * 0.999 else (lo, hi)
        self._apply_range()

    def zoom_at(self, mz: float, factor: float) -> None:
        """Zoom by ``factor`` (<1 zooms in) keeping ``mz`` under the cursor."""
        lo, hi = self.x_range()
        self.set_x_range(mz - (mz - lo) * factor, mz + (hi - mz) * factor)

    def reset_zoom(self) -> None:
        self.zoom = None
        self._apply_range()

    def _apply_range(self) -> None:
        if self.chart is None or not slicer.mrmlScene.IsNodePresent(self.chart):
            return
        lo, hi = self.x_range()
        series = self._series()
        top = max((s.peak(lo, hi) for s in series), default=0.0)
        if top <= 0:
            top = 1.0
        modifying = self.chart.StartModify()
        self.chart.SetXAxisRangeAuto(False)
        self.chart.SetYAxisRangeAuto(False)
        self.chart.SetXAxisRange(lo, hi)
        self.chart.SetYAxisRange(0.0, top * 1.05)
        if self.marker is not None and self.marker_mz is not None:
            self.marker.set([self.marker_mz] * 2, [0.0, top * 1.05], "profile")
        self.chart.EndModify(modifying)

    def _sync_chart(self) -> None:
        self._ensure_chart()
        self.chart.RemoveAllPlotSeriesNodeIDs()
        if self.mean is not None:
            self.chart.AddAndObservePlotSeriesNodeID(self.mean.series.GetID())
        for p in self.probes:
            self.chart.AddAndObservePlotSeriesNodeID(p.spectrum.series.GetID())
        if self.marker_mz is not None and (self.probes or self.mean is not None):
            if self.marker is None or not slicer.mrmlScene.IsNodePresent(self.marker.series):
                self.marker = _Series(_("Ion image"), MARKER_COLOR)
                self.marker.series.SetLineStyle(slicer.vtkMRMLPlotSeriesNode.LineStyleDash)
            self.chart.AddAndObservePlotSeriesNodeID(self.marker.series.GetID())
        self.chart.SetYAxisTitle(
            _("Intensity")
            if not self.normalization
            else _("Intensity / {norm}").format(norm=self.normalization.upper())
        )
        self._update_title()
        if self.zoom is not None:
            lo, hi = self.zoom
            full_lo, full_hi = self.full_range()
            if hi <= full_lo or lo >= full_hi:
                self.zoom = None
        self._apply_range()

    def ensure_point(self):
        """A markup point that plots the spectrum under it when placed (scripting aid)."""
        scene = slicer.mrmlScene
        if self.point is None or not scene.IsNodePresent(self.point):
            self.point = scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Spectrum pixel")
            self.point.SetMaximumNumberOfControlPoints(1)
            self.point.CreateDefaultDisplayNodes()
            self.point.GetDisplayNode().SetVisibility(False)
            for event in (
                slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
                slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent,
            ):
                self.point.AddObserver(event, self._on_point)
        return self.point

    def _on_point(self, caller=None, event=None) -> None:
        if self.point is None or self.point.GetNumberOfDefinedControlPoints() == 0:
            return
        pos = [0.0, 0.0, 0.0]
        self.point.GetNthControlPointPositionWorld(0, pos)
        yx = self.logic.ras_to_pixel(pos)
        if yx is not None:
            self.show_pixel(*yx)

    @staticmethod
    def _remove(nodes) -> None:
        for node in nodes:
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)

    def clear(self) -> None:
        """Remove every node (when the image closes)."""
        for p in self.probes:
            self._remove(p.nodes())
        for series in (self.mean, self.placeholder, self.marker):
            if series is not None:
                self._remove(series.nodes())
        self._remove((self.chart, self.point))
        self.forget()

    def forget(self) -> None:
        """Drop node references (after a scene close)."""
        self.chart = self.point = self.mean = self.placeholder = self.marker = None
        self.marker_mz = None
        self.probes = []
        self._number = 0
        self.zoom = None

    def clear_probes(self) -> None:
        """Remove the picked pixels (the mean spectrum stays)."""
        for p in self.probes:
            self._remove(p.nodes())
        self.probes = []
        self._number = 0
        if self.chart is not None:
            self._sync_chart()

    # -- content ---------------------------------------------------------------------------
    def show_pixel(self, y: int, x: int, add: bool = False) -> None:
        """Plot the spectrum of pixel ``(y, x)``; ``add`` keeps the other picked pixels."""
        from ImzDeskLib.geometry import spacing_mm, yx_to_ras

        image = self.logic.image
        if image is None:
            return
        if any((p.y, p.x) == (y, x) for p in self.probes) and (add or len(self.probes) == 1):
            return
        if not add:
            for p in self.probes:
                self._remove(p.nodes())
            self.probes = []
        elif len(self.probes) >= MAX_PROBES:
            self._remove(self.probes.pop(0).nodes())
        used = {p.spectrum.color for p in self.probes}
        color = next(c for c in SERIES if c not in used)
        self._number += 1
        probe = Probe(y, x, color, self._number)
        mz, intensity = image.spectrum(y, x)
        probe.spectrum.set(mz, intensity, image.spectrum_type, self.normalization)
        r, a, _1 = yx_to_ras(spacing_mm(image.mpp)) @ [y, x, 1]
        probe.marker.AddControlPoint(r, a, 0)
        self.probes.append(probe)
        self._sync_chart()

    def show_mean(self, mz: np.ndarray, intensity: np.ndarray) -> None:
        """Plot the mean spectrum (behind the picked pixels)."""
        if self.mean is None or not slicer.mrmlScene.IsNodePresent(self.mean.series):
            self.mean = _Series(_("Mean spectrum"), MEAN_COLOR)
        self.mean.set(mz, intensity, self.logic.image.spectrum_type, self.normalization)
        self._sync_chart()
        self._changed()

    def hide_mean(self) -> None:
        """Take the mean spectrum off the plot."""
        if self.mean is not None:
            self._remove(self.mean.nodes())
            self.mean = None
        if self.chart is not None:
            self._sync_chart()
        self._changed()

    @property
    def mean_shown(self) -> bool:
        return self.mean is not None and slicer.mrmlScene.IsNodePresent(self.mean.series)

    def set_normalization(self, method: str | None) -> None:
        """Show every spectrum raw (``None``) or normalised on its own (``"tic"`` …)."""
        self.normalization = method or None
        for series in self._series():
            series.render(self.normalization)
        if self.chart is not None:
            self._sync_chart()

    def set_marker(self, mz: float | None) -> None:
        """Mark the m/z of the ion image on the plot (``None`` removes the mark)."""
        self.marker_mz = mz
        if mz is None and self.marker is not None:
            self._remove(self.marker.nodes())
            self.marker = None
        if self.chart is not None:
            self._sync_chart()

    def pick_mz(self, mz: float) -> None:
        if self.on_pick is not None and (self.probes or self.mean is not None):
            self.on_pick(mz)

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    def set_markers_visible(self, on: bool) -> None:
        for p in self.probes:
            d = p.marker.GetDisplayNode()
            if d is not None:
                d.SetVisibility(on)


NORMALIZATION_LABELS = {"tic": "TIC", "rms": "RMS", "max": "Max"}


class SpectrumHeader(qt.QWidget):
    """Thin bar above the plot: normalisation, mean spectrum, clearing and zoom.

    Parameters
    ----------
    controller : ImzDeskWidget
        Provides ``set_spectrum_normalization``, ``set_mean_visible``,
        ``clear_probes``, ``reset_spectrum_zoom`` and ``set_spectrum_visible``.
    """

    def __init__(self, controller) -> None:
        from .icons import icon
        from .style import ACCENT, flat_button, muted

        qt.QWidget.__init__(self)
        self.objectName = "SpectrumHeader"
        self.c = controller
        lay = qt.QHBoxLayout(self)
        lay.setContentsMargins(8, 2, 4, 2)
        lay.setSpacing(4)
        title = qt.QLabel(_("Spectrum"))
        f = qt.QFont(title.font)
        f.setBold(True)
        title.setFont(f)
        lay.addWidget(title)
        self.hint = muted(
            _("Drag to zoom · double-click for all · click for the ion image"), wrap=False
        )
        lay.addWidget(self.hint)
        lay.addStretch(1)

        self.norm_button = qt.QToolButton()
        self.norm_button.objectName = "Flat"
        self.norm_button.checkable = True
        self.norm_button.autoRaise = True
        self.norm_button.setIcon(icon("scaling", active=ACCENT))
        self.norm_button.toolButtonStyle = qt.Qt.ToolButtonTextBesideIcon
        self.norm_button.popupMode = qt.QToolButton.MenuButtonPopup
        self.norm_button.toolTip = _("Normalise each spectrum on its own, as the models see them")
        menu = qt.QMenu(self.norm_button)
        group = qt.QActionGroup(menu)
        self.norm_actions = {}
        for key, label in NORMALIZATION_LABELS.items():
            a = menu.addAction(label)
            a.checkable = True
            a.setData(key)
            group.addAction(a)
            a.connect("triggered()", lambda key=key: self._pick_norm(key))
            self.norm_actions[key] = a
        self.norm_button.setMenu(menu)
        self.norm_button.connect("toggled(bool)", self._on_norm_toggled)
        lay.addWidget(self.norm_button)

        self.mean_button = flat_button("sigma", _("Show the mean spectrum"), checkable=True)
        self.mean_button.text = _("Mean")
        self.mean_button.toolButtonStyle = qt.Qt.ToolButtonTextBesideIcon
        self.mean_button.connect("toggled(bool)", lambda on: self.c.set_mean_visible(on))
        lay.addWidget(self.mean_button)
        self.clear_button = flat_button("eraser", _("Clear the picked pixels"))
        self.clear_button.connect("clicked()", lambda: self.c.clear_probes())
        lay.addWidget(self.clear_button)
        self.zoom_button = flat_button("maximize", _("Show the whole spectrum (double-click)"))
        self.zoom_button.connect("clicked()", lambda: self.c.reset_spectrum_zoom())
        lay.addWidget(self.zoom_button)
        self.close_button = flat_button("x", _("Hide the plot (S)"))
        self.close_button.connect("clicked()", lambda: self.c.set_spectrum_visible(False))
        lay.addWidget(self.close_button)
        self.method = "tic"
        self.sync(None, False)

    def _on_norm_toggled(self, on: bool) -> None:
        self.c.set_spectrum_normalization(self.method if on else None)

    def _pick_norm(self, key: str) -> None:
        self.method = key
        if self.norm_button.checked:
            self.c.set_spectrum_normalization(key)
        else:
            self.norm_button.checked = True  # emits toggled

    def sync(self, normalization: str | None, mean: bool) -> None:
        """Show the current state without emitting anything."""
        if normalization:
            self.method = normalization
        for w in (self.norm_button, self.mean_button):
            w.blockSignals(True)
        self.norm_button.checked = bool(normalization)
        self.norm_button.text = (
            _("Normalised · {m}").format(m=NORMALIZATION_LABELS.get(self.method, self.method))
            if normalization
            else _("Raw")
        )
        for key, a in self.norm_actions.items():
            a.checked = key == self.method
        self.mean_button.checked = mean
        for w in (self.norm_button, self.mean_button):
            w.blockSignals(False)
