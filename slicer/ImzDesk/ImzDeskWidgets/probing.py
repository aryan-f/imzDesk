"""Inspector page "Probing": the probes, the spectrum plot's controls and the
comparison of two probes as a volcano chart.

Probes are made with the Probe tool's brush in the MSI view. They live for the
session only; nothing is written to the sidecars.
"""

from __future__ import annotations

import logging

import numpy as np
import qt
import vtk
from slicer.i18n import tr as _

import slicer

from .common import double_spin, set_setting, setting
from .inspector import Page
from .style import (
    SERIES,
    button,
    flat_button,
    form,
    hint,
    is_dark,
    muted,
    primary_button,
    section,
    swatch,
)

log = logging.getLogger(__name__)

MAX_BRUSH = 60
MAX_ROWS = 200  # peaks listed under the chart
NORMALIZATIONS = [("tic", "TIC"), ("rms", "RMS"), ("max", "Max"), ("none", _("None"))]
MODES = {"replace": _("New probe"), "add": _("Another probe"), "grow": _("Add to the probe")}


# -- brush -----------------------------------------------------------------------------------
class ProbeBrush:
    """The Probe tool in the MSI (red) view: click a pixel or paint a region.

    The modifiers held when the stroke starts decide what it does: none makes a
    new probe that replaces the others, Shift adds another probe, Ctrl adds the
    pixels to the selected probe. A ring shows the brush when it is wider than
    a pixel.

    Parameters
    ----------
    controller : ImzDeskWidget
        Provides ``logic``, ``has_image()`` and ``add_probe_region(mask, mode)``.
    """

    PRIORITY = 20.0  # before Slicer's own handling of the events
    PREVIEW_MS = 40

    def __init__(self, controller) -> None:
        self.c = controller
        self.diameter = 1
        self.active = False
        self._observed: dict[str, tuple[object, list[int]]] = {}
        self._stroke: np.ndarray | None = None
        self._mode = "replace"
        self._last = None
        self._color = SERIES[0]
        self._ring = None  # (actor, source, renderer, view)
        self._timer = qt.QTimer()
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.PREVIEW_MS)
        self._timer.connect("timeout()", self._show_preview)

    # -- wiring ------------------------------------------------------------------------------
    def install(self) -> None:
        """Observe the red view (once per view widget)."""
        lm = slicer.app.layoutManager()
        widget = lm.sliceWidget("Red") if lm is not None else None
        if widget is None:
            return
        iren = widget.sliceView().interactor()
        key = iren.GetAddressAsString("vtkObject")
        if key in self._observed:
            return
        tags = [
            iren.AddObserver(
                event, lambda caller, ev, w=widget: self._on_event(w, caller, ev), self.PRIORITY
            )
            for event in (
                vtk.vtkCommand.LeftButtonPressEvent,
                vtk.vtkCommand.LeftButtonReleaseEvent,
                vtk.vtkCommand.MouseMoveEvent,
                vtk.vtkCommand.LeaveEvent,
            )
        ]
        self._observed[key] = (iren, tags)

    def uninstall(self) -> None:
        self.set_active(False)
        for iren, tags in self._observed.values():
            for tag in tags:
                iren.RemoveObserver(tag)
        self._observed = {}
        self._remove_ring()

    def set_active(self, on: bool) -> None:
        self.active = on
        if not on:
            self._cancel()
            self._hide_ring()
        else:
            self.install()

    def set_diameter(self, diameter: int) -> None:
        self.diameter = max(1, int(diameter))
        if self.diameter == 1:
            self._hide_ring()

    # -- events ------------------------------------------------------------------------------
    def _on_event(self, widget, iren, event: str) -> None:
        if not self.active or not self.c.has_image():
            return
        try:
            if event == "LeftButtonPressEvent":
                self._begin(widget, iren)
            elif event == "MouseMoveEvent":
                self._move(widget, iren)
            elif event == "LeftButtonReleaseEvent":
                self._end()
            elif event == "LeaveEvent":
                self._hide_ring()
        except Exception:
            log.exception("probe brush")
            self._cancel()

    def _yx(self, widget, iren) -> np.ndarray:
        from ImzDeskLib.geometry import ras_to_yx

        x, y = iren.GetEventPosition()
        ras = widget.mrmlSliceNode().GetXYToRAS().MultiplyPoint((x, y, 0, 1))[:3]
        logic = self.c.logic
        return ras_to_yx(logic.spacing_mm(logic.image.mpp), ras)[0]

    def _pixel_size(self) -> tuple[float, float]:
        logic = self.c.logic
        sx, sy = logic.spacing_mm(logic.image.mpp)
        return sy, sx

    def _begin(self, widget, iren) -> None:
        if iren.GetControlKey():
            mode = "grow"
        elif iren.GetShiftKey():
            mode = "add"
        else:
            mode = "replace"
        self.begin(self._yx(widget, iren), mode)
        self._show_ring(widget, iren)

    def _move(self, widget, iren) -> None:
        self._show_ring(widget, iren)
        if self._stroke is not None:
            self.extend(self._yx(widget, iren))

    def _end(self) -> None:
        self.end()

    # -- strokes, in MSI pixel coordinates -----------------------------------------------------
    def begin(self, yx, mode: str = "replace") -> None:
        """Start a stroke at ``yx`` (fractional ``(y, x)``); ``mode`` as in
        :meth:`ImzDeskWidgets.spectrum.SpectrumView.add_region`."""
        from ImzDeskLib.probing import paint

        logic = self.c.logic
        if not logic.spectrum.regions_visible:
            self.c.set_probes_visible(True)  # painting shows what is painted
        self._mode = mode
        self._color = logic.spectrum.stroke_color(mode)
        self._stroke = np.zeros(logic.image.shape, bool)
        self._last = yx
        paint(self._stroke, yx, yx, self.diameter, self._pixel_size())
        self._show_preview()

    def extend(self, yx) -> None:
        """Continue the stroke to ``yx``."""
        from ImzDeskLib.probing import paint

        if self._stroke is None:
            return
        paint(self._stroke, self._last, yx, self.diameter, self._pixel_size())
        self._last = yx
        if not self._timer.isActive():
            self._timer.start()

    def end(self) -> None:
        """Finish the stroke: its pixels become a probe (or join one)."""
        stroke, self._stroke = self._stroke, None
        self._timer.stop()
        if stroke is None:
            return
        self.c.logic.spectrum.preview(None)
        mode = self._mode
        qt.QTimer.singleShot(0, lambda: self.c.add_probe_region(stroke, mode))

    def _cancel(self) -> None:
        self._timer.stop()
        if self._stroke is not None:
            self._stroke = None
            logic = self.c.logic
            if logic is not None:
                logic.spectrum.preview(None)

    def _show_preview(self) -> None:
        if self._stroke is not None:
            self.c.logic.spectrum.preview(self._stroke, self._color)

    # -- the brush outline -------------------------------------------------------------------
    def _show_ring(self, widget, iren) -> None:
        if self.diameter <= 1:
            return
        view = widget.sliceView()
        if self._ring is None or self._ring[3] is not view:
            self._remove_ring()
            source = vtk.vtkRegularPolygonSource()
            source.SetNumberOfSides(64)
            source.GeneratePolygonOff()
            mapper = vtk.vtkPolyDataMapper2D()
            mapper.SetInputConnection(source.GetOutputPort())
            actor = vtk.vtkActor2D()
            actor.SetMapper(mapper)
            actor.GetProperty().SetLineWidth(1.5)
            renderer = view.renderWindow().GetRenderers().GetFirstRenderer()
            renderer.AddActor2D(actor)
            self._ring = (actor, source, renderer, view)
        actor, source, _renderer, _view = self._ring
        m = widget.mrmlSliceNode().GetXYToRAS()
        mm_per_px = float(np.linalg.norm([m.GetElement(i, 0) for i in range(3)]))
        logic = self.c.logic
        radius = self.diameter * min(logic.spacing_mm(logic.image.mpp)) / 2
        x, y = iren.GetEventPosition()
        source.SetCenter(x, y, 0)
        source.SetRadius(radius / max(mm_per_px, 1e-9))
        color = self._color if self._stroke is not None else self._next_color(iren)
        actor.GetProperty().SetColor(*(int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)))
        actor.SetVisibility(True)
        view.scheduleRender()

    def _next_color(self, iren) -> str:
        mode = "grow" if iren.GetControlKey() else "add" if iren.GetShiftKey() else "replace"
        return self.c.logic.spectrum.stroke_color(mode)

    def _hide_ring(self) -> None:
        if self._ring is not None:
            self._ring[0].SetVisibility(False)
            self._ring[3].scheduleRender()

    def _remove_ring(self) -> None:
        if self._ring is not None:
            actor, _source, renderer, view = self._ring
            renderer.RemoveActor2D(actor)
            view.scheduleRender()
            self._ring = None


# -- volcano chart ---------------------------------------------------------------------------
def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round tick values covering ``[lo, hi]``."""
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / count
    magnitude = 10 ** np.floor(np.log10(raw))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if m * magnitude >= raw)
    first = np.ceil(lo / step) * step
    return [float(v) for v in np.arange(first, hi + step * 1e-6, step)]


def format_q(q: float) -> str:
    """A q-value for display; 0 is an underflow, below the smallest double."""
    return f"{q:.2g}" if q > 0 else "< 1e-300"


def mz_decimals(width: float) -> int:
    """Decimals that tell bins ``width`` Da wide apart (one more than needed)."""
    return max(0, int(-np.floor(np.log10(width)))) + 1


class VolcanoChart(qt.QWidget):
    """Scatter of the bins of a :class:`ImzDeskLib.probing.Volcano`: log2 fold
    change across, −log10 q up. Significant bins take the colour of the probe
    they are higher in; bins whose q underflows to 0 are drawn as triangles on
    the top edge. Hover for a bin's values; click for its ion image."""

    MARGINS = (44, 10, 12, 34)  # left, top, right, bottom

    def __init__(self) -> None:
        qt.QWidget.__init__(self)
        self.setMouseTracking(True)
        self.setMinimumHeight(230)
        self.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Fixed)
        self.volcano = None
        self.colors = (SERIES[0], SERIES[1])
        self.alpha = 0.05
        self.min_log2_fc = 1.0
        self.highlight: int | None = None
        self.hover: int | None = None
        self.decimals = 2  # of the m/z shown
        self.on_pick = None  # callable(bin index)
        self._points: np.ndarray | None = None  # (n, 2) widget coordinates

    def set_result(self, volcano, colors, decimals: int = 2) -> None:
        self.volcano = volcano
        self.colors = colors
        self.decimals = decimals
        self.highlight = self.hover = None
        self.update()

    def set_thresholds(self, alpha: float, min_log2_fc: float) -> None:
        self.alpha, self.min_log2_fc = alpha, min_log2_fc
        self.update()

    def set_highlight(self, index: int | None) -> None:
        self.highlight = index
        self.update()

    # -- geometry ----------------------------------------------------------------------------
    def _y_top(self) -> float:
        """Highest −log10 q drawn to scale."""
        q = self.volcano.q
        finite = q[q > 0]
        top = float(-np.log10(finite.min())) if finite.size else 0.0
        return max(top, -np.log10(self.alpha) * 1.5)

    def _y_values(self) -> np.ndarray:
        """−log10 q, with q = 0 (an underflow) on the top edge."""
        q = self.volcano.q
        with np.errstate(divide="ignore"):
            y = -np.log10(q)
        return np.where(q > 0, y, self._y_top() * 1.06)

    def _ranges(self) -> tuple[float, float]:
        v = self.volcano
        x_max = max(float(np.abs(v.log2_fc).max()) if v.mz.size else 0.0, self.min_log2_fc * 1.5)
        return x_max * 1.06, self._y_top() * 1.06

    def _plot_rect(self) -> tuple[float, float, float, float]:
        left, top, right, bottom = self.MARGINS
        return left, top, self.width - right, self.height - bottom

    def _to_screen(self, fc, y) -> tuple[np.ndarray, np.ndarray]:
        x0, y0, x1, y1 = self._plot_rect()
        x_max, y_max = self._ranges()
        sx = x0 + (np.asarray(fc) + x_max) / (2 * x_max) * (x1 - x0)
        sy = y1 - np.asarray(y) / y_max * (y1 - y0)
        return sx, sy

    def _nearest(self, pos) -> int | None:
        if self._points is None or not len(self._points):
            return None
        d = np.hypot(self._points[:, 0] - pos.x(), self._points[:, 1] - pos.y())
        i = int(np.argmin(d))
        return i if d[i] <= 8 else None

    # -- painting ----------------------------------------------------------------------------
    def paintEvent(self, event) -> None:
        p = qt.QPainter()
        p.begin(self)
        try:
            self._paint(p)
        except Exception:
            log.exception("volcano chart")
        finally:
            p.end()

    def _paint(self, p) -> None:
        p.setRenderHint(qt.QPainter.Antialiasing)
        pal = self.palette
        text = pal.color(qt.QPalette.WindowText)
        faint = qt.QColor(text)
        faint.setAlpha(28)
        soft = qt.QColor(text)
        soft.setAlpha(150)
        font = qt.QFont(self.font)
        font.setPointSizeF(max(font.pointSizeF() - 1, 7))
        p.setFont(font)
        if self.volcano is None:
            p.setPen(soft)
            p.drawText(
                self.rect,
                qt.Qt.AlignCenter | qt.Qt.TextWordWrap,
                _("Paint two probes, then compare them to see which peaks differ."),
            )
            self._points = None
            return
        v = self.volcano
        x0, y0, x1, y1 = self._plot_rect()
        x_max, _y_max = self._ranges()

        # grid, ticks and axis titles
        for t in nice_ticks(-x_max, x_max):
            sx, _sy = self._to_screen(t, 0)
            p.setPen(faint)
            p.drawLine(qt.QPointF(float(sx), y0), qt.QPointF(float(sx), y1))
            p.setPen(soft)
            p.drawText(qt.QRectF(float(sx) - 20, y1 + 2, 40, 14), qt.Qt.AlignHCenter, f"{t:g}")
        for t in nice_ticks(0, self._y_top(), 4):
            _sx, sy = self._to_screen(0, t)
            p.setPen(faint)
            p.drawLine(qt.QPointF(x0, float(sy)), qt.QPointF(x1, float(sy)))
            p.setPen(soft)
            p.drawText(
                qt.QRectF(0, float(sy) - 7, x0 - 4, 14),
                qt.Qt.AlignRight | qt.Qt.AlignVCenter,
                f"{t:g}",
            )
        p.setPen(soft)
        p.drawText(
            qt.QRectF(x0, y1 + 16, x1 - x0, 16),
            qt.Qt.AlignHCenter,
            _("log2 fold change (A / B)"),
        )
        p.save()
        p.translate(10, (y0 + y1) / 2)
        p.rotate(-90)
        p.drawText(qt.QRectF(-60, -8, 120, 16), qt.Qt.AlignHCenter, _("−log10 q"))
        p.restore()

        # thresholds
        pen = qt.QPen(soft)
        pen.setStyle(qt.Qt.DashLine)
        pen.setWidthF(1.0)
        p.setPen(pen)
        _sx, sy = self._to_screen(0, -np.log10(self.alpha))
        p.drawLine(qt.QPointF(x0, float(sy)), qt.QPointF(x1, float(sy)))
        for fc in (-self.min_log2_fc, self.min_log2_fc):
            sx, _sy = self._to_screen(fc, 0)
            p.drawLine(qt.QPointF(float(sx), y0), qt.QPointF(float(sx), y1))

        # points: not significant first, then each probe's
        ys = self._y_values()
        sx, sy = self._to_screen(v.log2_fc, ys)
        self._points = np.column_stack([sx, sy])
        hits = v.significant(self.alpha, self.min_log2_fc)
        grey = qt.QColor("#9AA0A6" if is_dark() else "#868E96")
        grey.setAlpha(110)
        capped = v.q <= 0
        p.setPen(qt.Qt.NoPen)
        p.setBrush(grey)
        for i in np.flatnonzero(~hits):
            self._mark(p, sx[i], sy[i], 2.2, capped[i])
        for color, side in zip(self.colors, (v.log2_fc > 0, v.log2_fc < 0), strict=True):
            c = qt.QColor(color)
            c.setAlpha(210)
            p.setBrush(c)
            for i in np.flatnonzero(hits & side):
                self._mark(p, sx[i], sy[i], 3.0, capped[i])

        # the m/z of the strongest hits, where their labels do not overlap
        p.setPen(text)
        metrics = p.fontMetrics()
        taken: list = []
        decimals = self.decimals
        for i in [i for i in v.ranking() if hits[i]][:12]:
            if len(taken) == 5:
                break
            label = f"{v.mz[i]:.{decimals}f}"
            w = (
                metrics.horizontalAdvance(label)
                if hasattr(metrics, "horizontalAdvance")
                else metrics.width(label)
            )
            h = metrics.height()
            tx = float(sx[i]) + (5 if v.log2_fc[i] >= 0 else -5 - w)
            tx = min(max(tx, x0), x1 - w)
            ty = min(max(float(sy[i]) - 4, y0 + h), y1)
            rect = qt.QRectF(tx, ty - h, w, h)
            if any(rect.intersects(r) for r in taken):
                continue
            taken.append(rect)
            p.drawText(qt.QPointF(tx, ty - metrics.descent()), label)

        # the hovered and the picked bin
        for index, width in ((self.hover, 1.5), (self.highlight, 2.0)):
            if index is None or index >= len(sx):
                continue
            ring = qt.QPen(text)
            ring.setWidthF(width)
            p.setPen(ring)
            p.setBrush(qt.Qt.NoBrush)
            p.drawEllipse(qt.QPointF(float(sx[index]), float(sy[index])), 5.5, 5.5)

    @staticmethod
    def _mark(p, x, y, r: float, capped: bool) -> None:
        """A dot, or a triangle pointing up for a q that underflowed."""
        x, y = float(x), float(y)
        if not capped:
            p.drawEllipse(qt.QPointF(x, y), r, r)
            return
        path = qt.QPainterPath()
        path.moveTo(x, y - r * 1.3)
        path.lineTo(x + r * 1.2, y + r * 0.9)
        path.lineTo(x - r * 1.2, y + r * 0.9)
        path.closeSubpath()
        p.drawPath(path)

    # -- mouse -------------------------------------------------------------------------------
    def describe(self, i: int) -> str:
        v = self.volcano
        return _("m/z {mz}\nlog2 FC {fc}\nq {q}\nmean A {a} · B {b}").format(
            mz=f"{v.mz[i]:.{self.decimals}f}",
            fc=f"{v.log2_fc[i]:+.2f}",
            q=format_q(v.q[i]),
            a=f"{v.mean_a[i]:.3g}",
            b=f"{v.mean_b[i]:.3g}",
        )

    def mouseMoveEvent(self, event) -> None:
        i = self._nearest(event.pos())
        if i != self.hover:
            self.hover = i
            self.update()
        if i is None:
            qt.QToolTip.hideText()
        else:
            qt.QToolTip.showText(event.globalPos(), self.describe(i), self)

    def mousePressEvent(self, event) -> None:
        i = self._nearest(event.pos())
        if i is not None and event.button() == qt.Qt.LeftButton:
            self.set_highlight(i)
            if self.on_pick is not None:
                self.on_pick(i)

    def leaveEvent(self, event) -> None:
        if self.hover is not None:
            self.hover = None
            self.update()


# -- the page --------------------------------------------------------------------------------
class _KeyFilter(qt.QObject):
    """Delete or Backspace in the probe list removes the selected probe."""

    def __init__(self, widget, on_delete) -> None:
        qt.QObject.__init__(self, widget)
        self.on_delete = on_delete

    def eventFilter(self, obj, event):
        if event.type() == qt.QEvent.KeyPress and event.key() in (
            qt.Qt.Key_Delete,
            qt.Qt.Key_Backspace,
        ):
            self.on_delete()
            return True
        return False


class ProbingPage(Page):
    """Probes of the open image, the spectrum plot and two-probe comparisons."""

    def __init__(self, controller) -> None:
        Page.__init__(
            self,
            "probing",
            _("Probing"),
            "crosshair",
            _("Probing (probes, spectra and comparisons)"),
        )
        self.c = controller
        self.probes: list = []
        self.result = None  # (Volcano, key of the probes compared)
        b = self.body

        # probes ---------------------------------------------------------------------------
        self.visible_button = flat_button("eye", "", checkable=True)
        self.visible_button.checked = True
        self.remove_button = flat_button("minus", _("Remove the selected probe (Delete)"))
        self.clear_button = flat_button("x", _("Remove every probe"))
        b.addWidget(
            section(_("Probes"), self.visible_button, self.remove_button, self.clear_button)
        )
        self.list = qt.QListWidget()
        self.list.objectName = "ProbeList"
        self.list.contextMenuPolicy = qt.Qt.CustomContextMenu
        self.list.selectionMode = qt.QAbstractItemView.SingleSelection
        self.list.iconSize = qt.QSize(12, 12)
        self.list.toolTip = _("Right-click a probe to compare or remove it.")
        self._key_filter = _KeyFilter(self.list, self.remove_selected)
        self.list.installEventFilter(self._key_filter)
        b.addWidget(self.list)
        self.empty_label = muted(_("No probes yet."))
        b.addWidget(self.empty_label)
        size_row = qt.QHBoxLayout()
        size_row.addWidget(qt.QLabel(_("Brush")))
        self.brush_slider = qt.QSlider(qt.Qt.Horizontal)
        self.brush_slider.setRange(1, MAX_BRUSH)
        try:
            brush = int(setting("ProbeBrush", 1))
        except (TypeError, ValueError):
            brush = 1
        self.brush_slider.value = max(1, min(MAX_BRUSH, brush))
        self.brush_value = qt.QLabel("")
        self.brush_value.setMinimumWidth(44)
        size_row.addWidget(self.brush_slider, 1)
        size_row.addWidget(self.brush_value)
        b.addLayout(size_row)
        b.addWidget(
            hint(
                _(
                    "With the Probe tool (P), click a pixel or paint a region: it replaces the "
                    "other probes. Shift adds another probe (up to eight), Ctrl adds to the "
                    "selected one. [ and ] change the brush."
                )
            )
        )

        # spectrum -------------------------------------------------------------------------
        b.addWidget(section(_("Spectrum")))
        row = qt.QHBoxLayout()
        self.spectrum_button = button(_("Show plot"), "chart-line", _("Show the spectrum plot (S)"))
        self.spectrum_button.checkable = True
        self.mean_button = button(_("Mean spectrum"), "sigma", _("Plot the mean of every spectrum"))
        self.mean_button.checkable = True
        row.addWidget(self.spectrum_button)
        row.addWidget(self.mean_button)
        b.addLayout(row)
        b.addWidget(hint(_("A region plots its mean spectrum. Click the plot for an ion image.")))

        # comparison -----------------------------------------------------------------------
        self.copy_button = flat_button("copy", _("Copy every bin's statistics as a table"))
        b.addWidget(section(_("Compare"), self.copy_button))
        fl = form()
        self.a_combo = qt.QComboBox()
        self.b_combo = qt.QComboBox()
        fl.addRow(_("A"), self.a_combo)
        fl.addRow(_("B"), self.b_combo)
        try:
            width = float(setting("ProbeBinWidth", 1.0))
        except (TypeError, ValueError):
            width = 1.0
        self.width_spin = double_spin(0.001, 100, width, 0.1, 3)
        self.width_spin.suffix = " Da"
        self.width_spin.toolTip = _("Width of the m/z bins compared")
        fl.addRow(_("Bins"), self.width_spin)
        self.norm_combo = qt.QComboBox()
        for key, label in NORMALIZATIONS:
            self.norm_combo.addItem(label, key)
        self.norm_combo.toolTip = _(
            "Each spectrum is normalised first, so peaks are compared by their share of "
            "the spectrum rather than by overall signal"
        )
        fl.addRow(_("Normalisation"), self.norm_combo)
        b.addLayout(fl)
        self.compare_button = primary_button(_("Compare A with B"), "chart-scatter")
        b.addWidget(self.compare_button)
        self.status = muted("")
        b.addWidget(self.status)
        self.chart = VolcanoChart()
        b.addWidget(self.chart)
        th = qt.QHBoxLayout()
        th.addWidget(qt.QLabel(_("q <")))
        self.alpha_spin = double_spin(0.0001, 1, 0.05, 0.01, 4)
        self.alpha_spin.toolTip = _("False discovery rate (Benjamini–Hochberg)")
        th.addWidget(self.alpha_spin, 1)
        th.addSpacing(8)
        th.addWidget(qt.QLabel(_("|log2 FC| ≥")))
        self.fc_spin = double_spin(0, 20, 1.0, 0.25, 2)
        self.fc_spin.toolTip = _("Smallest fold change counted (1 is twice as intense)")
        th.addWidget(self.fc_spin, 1)
        b.addLayout(th)
        self.table = qt.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["m/z", "log2 FC", "q"])
        self.table.verticalHeader().hide()
        self.table.editTriggers = qt.QAbstractItemView.NoEditTriggers
        self.table.selectionBehavior = qt.QAbstractItemView.SelectRows
        self.table.selectionMode = qt.QAbstractItemView.SingleSelection
        self.table.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        self.table.setMinimumHeight(160)
        self.table.toolTip = _("Click a peak for its ion image")
        b.addWidget(self.table)
        b.addWidget(
            hint(
                _(
                    "Pixels are compared bin by bin with a Mann–Whitney U test, corrected for "
                    "the number of bins. Neighbouring pixels are not independent, so read the "
                    "q-values as a ranking of the peaks rather than as proof."
                )
            )
        )
        self.finish()

        self.list.connect("currentRowChanged(int)", self._on_row)
        self.list.connect("customContextMenuRequested(QPoint)", self._on_menu)
        self.visible_button.connect("toggled(bool)", lambda on: self.c.set_probes_visible(on))
        self.remove_button.connect("clicked()", self.remove_selected)
        self.clear_button.connect("clicked()", lambda: self.c.clear_probes())
        self.brush_slider.connect("valueChanged(int)", self._on_brush)
        self.spectrum_button.connect("toggled(bool)", lambda on: self.c.set_spectrum_visible(on))
        self.mean_button.connect("toggled(bool)", lambda on: self.c.set_mean_visible(on))
        self.compare_button.connect("clicked()", lambda: self.c.compare_probes())
        self.copy_button.connect("clicked()", self.copy_result)
        self.alpha_spin.connect("valueChanged(double)", lambda _v: self._refresh_result())
        self.fc_spin.connect("valueChanged(double)", lambda _v: self._refresh_result())
        self.width_spin.connect(
            "valueChanged(double)", lambda v: set_setting("ProbeBinWidth", float(v))
        )
        self.table.connect("cellClicked(int,int)", self._on_table_click)
        self.chart.on_pick = self._on_chart_pick
        self._on_brush(self.brush_slider.value)
        self.update_probes([], None)

    # -- probes ------------------------------------------------------------------------------
    def update_probes(self, probes, selected) -> None:
        """Show ``probes`` (with ``selected`` current) in the list and the A/B choices."""
        self.probes = list(probes)
        self.list.blockSignals(True)
        self.list.clear()
        for p in self.probes:
            text = p.label + (_(" · computing…") if p.pending else "")
            item = qt.QListWidgetItem(swatch(p.color), text)
            item.setToolTip(
                _("{n} pixels with a spectrum").format(n=f"{p.size:,}")
                if p.size > 1
                else _("One pixel")
            )
            self.list.addItem(item)
        if selected in self.probes:
            self.list.setCurrentRow(self.probes.index(selected))
        self.list.blockSignals(False)
        rows = max(len(self.probes), 1)
        self.list.setFixedHeight(min(rows, 8) * (self.list.sizeHintForRow(0) or 22) + 6)
        self.list.visible = bool(self.probes)
        self.empty_label.visible = not self.probes
        self.remove_button.enabled = self.clear_button.enabled = bool(self.probes)
        self._fill_combos()
        self._refresh_result()

    def _fill_combos(self) -> None:
        picked = [self.a_combo.currentData, self.b_combo.currentData]
        regions = [p for p in self.probes if p.size >= 2]
        ids = [p.segment_id for p in regions]
        for combo in (self.a_combo, self.b_combo):
            combo.blockSignals(True)
            combo.clear()
            for p in regions:
                combo.addItem(swatch(p.color), p.label, p.segment_id)
        # keep the choices; otherwise the first two regions
        default = list(ids[:2])
        for i, combo in enumerate((self.a_combo, self.b_combo)):
            sid = picked[i] if picked[i] in ids else None
            if sid is None:
                free = [s for s in ids if s not in (picked[1 - i], *default[:i])]
                sid = default[i] if i < len(default) else (free[0] if free else None)
            combo.setCurrentIndex(ids.index(sid) if sid in ids else -1)
            combo.blockSignals(False)
        self.compare_button.enabled = len(regions) >= 2

    def show_visible(self, on: bool) -> None:
        """Show whether the probes are shown on the image, without emitting anything."""
        from .icons import icon
        from .style import ACCENT

        b = self.visible_button
        b.blockSignals(True)
        b.checked = on
        b.blockSignals(False)
        b.setIcon(icon("eye" if on else "eye-off", active=ACCENT))
        b.toolTip = _("Hide the probes on the image") if on else _("Show the probes on the image")

    def selected_probe(self):
        row = self.list.currentRow
        return self.probes[row] if 0 <= row < len(self.probes) else None

    def remove_selected(self) -> None:
        probe = self.selected_probe()
        if probe is not None:
            self.c.remove_probe(probe)

    def _on_row(self, row: int) -> None:
        self.c.select_probe(self.probes[row] if 0 <= row < len(self.probes) else None)

    def _on_menu(self, pos) -> None:
        item = self.list.itemAt(pos)
        if item is None:
            return
        probe = self.probes[self.list.row(item)]
        menu = qt.QMenu(self.list)
        as_a = menu.addAction(_("Compare as A"))
        as_b = menu.addAction(_("Compare as B"))
        as_a.enabled = as_b.enabled = probe.size >= 2
        menu.addSeparator()
        remove = menu.addAction(_("Remove"))
        remove_all = menu.addAction(_("Remove all"))
        chosen = menu.exec_(self.list.mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == remove:
            self.c.remove_probe(probe)
        elif chosen == remove_all:
            self.c.clear_probes()
        elif chosen in (as_a, as_b):
            combo, other = (
                (self.a_combo, self.b_combo) if chosen == as_a else (self.b_combo, self.a_combo)
            )
            index = combo.findData(probe.segment_id)
            if other.currentData == probe.segment_id:
                other.setCurrentIndex(combo.currentIndex)  # swap
            combo.setCurrentIndex(index)

    def _on_brush(self, value: int) -> None:
        self.brush_value.text = _("{n} px").format(n=value)
        set_setting("ProbeBrush", int(value))
        self.c.set_probe_brush(int(value))

    def change_brush(self, delta: int) -> None:
        self.brush_slider.value = max(1, min(MAX_BRUSH, self.brush_slider.value + delta))

    # -- comparison --------------------------------------------------------------------------
    def comparison(self):
        """``(probe A, probe B, bin width, normalisation)`` chosen, or ``None``."""
        by_id = {p.segment_id: p for p in self.probes}
        a = by_id.get(self.a_combo.currentData)
        b = by_id.get(self.b_combo.currentData)
        if a is None or b is None:
            return None
        return a, b, float(self.width_spin.value), self.norm_combo.currentData

    @staticmethod
    def compared(a, b) -> tuple:
        return (a.segment_id, a.version, b.segment_id, b.version)

    def set_busy(self, busy: bool) -> None:
        self.compare_button.enabled = not busy and self.a_combo.count >= 2
        if busy:
            self.status.text = _("Comparing…")

    def show_result(self, volcano, a, b, width: float) -> None:
        self.result = (
            volcano,
            self.compared(a, b),
            (a.color, b.color),
            (a.number, b.number),
            (a.size, b.size),
            mz_decimals(width),
        )
        self.chart.set_result(volcano, (a.color, b.color), self.result[5])
        self._refresh_result()

    def clear_result(self) -> None:
        self.result = None
        self.chart.set_result(None, self.chart.colors)
        self._refresh_result()

    def _refresh_result(self) -> None:
        alpha, min_fc = float(self.alpha_spin.value), float(self.fc_spin.value)
        self.chart.set_thresholds(alpha, min_fc)
        self.table.setRowCount(0)
        self.copy_button.enabled = self.result is not None
        if self.result is None:
            self.status.text = ""
            return
        volcano, key, colors, numbers, sizes, decimals = self.result
        hits = volcano.significant(alpha, min_fc)
        up = int((hits & (volcano.log2_fc > 0)).sum())
        down = int((hits & (volcano.log2_fc < 0)).sum())
        current = {p.segment_id: p for p in self.probes}
        a, b = current.get(key[0]), current.get(key[2])
        stale = a is None or b is None or self.compared(a, b) != key

        def pixels(n: int, total: int) -> str:
            if n == total:
                return _("{n} px").format(n=f"{n:,}")
            return _("{n} of {total} px").format(n=f"{n:,}", total=f"{total:,}")

        text = _("{a} ({na}) vs {b} ({nb}): {up} bins higher in A, {down} in B.").format(
            a=numbers[0],
            b=numbers[1],
            na=pixels(volcano.n_a, sizes[0]),
            nb=pixels(volcano.n_b, sizes[1]),
            up=up,
            down=down,
        )
        if stale:
            text += " " + _("(the probes changed since: compare again)")
        self.status.text = text
        order = [i for i in volcano.ranking() if hits[i]][:MAX_ROWS]
        self.table.setRowCount(len(order))
        for row, i in enumerate(order):
            color = qt.QColor(colors[0] if volcano.log2_fc[i] > 0 else colors[1])
            for col, value in enumerate(
                (
                    f"{volcano.mz[i]:.{decimals}f}",
                    f"{volcano.log2_fc[i]:+.2f}",
                    format_q(volcano.q[i]),
                )
            ):
                item = qt.QTableWidgetItem(value)
                item.setData(qt.Qt.UserRole, int(i))
                if col == 1:
                    item.setForeground(qt.QBrush(color))
                self.table.setItem(row, col, item)
        self._order = order

    def _on_table_click(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item is None or self.result is None:
            return
        i = int(item.data(qt.Qt.UserRole))
        self.chart.set_highlight(i)
        self.c.show_ion_at(float(self.result[0].mz[i]))

    def _on_chart_pick(self, i: int) -> None:
        if self.result is None:
            return
        for row in range(self.table.rowCount):
            item = self.table.item(row, 0)
            if item is not None and int(item.data(qt.Qt.UserRole)) == i:
                self.table.selectRow(row)
                self.table.scrollToItem(item)
                break
        else:
            self.table.clearSelection()
        self.c.show_ion_at(float(self.result[0].mz[i]))

    def copy_result(self) -> None:
        if self.result is None:
            return
        v = self.result[0]
        lines = ["mz\tlog2_fc\tp\tq\tmean_a\tmean_b"]
        for i in v.ranking():
            lines.append(
                f"{v.mz[i]:.6g}\t{v.log2_fc[i]:.6g}\t{v.p[i]:.6g}\t{v.q[i]:.6g}"
                f"\t{v.mean_a[i]:.6g}\t{v.mean_b[i]:.6g}"
            )
        qt.QApplication.clipboard().setText("\n".join(lines) + "\n")
        slicer.util.showStatusMessage(_("Copied {n} bins.").format(n=len(v.mz)), 2000)

    # -- image -------------------------------------------------------------------------------
    def update_image(self, image) -> None:
        has = image is not None
        for w in (
            self.list,
            self.brush_slider,
            self.spectrum_button,
            self.mean_button,
            self.width_spin,
            self.norm_combo,
            self.a_combo,
            self.b_combo,
        ):
            w.enabled = has
        if not has:
            self.clear_result()
