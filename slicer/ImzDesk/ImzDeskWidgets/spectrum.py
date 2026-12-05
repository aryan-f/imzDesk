"""Spectrum plot: the spectra of picked pixels (up to eight, each in its own
colour with a matching marker on the image) and the mean spectrum."""

from __future__ import annotations

import numpy as np
from slicer.i18n import tr as _

import slicer

from .style import SERIES
from .views import slice_node_id

MAX_PROBES = len(SERIES)
MEAN_COLOR = "#868E96"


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

    def set(self, mz, intensity, spectrum_type: str) -> None:
        mz = np.asarray(mz, dtype=np.float64)
        intensity = np.asarray(intensity, dtype=np.float64)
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
        d.SetGlyphType(slicer.vtkMRMLMarkupsDisplayNode.Cross2D)
        d.SetGlyphScale(2.4)
        d.SetTextScale(0)
        d.SetPointLabelsVisibility(False)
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
        self.chart.SetTitle(_("Click a pixel to plot its spectrum") if empty else "")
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

    def _sync_chart(self) -> None:
        self._ensure_chart()
        self.chart.RemoveAllPlotSeriesNodeIDs()
        if self.mean is not None:
            self.chart.AddAndObservePlotSeriesNodeID(self.mean.series.GetID())
        for p in self.probes:
            self.chart.AddAndObservePlotSeriesNodeID(p.spectrum.series.GetID())
        self._update_title()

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
        for series in (self.mean, self.placeholder):
            if series is not None:
                self._remove(series.nodes())
        self._remove((self.chart, self.point))
        self.forget()

    def forget(self) -> None:
        """Drop node references (after a scene close)."""
        self.chart = self.point = self.mean = self.placeholder = None
        self.probes = []
        self._number = 0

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
        probe.spectrum.set(mz, intensity, image.spectrum_type)
        r, a, _1 = yx_to_ras(spacing_mm(image.mpp)) @ [y, x, 1]
        probe.marker.AddControlPoint(r, a, 0)
        self.probes.append(probe)
        self._sync_chart()

    def show_mean(self, mz: np.ndarray, intensity: np.ndarray) -> None:
        """Plot the mean spectrum (behind the picked pixels)."""
        if self.mean is None or not slicer.mrmlScene.IsNodePresent(self.mean.series):
            self.mean = _Series(_("Mean spectrum"), MEAN_COLOR)
        self.mean.set(mz, intensity, self.logic.image.spectrum_type)
        self._sync_chart()

    def set_markers_visible(self, on: bool) -> None:
        for p in self.probes:
            d = p.marker.GetDisplayNode()
            if d is not None:
                d.SetVisibility(on)
