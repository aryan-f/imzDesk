"""Spectrum plot: the spectrum of a picked pixel, or the mean spectrum."""

from __future__ import annotations

import numpy as np
from slicer.i18n import tr as _

import slicer

from .views import slice_node_id


class SpectrumView:
    """Owns the table, plot and point nodes that show one spectrum.

    Parameters
    ----------
    logic : ImzDeskLogic
        For the current image and its geometry.
    """

    def __init__(self, logic) -> None:
        self.logic = logic
        self.table = None
        self.series = None
        self.chart = None
        self.point = None
        self._observer = None
        self.pixel: tuple[int, int] | None = None

    # -- nodes -----------------------------------------------------------------------------
    def _ensure_plot(self) -> None:
        scene = slicer.mrmlScene
        if self.table is None or not scene.IsNodePresent(self.table):
            self.table = scene.AddNewNodeByClass("vtkMRMLTableNode", "imzDesk spectrum")
            self.series = scene.AddNewNodeByClass("vtkMRMLPlotSeriesNode", "Spectrum")
            self.series.SetAndObserveTableNodeID(self.table.GetID())
            self.series.SetXColumnName("m/z")
            self.series.SetYColumnName("Intensity")
            self.series.SetPlotType(slicer.vtkMRMLPlotSeriesNode.PlotTypeScatter)
            self.series.SetColor(0.12, 0.47, 0.71)
            self.chart = scene.AddNewNodeByClass("vtkMRMLPlotChartNode", "imzDesk spectrum")
            self.chart.AddAndObservePlotSeriesNodeID(self.series.GetID())
            self.chart.SetXAxisTitle("m/z")
            self.chart.SetYAxisTitle(_("Intensity"))
            self.chart.SetLegendVisibility(False)
        lm = slicer.app.layoutManager()
        if lm is not None and lm.plotViewCount > 0:
            view = lm.plotWidget(0).mrmlPlotViewNode()
            view.SetPlotChartNodeID(self.chart.GetID())

    def ensure_point(self):
        """The markup point the user drags to pick a pixel (shown in the red view only)."""
        scene = slicer.mrmlScene
        if self.point is None or not scene.IsNodePresent(self.point):
            self.point = scene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", "Spectrum pixel")
            self.point.SetMaximumNumberOfControlPoints(1)
            self.point.SetMarkupLabelFormat(_("spectrum"))
            self.point.CreateDefaultDisplayNodes()
            display = self.point.GetDisplayNode()
            display.SetSelectedColor(0.12, 0.47, 0.71)
            display.SetGlyphScale(2.0)
            red = slice_node_id("Red")
            if red:
                display.SetViewNodeIDs([red])
            self._observer = self.point.AddObserver(
                slicer.vtkMRMLMarkupsNode.PointModifiedEvent, self._on_point
            )
            self.point.AddObserver(
                slicer.vtkMRMLMarkupsNode.PointPositionDefinedEvent, self._on_point
            )
        return self.point

    def clear(self) -> None:
        """Remove every node (when the image closes)."""
        for node in (self.point, self.series, self.chart, self.table):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self.forget()

    def forget(self) -> None:
        """Drop node references (after a scene close)."""
        self.table = self.series = self.chart = self.point = None
        self.pixel = None

    # -- content ---------------------------------------------------------------------------
    def _on_point(self, caller=None, event=None) -> None:
        if self.point is None or self.point.GetNumberOfDefinedControlPoints() == 0:
            return
        pos = [0.0, 0.0, 0.0]
        self.point.GetNthControlPointPositionWorld(0, pos)
        yx = self.logic.ras_to_pixel(pos)
        if yx is not None:
            self.show_pixel(*yx)

    def show_pixel(self, y: int, x: int) -> None:
        """Plot the spectrum of pixel ``(y, x)``."""
        image = self.logic.image
        if image is None:
            return
        if (y, x) == self.pixel:
            return
        self.pixel = (y, x)
        mz, intensity = image.spectrum(y, x)
        self._plot(mz, intensity, _("Pixel ({y}, {x})").format(y=y, x=x), image.spectrum_type)

    def show_mean(self, mz: np.ndarray, intensity: np.ndarray) -> None:
        """Plot the mean spectrum."""
        self.pixel = None
        self._plot(mz, intensity, _("Mean spectrum"), self.logic.image.spectrum_type)

    def _plot(self, mz, intensity, title: str, spectrum_type: str) -> None:
        self._ensure_plot()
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
        self.series.SetMarkerStyle(slicer.vtkMRMLPlotSeriesNode.MarkerStyleNone)
        self.series.SetLineStyle(slicer.vtkMRMLPlotSeriesNode.LineStyleSolid)
        self.chart.SetTitle(title)
