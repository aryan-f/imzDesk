"""View layouts used by imzDesk: the image alone, with the optical image beside it,
and either of those with a spectrum plot underneath."""

from __future__ import annotations

import qt

import slicer

LAYOUT_IMAGE_PLOT = 15101
LAYOUT_SIDE = 15102
LAYOUT_SIDE_PLOT = 15103

_SLICE = """<view class="vtkMRMLSliceNode" singletontag="{tag}">
 <property name="orientation" action="default">Axial</property>
 <property name="viewlabel" action="default">{label}</property>
 <property name="viewcolor" action="default">{color}</property>
</view>"""
_RED = _SLICE.format(tag="Red", label="R", color="#F34A33")
_YELLOW = _SLICE.format(tag="Yellow", label="Y", color="#EDD54C")
_PLOT = """<view class="vtkMRMLPlotViewNode" singletontag="PlotView1">
 <property name="viewlabel" action="default">P</property>
</view>"""
_SIDE = f"""<layout type="horizontal" split="true">
 <item>{_RED}</item>
 <item>{_YELLOW}</item>
</layout>"""

LAYOUTS = {
    LAYOUT_IMAGE_PLOT: f"""<layout type="vertical" split="true">
 <item splitSize="600">{_RED}</item>
 <item splitSize="300">{_PLOT}</item>
</layout>""",
    LAYOUT_SIDE: _SIDE,
    LAYOUT_SIDE_PLOT: f"""<layout type="vertical" split="true">
 <item splitSize="600">{_SIDE}</item>
 <item splitSize="300">{_PLOT}</item>
</layout>""",
}


def register_layouts() -> None:
    """Make the custom layouts known to the layout manager (idempotent)."""
    lm = slicer.app.layoutManager()
    if lm is None:
        return
    node = lm.layoutLogic().GetLayoutNode()
    for layout_id, xml in LAYOUTS.items():
        if node.IsLayoutDescription(layout_id):
            node.SetLayoutDescription(layout_id, xml)
        else:
            node.AddLayoutDescription(layout_id, xml)


def set_layout(side_by_side: bool, spectrum: bool) -> bool:
    """Switch to one of the imzDesk layouts; all slice views show axial slices.

    Returns whether the layout changed (views then need fitting again).
    """
    lm = slicer.app.layoutManager()
    if lm is None:
        return False
    register_layouts()
    if side_by_side:
        layout = LAYOUT_SIDE_PLOT if spectrum else LAYOUT_SIDE
    else:
        layout = (
            LAYOUT_IMAGE_PLOT
            if spectrum
            else slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView
        )
    changed = lm.layout != layout
    lm.setLayout(layout)
    for name in ("Red", "Yellow"):
        widget = lm.sliceWidget(name)
        if widget is not None:
            widget.mrmlSliceNode().SetOrientationToAxial()
    for display in slicer.util.getNodesByClass("vtkMRMLSliceDisplayNode"):
        display.SetIntersectingSlicesVisibility(False)
    return changed


def slice_node_id(name: str) -> str | None:
    """MRML id of the slice node of view ``name`` (``"Red"``, ``"Yellow"``)."""
    node = slicer.mrmlScene.GetSingletonNode(name, "vtkMRMLSliceNode")
    return node.GetID() if node is not None else None


def fit_slice(name: str) -> None:
    """Fit a slice view to its background volume.

    The fit is repeated once the event loop has laid out the views, as a view
    that was just created or resized still reports its old size.
    """

    def fit() -> None:
        lm = slicer.app.layoutManager()
        widget = lm.sliceWidget(name) if lm is not None else None
        if widget is not None:
            widget.sliceLogic().FitSliceToAll()

    fit()
    qt.QTimer.singleShot(0, fit)
