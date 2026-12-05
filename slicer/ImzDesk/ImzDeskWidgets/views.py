"""View layouts used by imzDesk.

- the MSI alone, or the MSI and the optical image side by side ("split"),
  either with a spectrum plot underneath;
- the modeling dashboard (an ordinary Qt widget placed in the view area by a
  singleton view factory) beside the red view, which shows predictions.
"""

from __future__ import annotations

import slicer

LAYOUT_MSI = 15100
LAYOUT_MSI_PLOT = 15101
LAYOUT_SPLIT = 15102
LAYOUT_SPLIT_PLOT = 15103
LAYOUT_MODELING = 15104
DASHBOARD_TAG = "imzDeskDashboard"

# kept for code that still uses the old names
LAYOUT_IMAGE_PLOT = LAYOUT_MSI_PLOT
LAYOUT_SIDE = LAYOUT_SPLIT
LAYOUT_SIDE_PLOT = LAYOUT_SPLIT_PLOT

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
_SPLIT = f"""<layout type="horizontal" split="true">
 <item splitSize="500">{_RED}</item>
 <item splitSize="500">{_YELLOW}</item>
</layout>"""

LAYOUTS = {
    LAYOUT_MSI: f"""<layout type="horizontal"><item>{_RED}</item></layout>""",
    LAYOUT_MSI_PLOT: f"""<layout type="vertical" split="true">
 <item splitSize="800">{_RED}</item>
 <item splitSize="200">{_PLOT}</item>
</layout>""",
    LAYOUT_SPLIT: _SPLIT,
    LAYOUT_SPLIT_PLOT: f"""<layout type="vertical" split="true">
 <item splitSize="800">{_SPLIT}</item>
 <item splitSize="200">{_PLOT}</item>
</layout>""",
    LAYOUT_MODELING: f"""<layout type="horizontal" split="true">
 <item splitSize="1100"><{DASHBOARD_TAG}></{DASHBOARD_TAG}></item>
 <item splitSize="450">{_RED}</item>
</layout>""",
}

_factory = None


def register_dashboard(widget) -> None:
    """Make ``widget`` the content of the modeling dashboard view (once per session)."""
    global _factory
    lm = slicer.app.layoutManager()
    if lm is None:
        return
    if _factory is None:
        _factory = slicer.qSlicerSingletonViewFactory()
        _factory.setTagName(DASHBOARD_TAG)
        lm.registerViewFactory(_factory)
    if _factory.widget() is not widget:
        _factory.setWidget(widget)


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


def layout_id(split: bool, spectrum: bool) -> int:
    """The image layout for these options."""
    if split:
        return LAYOUT_SPLIT_PLOT if spectrum else LAYOUT_SPLIT
    return LAYOUT_MSI_PLOT if spectrum else LAYOUT_MSI


def set_layout(side_by_side: bool, spectrum: bool) -> bool:
    """Switch to one of the image layouts; all slice views show axial slices.

    Returns whether the layout changed (views then need fitting again).
    """
    return apply_layout(layout_id(side_by_side, spectrum))


def apply_layout(layout: int) -> bool:
    """Switch to ``layout``; returns whether it changed."""
    lm = slicer.app.layoutManager()
    if lm is None:
        return False
    register_layouts()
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
    """Fit a slice view to its background volume (repeated once the views are laid out)."""
    import qt

    def fit() -> None:
        lm = slicer.app.layoutManager()
        widget = lm.sliceWidget(name) if lm is not None else None
        if widget is not None:
            widget.sliceLogic().FitSliceToAll()

    fit()
    qt.QTimer.singleShot(0, fit)
