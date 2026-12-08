"""Helpers shared by imzDesk's Segment Editor effects (magic wand, marquee and lasso)."""

from __future__ import annotations

import numpy as np

import slicer


def imzdesk_logic():
    """The logic of the imzDesk module panel, or ``None``."""
    try:
        widget = slicer.modules.imzdesk.widgetRepresentation()
    except AttributeError:
        return None
    if widget is None:
        return None
    return getattr(widget.self(), "logic", None)


def apply_mask(scripted_effect, source, mask: np.ndarray, remove: bool = False) -> None:
    """Add ``mask`` (``(h, w)`` bool) to the selected segment, or remove it. Undoable;
    the workbench gives locked classes back any pixels this takes from them."""
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    modifier = slicer.vtkOrientedImageData()
    modifier.SetExtent(source.GetExtent())
    m = vtk.vtkMatrix4x4()
    source.GetImageToWorldMatrix(m)
    modifier.SetImageToWorldMatrix(m)
    modifier.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    dims = modifier.GetDimensions()
    arr = vtk_to_numpy(modifier.GetPointData().GetScalars()).reshape(dims[2], dims[1], dims[0])
    arr[:] = 0
    arr[0][mask] = 1
    modifier.Modified()
    scripted_effect.saveStateForUndo()
    mode = (
        slicer.qSlicerSegmentEditorAbstractEffect.ModificationModeRemove
        if remove
        else slicer.qSlicerSegmentEditorAbstractEffect.ModificationModeAdd
    )
    scripted_effect.modifySelectedSegmentByLabelmap(modifier, mode)


def segment_color(scripted_effect) -> tuple[float, float, float]:
    """Colour of the selected segment (yellow when there is none)."""
    node = scripted_effect.parameterSetNode()
    seg_node = node.GetSegmentationNode() if node is not None else None
    sid = node.GetSelectedSegmentID() if node is not None else None
    segment = seg_node.GetSegmentation().GetSegment(sid) if seg_node is not None and sid else None
    return tuple(segment.GetColor()) if segment is not None else (1.0, 1.0, 0.2)
