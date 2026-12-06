"""Magic wand Segment Editor effect for imzDesk images.

Click a pixel to add every similar pixel to the selected segment. Similarity is
the cosine similarity of spectra binned into 1-Da bins (spectral mode) or the
difference of the displayed values (display mode). The editor's masking
settings (overwrite, editable area) and the image's crop are respected.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import qt
import vtk
from SegmentEditorEffects import AbstractScriptedSegmentEditorEffect
from slicer.i18n import tr as _
from vtk.util.numpy_support import vtk_to_numpy

import slicer

log = logging.getLogger(__name__)

EFFECT_NAME = "Magic wand"


def imzdesk_logic():
    """The logic of the imzDesk module panel, or ``None``."""
    try:
        widget = slicer.modules.imzdesk.widgetRepresentation()
    except AttributeError:
        return None
    if widget is None:
        return None
    return getattr(widget.self(), "logic", None)


class MagicWandEffect(AbstractScriptedSegmentEditorEffect):
    """Select similar pixels with one click."""

    def __init__(self, scriptedEffect):
        scriptedEffect.name = EFFECT_NAME
        scriptedEffect.title = _("Magic wand")
        scriptedEffect.perSegment = True
        scriptedEffect.requireSegments = True
        AbstractScriptedSegmentEditorEffect.__init__(self, scriptedEffect)

    def clone(self):
        import qSlicerSegmentationsEditorEffectsPythonQt as effects

        cloned = effects.qSlicerSegmentEditorScriptedEffect(None)
        cloned.setPythonSource(__file__.replace("\\", "/"))
        return cloned

    def icon(self):
        path = os.path.join(os.path.dirname(__file__), "MagicWand.png")
        return qt.QIcon(path) if os.path.exists(path) else qt.QIcon()

    def helpText(self):
        return _(
            "<html>Click a pixel to add similar pixels to the selected segment."
            "<p><b>Rendered image</b>: difference of what the view shows (TIC or ion "
            "image within its contrast, or false-RGB colour), as a fraction of its range. "
            "<b>Spectra</b>: cosine similarity of the spectra (1-Da bins) to the "
            "clicked pixel's."
            "<p>Hold <b>Shift</b> while clicking to remove pixels instead.</html>"
        )

    # -- options ---------------------------------------------------------------------------
    def setupOptionsFrame(self):
        self.mode_combo = qt.QComboBox()
        self.mode_combo.addItem(_("Rendered image"), "display")
        self.mode_combo.addItem(_("Spectra (cosine similarity)"), "spectral")
        self.mode_combo.toolTip = _(
            "Rendered image: compare what the view shows (TIC or ion image with its "
            "contrast, or false-RGB colour). Spectra: compare spectra in 1-Da bins "
            "(slower; computed once per image)."
        )
        self.scriptedEffect.addLabeledOptionsWidget(_("Compare:"), self.mode_combo)

        self.threshold = qt.QDoubleSpinBox()
        self.threshold.setRange(0.0, 1.0)
        self.threshold.decimals = 3
        self.threshold.singleStep = 0.01
        self.threshold_label = self.scriptedEffect.addLabeledOptionsWidget(
            _("Min. similarity:"), self.threshold
        )

        self.contiguous = qt.QCheckBox(_("Contiguous (flood fill from the clicked pixel)"))
        self.scriptedEffect.addOptionsWidget(self.contiguous)
        self.diagonal = qt.QCheckBox(_("Connect diagonal neighbours"))
        self.scriptedEffect.addOptionsWidget(self.diagonal)
        self.status = qt.QLabel()
        self.status.wordWrap = True
        self.scriptedEffect.addOptionsWidget(self.status)

        self.mode_combo.connect("currentIndexChanged(int)", self.updateMRMLFromGUI)
        self.threshold.connect("valueChanged(double)", self.updateMRMLFromGUI)
        self.contiguous.connect("toggled(bool)", self.updateMRMLFromGUI)
        self.diagonal.connect("toggled(bool)", self.updateMRMLFromGUI)

    def setMRMLDefaults(self):
        self.scriptedEffect.setParameterDefault("Mode", "display")
        self.scriptedEffect.setParameterDefault("Similarity", 0.9)
        self.scriptedEffect.setParameterDefault("Tolerance", 0.1)
        self.scriptedEffect.setParameterDefault("Contiguous", 1)
        self.scriptedEffect.setParameterDefault("Diagonal", 0)

    def _mode(self) -> str:
        return self.scriptedEffect.parameter("Mode") or "display"

    def updateGUIFromMRML(self):
        mode = self._mode()
        widgets = (self.mode_combo, self.threshold, self.contiguous, self.diagonal)
        for w in widgets:
            w.blockSignals(True)
        self.mode_combo.setCurrentIndex(self.mode_combo.findData(mode))
        if mode == "spectral":
            self.threshold_label.text = _("Min. similarity:")
            self.threshold.toolTip = _("1 selects identical spectra only")
            self.threshold.value = self.scriptedEffect.doubleParameter("Similarity")
        else:
            self.threshold_label.text = _("Tolerance:")
            self.threshold.toolTip = _("Fraction of the value range; 0 selects equal values only")
            self.threshold.value = self.scriptedEffect.doubleParameter("Tolerance")
        self.contiguous.checked = self.scriptedEffect.integerParameter("Contiguous") != 0
        self.diagonal.checked = self.scriptedEffect.integerParameter("Diagonal") != 0
        for w in widgets:
            w.blockSignals(False)

    def updateMRMLFromGUI(self, *args):
        mode = self.mode_combo.currentData
        changed_mode = mode != self._mode()
        self.scriptedEffect.setParameter("Mode", mode)
        if not changed_mode:
            key = "Similarity" if mode == "spectral" else "Tolerance"
            self.scriptedEffect.setParameter(key, self.threshold.value)
        self.scriptedEffect.setParameter("Contiguous", int(self.contiguous.checked))
        self.scriptedEffect.setParameter("Diagonal", int(self.diagonal.checked))
        if changed_mode:
            self.updateGUIFromMRML()

    # -- interaction -----------------------------------------------------------------------
    def processInteractionEvents(self, callerInteractor, eventId, viewWidget):
        if viewWidget.className() != "qMRMLSliceWidget":
            return False
        if eventId != vtk.vtkCommand.LeftButtonPressEvent:
            return False
        if callerInteractor.GetControlKey() or callerInteractor.GetAltKey():
            return False
        logic = imzdesk_logic()
        if logic is None or logic.image is None:
            self.status.text = _("Open an image in the imzDesk module first.")
            return False
        source = self.scriptedEffect.sourceVolumeImageData()
        if source is None:
            return False
        i, j, _k = self.xyToIjk(callerInteractor.GetEventPosition(), viewWidget, source)
        ext = source.GetExtent()
        y, x = j - ext[2], i - ext[0]
        h, w = logic.image.shape
        if not (0 <= y < h and 0 <= x < w):
            return False
        try:
            mask = self.select(logic, (y, x), viewWidget)
        except Exception as exc:
            log.exception("magic wand failed")
            self.status.text = str(exc)
            return True
        if mask is None:
            return True
        self.apply(source, mask, remove=callerInteractor.GetShiftKey())
        self.status.text = _("{n} pixels selected.").format(n=int(mask.sum()))
        return True

    def select(self, logic, seed, viewWidget):
        """Boolean ``(h, w)`` mask of the pixels similar to ``seed``, or ``None``."""
        from ImzDeskLib.wand import intensity_wand, spectral_wand

        image = logic.image
        kwargs = {
            "contiguous": self.scriptedEffect.integerParameter("Contiguous") != 0,
            "connectivity": 2 if self.scriptedEffect.integerParameter("Diagonal") else 1,
            "allowed": image.crop_mask,
        }
        if self._mode() == "spectral":
            if image.pixel_index[seed] < 0:
                self.status.text = _("No spectrum at this pixel.")
                return None
            features = logic.wand_features()
            if features is None:
                return None
            threshold = self.scriptedEffect.doubleParameter("Similarity")
            return spectral_wand(features, image.pixel_index, seed, threshold, **kwargs)
        values = logic.displayed_values(viewWidget)
        tolerance = self.scriptedEffect.doubleParameter("Tolerance")
        return intensity_wand(values, seed, tolerance, **kwargs)

    def apply(self, source, mask: np.ndarray, remove: bool = False) -> None:
        """Add (or remove) ``mask`` to the selected segment, honouring the editor's masking."""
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
        self.scriptedEffect.saveStateForUndo()
        mode = (
            slicer.qSlicerSegmentEditorAbstractEffect.ModificationModeRemove
            if remove
            else slicer.qSlicerSegmentEditorAbstractEffect.ModificationModeAdd
        )
        node = self.scriptedEffect.parameterSetNode()
        mask_mode = node.GetMaskMode() if node is not None else None
        if remove and node is not None:
            # removing only touches the selected class, so the editable area (which
            # protects other classes' pixels when not overwriting) must not block it
            node.SetMaskMode(slicer.vtkMRMLSegmentationNode.EditAllowedEverywhere)
        try:
            self.scriptedEffect.modifySelectedSegmentByLabelmap(modifier, mode)
        finally:
            if remove and node is not None:
                node.SetMaskMode(mask_mode)
