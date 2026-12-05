"""Optical image: association, display (overlay or side by side) and landmark registration.

Two volume nodes share the optical pixels. *Registered* sits under a linear
transform that places it on the MSI (red view, as an overlay); *raw* stays in
the optical image's own frame (yellow view, for placing landmarks). Landmarks
are two markup lists whose ``n``-th points form pair ``n``: one in MSI space
(red view) and one in the raw optical frame (yellow view).
"""

from __future__ import annotations

import logging
from pathlib import Path

import ctk
import numpy as np
import qt
from slicer.i18n import tr as _

import slicer

from .common import double_spin
from .views import fit_slice, slice_node_id

log = logging.getLogger(__name__)

KIND_LABELS = {"rigid": _("Rigid"), "similarity": _("Similarity"), "affine": _("Affine")}
MSI_COLOR = (0.95, 0.29, 0.2)
OPTICAL_COLOR = (0.1, 0.6, 0.9)


class OpticalView:
    """Scene nodes and geometry of the current image's optical image."""

    def __init__(self, logic) -> None:
        self.logic = logic
        self.registered = None
        self.raw = None
        self.transform_node = None
        self.msi_points = None
        self.optical_points = None
        self.level0_spacing: tuple[float, float] | None = None
        self.fit_mpp: tuple[float, float] | None = None
        self.stored_kind = "affine"

    @property
    def loaded(self) -> bool:
        """Whether the optical volumes exist."""
        return self.raw is not None and slicer.mrmlScene.IsNodePresent(self.raw)

    def clear(self) -> None:
        """Remove every node."""
        for node in (
            self.registered,
            self.raw,
            self.transform_node,
            self.msi_points,
            self.optical_points,
        ):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self.forget()

    def forget(self) -> None:
        """Drop node references (after a scene close)."""
        self.registered = self.raw = self.transform_node = None
        self.msi_points = self.optical_points = None
        self.level0_spacing = self.fit_mpp = None

    # -- loading ---------------------------------------------------------------------------
    def read(self, job=None):
        """Read the display level of the optical image (safe in a worker thread).

        Returns
        -------
        pixels : ndarray of uint8, shape (h, w, 3)
        downsample : tuple of float
            ``(dy, dx)`` of the level relative to level 0.
        """
        from ImzDeskLib.geometry import pick_level

        image = self.logic.image
        optical = image.optical
        level = pick_level(
            optical.level_downsamples, optical.level_shapes, image.optical_mpp, image.mpp
        )
        if job is not None:
            job.report(0.1, _("Reading level {level} of the optical image").format(level=level))
        pixels = optical.read_level(level)
        h0, w0 = optical.shape
        h, w = pixels.shape[:2]
        return pixels, (h0 / h, w0 / w)

    def load(self, pixels: np.ndarray, downsample: tuple[float, float]) -> None:
        """Create the optical volumes from pixels read by :meth:`read`."""
        from ImzDeskLib.geometry import level_geometry, spacing_mm

        self.clear()
        image = self.logic.image
        optical = image.optical
        msi_spacing = spacing_mm(image.mpp)
        if image.optical_mpp is not None:
            self.level0_spacing = spacing_mm(image.optical_mpp)
            self.fit_mpp = image.optical_mpp
        else:
            # unknown resolution: square pixels, about as large as the MSI. Fitting
            # must stay isotropic too, or rigid/similarity fits would be distorted.
            (h0, w0), (h, w) = optical.shape, image.shape
            s = max(msi_spacing[0] * w / w0, msi_spacing[1] * h / h0)
            self.level0_spacing = (s, s)
            self.fit_mpp = (s * 1000, s * 1000)
        spacing, origin = level_geometry(self.level0_spacing, downsample)
        scene = slicer.mrmlScene
        name = Path(image.optical_path).name
        self.raw = scene.AddNewNodeByClass("vtkMRMLVectorVolumeNode", f"{name} (optical)")
        slicer.util.updateVolumeFromArray(self.raw, np.ascontiguousarray(pixels[np.newaxis]))
        self.registered = scene.AddNewNodeByClass("vtkMRMLVectorVolumeNode", f"{name} (registered)")
        self.registered.SetAndObserveImageData(self.raw.GetImageData())
        for node in (self.raw, self.registered):
            self.logic.place_volume(node, spacing, origin)
            node.CreateDefaultDisplayNodes()
            node.GetDisplayNode().SetInterpolate(True)
        self.transform_node = scene.AddNewNodeByClass(
            "vtkMRMLLinearTransformNode", f"{image.name} registration"
        )
        self.registered.SetAndObserveTransformNodeID(self.transform_node.GetID())
        self.update_transform()
        self._create_points()

    def update_transform(self, transform=None) -> None:
        """Apply ``transform`` (default: the stored registration, else a scale-only guess)."""
        from ImzDeskLib.geometry import registration_ras, spacing_mm
        from ImzDeskLib.registration import default_transform

        if self.transform_node is None:
            return
        image = self.logic.image
        if transform is None:
            transform = image.transform or default_transform(
                image.optical.shape, image.optical_mpp, image.shape, image.mpp
            )
        m = registration_ras(transform.matrix, self.level0_spacing, spacing_mm(image.mpp))
        self.transform_node.SetMatrixTransformToParent(slicer.util.vtkMatrixFromArray(m))

    # -- landmarks -------------------------------------------------------------------------
    def _points(self, name: str, color, view: str):
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
        node.CreateDefaultDisplayNodes()
        node.SetMarkupLabelFormat("%d")
        display = node.GetDisplayNode()
        display.SetSelectedColor(*color)
        display.SetColor(*color)
        display.SetGlyphScale(2.5)
        view_id = slice_node_id(view)
        if view_id:
            display.SetViewNodeIDs([view_id])
        return node

    def _create_points(self) -> None:
        from ImzDeskLib.geometry import spacing_mm, yx_to_ras
        from ImzDeskLib.registration import load_landmarks

        image = self.logic.image
        self.msi_points = self._points(_("MSI landmarks"), MSI_COLOR, "Red")
        self.optical_points = self._points(_("Optical landmarks"), OPTICAL_COLOR, "Yellow")
        stored = load_landmarks(image)
        msi_m = yx_to_ras(spacing_mm(image.mpp))
        opt_m = yx_to_ras(self.level0_spacing)
        for lm in stored.landmarks:
            if lm.msi is None or lm.optical is None:
                continue
            r, a, _1 = msi_m @ [*lm.msi, 1]
            self.msi_points.AddControlPoint(r, a, 0)
            r, a, _1 = opt_m @ [*lm.optical, 1]
            self.optical_points.AddControlPoint(r, a, 0)
        self.stored_kind = stored.kind

    def landmark_set(self, kind: str):
        """The placed points as a :class:`LandmarkSet` (pairs by index; extras are unpaired)."""
        from ImzDeskLib.geometry import ras_to_yx, spacing_mm
        from ImzDeskLib.registration import Landmark, LandmarkSet

        image = self.logic.image

        def coords(node, spacing):
            out = []
            if node is None:
                return out
            for i in range(node.GetNumberOfControlPoints()):
                if not node.GetNthControlPointPositionVisibility(i):
                    continue
                pos = [0.0, 0.0, 0.0]
                node.GetNthControlPointPosition(i, pos)
                y, x = ras_to_yx(spacing, pos)[0]
                out.append((round(float(y), 2), round(float(x), 2)))
            return out

        msi = coords(self.msi_points, spacing_mm(image.mpp))
        opt = coords(self.optical_points, self.level0_spacing)
        n = max(len(msi), len(opt))
        landmarks = [
            Landmark(msi=msi[i] if i < len(msi) else None, optical=opt[i] if i < len(opt) else None)
            for i in range(n)
        ]
        return LandmarkSet(kind=kind, landmarks=landmarks)

    def fit(self, kind: str):
        """Fit a transform to the complete pairs, without saving it."""
        from ImzDeskLib.geometry import UNKNOWN_MPP
        from ImzDeskLib.registration import fit

        landmarks = self.landmark_set(kind)
        opt, msi = landmarks.pairs()
        image = self.logic.image
        result = fit(
            opt,
            msi,
            kind,
            src_mpp=self.fit_mpp,
            dst_mpp=image.mpp or (UNKNOWN_MPP, UNKNOWN_MPP),
        )
        return landmarks, result

    def remove_pair(self, index: int) -> None:
        """Remove point ``index`` from both lists."""
        for node in (self.msi_points, self.optical_points):
            if node is not None and index < node.GetNumberOfControlPoints():
                node.RemoveNthControlPoint(index)

    def clear_points(self) -> None:
        """Remove every landmark point."""
        for node in (self.msi_points, self.optical_points):
            if node is not None:
                node.RemoveAllControlPoints()


class OpticalPanel:
    """The "Optical image" section of the panel."""

    def __init__(self, layout, widget) -> None:
        self.widget = widget
        self._observed = []

        form = qt.QFormLayout()
        layout.addRow(form)
        self.candidates = qt.QComboBox()
        self.candidates.toolTip = _("Image files next to the MSI")
        form.addRow(_("Suggestions:"), self.candidates)
        self.path_edit = ctk.ctkPathLineEdit()
        self.path_edit.filters = ctk.ctkPathLineEdit.Files | ctk.ctkPathLineEdit.Readable
        self.path_edit.nameFilters = [
            _("Images") + " (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp *.ndpi *.svs *.mrxs"
            " *.scn *.vms *.bif *.svslide)",
            _("All files") + " (*)",
        ]
        form.addRow(_("File:"), self.path_edit)
        mpp_row = qt.QHBoxLayout()
        self.mpp_y = double_spin(0, 1e5, 0, 0.1, 4)
        self.mpp_x = double_spin(0, 1e5, 0, 0.1, 4)
        for w in (self.mpp_y, self.mpp_x):
            w.specialValueText = _("from file")
            w.suffix = " µm"
        mpp_row.addWidget(self.mpp_y)
        mpp_row.addWidget(qt.QLabel("×"))
        mpp_row.addWidget(self.mpp_x)
        form.addRow(_("Pixel size (y × x):"), mpp_row)
        row = qt.QHBoxLayout()
        self.associate_button = qt.QPushButton(_("Associate"))
        self.associate_button.toolTip = _(
            "Link this file to the MSI. Changing it discards the registration."
        )
        self.remove_button = qt.QPushButton(_("Remove"))
        row.addWidget(self.associate_button)
        row.addWidget(self.remove_button)
        form.addRow(row)
        self.info = qt.QLabel()
        self.info.wordWrap = True
        form.addRow(self.info)

        # display
        self.show_button = qt.QPushButton(_("Show optical image"))
        form.addRow(self.show_button)
        mode_row = qt.QHBoxLayout()
        self.overlay_radio = qt.QRadioButton(_("Overlay"))
        self.side_radio = qt.QRadioButton(_("Side by side"))
        self.overlay_radio.checked = True
        mode_row.addWidget(self.overlay_radio)
        mode_row.addWidget(self.side_radio)
        form.addRow(_("View:"), mode_row)
        self.opacity = ctk.ctkSliderWidget()
        self.opacity.minimum, self.opacity.maximum, self.opacity.singleStep = 0, 1, 0.05
        self.opacity.value = 0.5
        form.addRow(_("Overlay opacity:"), self.opacity)

        # registration
        reg = qt.QGroupBox(_("Landmark registration"))
        reg_form = qt.QFormLayout(reg)
        self.kind_combo = qt.QComboBox()
        for key, label in KIND_LABELS.items():
            self.kind_combo.addItem(label, key)
        self.kind_combo.setCurrentIndex(self.kind_combo.findData("affine"))
        reg_form.addRow(_("Transform:"), self.kind_combo)
        place_row = qt.QHBoxLayout()
        self.place_msi = slicer.qSlicerMarkupsPlaceWidget()
        self.place_optical = slicer.qSlicerMarkupsPlaceWidget()
        for w, label in ((self.place_msi, _("MSI")), (self.place_optical, _("Optical"))):
            w.setMRMLScene(slicer.mrmlScene)
            w.buttonsVisible = False
            w.placeButton().show()
            w.placeButton().text = label
            w.placeButton().toolButtonStyle = qt.Qt.ToolButtonTextBesideIcon
            w.placeMultipleMarkups = slicer.qSlicerMarkupsPlaceWidget.ForcePlaceMultipleMarkups
            place_row.addWidget(w)
        reg_form.addRow(_("Place points on:"), place_row)
        hint = qt.QLabel(
            _(
                "Place matching points on the MSI (left view) and the optical image "
                "(right view); the n-th points of both form a pair."
            )
        )
        hint.wordWrap = True
        reg_form.addRow(hint)
        self.table = qt.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(
            [_("#"), _("MSI (y, x)"), _("Optical (y, x)"), _("Error (µm)")]
        )
        self.table.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.selectionBehavior = qt.QAbstractItemView.SelectRows
        self.table.editTriggers = qt.QAbstractItemView.NoEditTriggers
        self.table.setMinimumHeight(110)
        reg_form.addRow(self.table)
        self.rmse = qt.QLabel()
        reg_form.addRow(self.rmse)
        buttons = qt.QHBoxLayout()
        self.remove_pair_button = qt.QPushButton(_("Remove pair"))
        self.clear_button = qt.QPushButton(_("Clear points"))
        self.save_reg_button = qt.QPushButton(_("Save registration"))
        self.save_reg_button.toolTip = _("Store the fitted transform and the landmarks")
        self.reset_reg_button = qt.QPushButton(_("Reset"))
        self.reset_reg_button.toolTip = _("Delete the stored registration and landmarks")
        for b in (
            self.remove_pair_button,
            self.clear_button,
            self.save_reg_button,
            self.reset_reg_button,
        ):
            buttons.addWidget(b)
        reg_form.addRow(buttons)
        form.addRow(reg)
        self.reg_box = reg

        self.candidates.connect("activated(int)", self._on_candidate)
        self.associate_button.connect("clicked()", self._on_associate)
        self.remove_button.connect("clicked()", self._on_remove)
        self.show_button.connect("clicked()", self.show)
        self.overlay_radio.connect("toggled(bool)", lambda on: self.apply_view())
        self.opacity.connect("valueChanged(double)", self._on_opacity)
        self.kind_combo.connect("currentIndexChanged(int)", lambda i: self.refresh_table())
        self.remove_pair_button.connect("clicked()", self._on_remove_pair)
        self.clear_button.connect("clicked()", self._on_clear_points)
        self.save_reg_button.connect("clicked()", self._on_save)
        self.reset_reg_button.connect("clicked()", self._on_reset)
        self.update()

    @property
    def logic(self):
        return self.widget.logic

    @property
    def view(self) -> OpticalView:
        return self.logic.optical

    # -- state -----------------------------------------------------------------------------
    def update(self) -> None:
        """Refresh after an image was opened or closed."""
        image = self.logic.image if self.logic else None
        has_image = image is not None
        self.candidates.clear()
        if has_image:
            link = image.optical_link
            self.candidates.addItem(_("(choose a file)"), "")
            for p in self.logic.entry.optical_candidates():
                self.candidates.addItem(p.name, str(p))
            self.path_edit.currentPath = str(image.optical_path) if link else ""
            mpp = link.mpp if link and link.mpp else (0.0, 0.0)
            self.mpp_y.value, self.mpp_x.value = mpp
        has_optical = has_image and image.optical_path is not None
        for w in (self.candidates, self.path_edit, self.associate_button, self.mpp_y, self.mpp_x):
            w.enabled = has_image
        self.remove_button.enabled = has_optical
        self.show_button.enabled = has_optical
        loaded = has_optical and self.view.loaded
        for w in (self.overlay_radio, self.side_radio, self.opacity, self.reg_box):
            w.enabled = loaded
        self._describe()
        self._observe_points()
        self.refresh_table()

    def _describe(self) -> None:
        image = self.logic.image if self.logic else None
        if image is None or image.optical_path is None:
            self.info.text = _("No optical image associated.") if image else ""
            return
        try:
            optical = image.optical
        except Exception as exc:
            self.info.text = _("Cannot read {path}: {error}").format(
                path=image.optical_path.name, error=exc
            )
            return
        h, w = optical.shape
        mpp = image.optical_mpp
        res = f"{mpp[0]:g} × {mpp[1]:g} µm/px" if mpp else _("unknown resolution")
        reg = _("registered") if image.transform is not None else _("not registered")
        self.info.text = (
            f"{image.optical_path.name}: {h} × {w} px, {optical.n_levels} "
            + _("levels")
            + f", {res}; {reg}"
        )

    def _on_candidate(self, index: int) -> None:
        path = self.candidates.itemData(index)
        if path:
            self.path_edit.currentPath = path

    def _mpp_override(self):
        y, x = self.mpp_y.value, self.mpp_x.value
        return (y, x) if y > 0 and x > 0 else None

    def _on_associate(self) -> None:
        image = self.logic.image
        path = self.path_edit.currentPath
        if image is None or not path:
            return
        if (
            image.transform is not None
            and image.optical_path is not None
            and Path(path).resolve() != image.optical_path.resolve()
            and not slicer.util.confirmOkCancelDisplay(
                _("Associating a different file discards the current registration.")
            )
        ):
            return
        with slicer.util.tryWithErrorDisplay(
            _("Could not open the optical image."), waitCursor=True
        ):
            from imzdesk import open_optical

            open_optical(path).close()  # fail early on unreadable files
            image.set_optical(path, self._mpp_override())
            self.view.clear()
            self.widget.refresh_row()
            self.update()
            self.show()

    def _on_remove(self) -> None:
        image = self.logic.image
        if image is None:
            return
        if not slicer.util.confirmOkCancelDisplay(
            _("Remove the optical image from this MSI? Its registration is deleted too.")
        ):
            return
        from ImzDeskLib.registration import save_landmarks

        image.set_optical(None)
        save_landmarks(image, None)
        self.view.clear()
        self.logic.show_background()
        self.widget.refresh_row()
        self.update()

    # -- display ---------------------------------------------------------------------------
    def show(self) -> None:
        """Load (if needed) and display the optical image."""
        image = self.logic.image
        if image is None or image.optical_path is None:
            return
        if not self.view.loaded:
            try:
                pixels, downsample = self.widget.monitor.run_modal(
                    _("Reading the optical image…"), self.view.read
                )
            except Exception as exc:
                slicer.util.errorDisplay(
                    _("Could not read the optical image: {error}").format(error=exc)
                )
                return
            self.view.load(pixels, downsample)
            self.kind_combo.setCurrentIndex(self.kind_combo.findData(self.view.stored_kind))
        self.update()
        self.apply_view()

    def apply_view(self) -> None:
        """Arrange the views for overlay or side-by-side display."""
        if self.view.loaded:
            self.widget.apply_layout(side_by_side=self.side_radio.checked)

    def assign_layers(self) -> None:
        """Put the optical image in the views of the current layout."""
        lm = slicer.app.layoutManager()
        if lm is None or not self.view.loaded:
            return
        red = lm.sliceWidget("Red").sliceLogic().GetSliceCompositeNode()
        red.SetForegroundVolumeID(self.view.registered.GetID())
        red.SetForegroundOpacity(self.opacity.value)
        yellow = lm.sliceWidget("Yellow")
        if yellow is not None and self.side_radio.checked:
            comp = yellow.sliceLogic().GetSliceCompositeNode()
            comp.SetBackgroundVolumeID(self.view.raw.GetID())
            comp.SetForegroundVolumeID(None)
            comp.SetLabelVolumeID(None)
            fit_slice("Yellow")

    def _on_opacity(self, value: float) -> None:
        lm = slicer.app.layoutManager()
        if lm is not None and self.view.loaded:
            lm.sliceWidget("Red").sliceLogic().GetSliceCompositeNode().SetForegroundOpacity(value)

    # -- registration ----------------------------------------------------------------------
    def _observe_points(self) -> None:
        for node, tag in self._observed:
            node.RemoveObserver(tag)
        self._observed = []
        self.place_msi.setCurrentNode(self.view.msi_points if self.logic else None)
        self.place_optical.setCurrentNode(self.view.optical_points if self.logic else None)
        if self.logic is None:
            return
        for node in (self.view.msi_points, self.view.optical_points):
            if node is None:
                continue
            for event in (
                slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
                slicer.vtkMRMLMarkupsNode.PointAddedEvent,
                slicer.vtkMRMLMarkupsNode.PointRemovedEvent,
            ):
                self._observed.append((node, node.AddObserver(event, self._on_points)))

    def _on_points(self, caller=None, event=None) -> None:
        qt.QTimer.singleShot(0, self.refresh_table)  # coalesce bursts of events

    def refresh_table(self) -> None:
        """Show the landmark pairs, and the residuals of a fit when there are enough."""
        self.table.setRowCount(0)
        self.rmse.text = ""
        if self.logic is None or not self.view.loaded or self.view.msi_points is None:
            self.save_reg_button.enabled = False
            return
        kind = self.kind_combo.currentData
        landmarks = self.view.landmark_set(kind)
        residuals = {}
        fitted = None
        try:
            _lm, fitted = self.view.fit(kind)
        except ValueError as exc:
            self.rmse.text = str(exc).capitalize() + "."
        complete = [
            i
            for i, lm in enumerate(landmarks.landmarks)
            if lm.msi is not None and lm.optical is not None
        ]
        if fitted is not None:
            residuals = dict(zip(complete, fitted.residuals_um, strict=True))
            self.rmse.text = _("RMS error: {rmse:.2f} µm over {n} pairs").format(
                rmse=fitted.rmse_um, n=len(complete)
            )
            self.view.update_transform(fitted.transform)
        else:
            self.view.update_transform()  # back to the stored registration
        for i, lm in enumerate(landmarks.landmarks):
            r = self.table.rowCount
            self.table.insertRow(r)

            def fmt(p):
                return f"{p[0]:.1f}, {p[1]:.1f}" if p is not None else "—"

            err = f"{residuals[i]:.2f}" if i in residuals else ""
            for c, text in enumerate((str(i + 1), fmt(lm.msi), fmt(lm.optical), err)):
                self.table.setItem(r, c, qt.QTableWidgetItem(text))
        self.save_reg_button.enabled = fitted is not None
        self.reset_reg_button.enabled = self.logic.image.transform is not None or bool(
            landmarks.landmarks
        )

    def _on_remove_pair(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.view.remove_pair(r)

    def _on_clear_points(self) -> None:
        if slicer.util.confirmOkCancelDisplay(_("Remove every landmark point?")):
            self.view.clear_points()

    def _on_save(self) -> None:
        from ImzDeskLib.registration import save_landmarks

        with slicer.util.tryWithErrorDisplay(_("Could not save the registration.")):
            landmarks, result = self.view.fit(self.kind_combo.currentData)
            image = self.logic.image
            image.save_transform(result.transform)
            save_landmarks(image, landmarks)
            self._describe()
            slicer.util.showStatusMessage(
                _("Registration saved (RMS error {rmse:.2f} µm).").format(rmse=result.rmse_um), 4000
            )

    def _on_reset(self) -> None:
        from ImzDeskLib.registration import save_landmarks

        if not slicer.util.confirmOkCancelDisplay(
            _("Delete the stored registration and landmarks of this image?")
        ):
            return
        image = self.logic.image
        image.save_transform(None)
        save_landmarks(image, None)
        self.view.clear_points()
        self.view.update_transform()
        self._describe()
        self.refresh_table()
