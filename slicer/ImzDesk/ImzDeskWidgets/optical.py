"""Optical image: association, display and landmark registration.

The optical pixels live in one vector volume under a linear transform that
places them on the MSI, so the optical image is always shown in the MSI's
frame: as an overlay in the red view, or on its own in the yellow view next to
it (split layout), where both views can pan and zoom together.

Landmarks are two markup lists whose ``n``-th points form pair ``n``: MSI
points in the red view, and optical points in the yellow view. The optical
list sits under the same transform as the image, so its points stay on the
image's features while the transform is refitted.
"""

from __future__ import annotations

import logging
from pathlib import Path

import ctk
import numpy as np
import qt
from slicer.i18n import tr as _

import slicer

from .common import double_spin, reveal_path
from .icons import icon
from .inspector import Page
from .style import Segmented, button, flat_button, form, hint, muted, section
from .viewer import style_marker
from .views import slice_node_id
from .zoom import DeepZoom

log = logging.getLogger(__name__)

KIND_LABELS = {"rigid": _("Rigid"), "similarity": _("Similarity"), "affine": _("Affine")}
MSI_COLOR = (0.98, 0.45, 0.25)
OPTICAL_COLOR = (0.2, 0.75, 1.0)
IMAGE_FILTER = (
    "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp *.ndpi *.svs *.mrxs *.scn *.vms *.bif *.svslide"
)


class OpticalView:
    """Scene nodes and geometry of the current image's optical image."""

    def __init__(self, logic) -> None:
        self.logic = logic
        self.registered = None
        self.transform_node = None
        self.msi_points = None
        self.optical_points = None
        self.points_visible = False
        self.level0_spacing: tuple[float, float] | None = None
        self.fit_mpp: tuple[float, float] | None = None
        self.downsample: tuple[float, float] | None = None
        self.stored_kind = "affine"
        self.zoom = DeepZoom(self)

    @property
    def raw(self):
        """Kept for compatibility: the optical volume (shown through the transform)."""
        return self.registered

    @property
    def loaded(self) -> bool:
        """Whether the optical volume exists."""
        return self.registered is not None and slicer.mrmlScene.IsNodePresent(self.registered)

    def clear(self) -> None:
        """Remove every node."""
        self.zoom.clear()
        for node in (self.registered, self.transform_node, self.msi_points, self.optical_points):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self.forget()

    def forget(self) -> None:
        """Drop node references (after a scene close)."""
        self.registered = self.transform_node = None
        self.msi_points = self.optical_points = None
        self.level0_spacing = self.fit_mpp = self.downsample = None
        self.zoom.forget()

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
            job.report(0.1, _("Reading the optical image"))
        pixels = optical.read_level(level)
        h0, w0 = optical.shape
        h, w = pixels.shape[:2]
        return pixels, (h0 / h, w0 / w)

    def load(self, pixels: np.ndarray, downsample: tuple[float, float]) -> None:
        """Create the optical volume from pixels read by :meth:`read`."""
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
        self.downsample = tuple(downsample)
        spacing, origin = level_geometry(self.level0_spacing, downsample)
        scene = slicer.mrmlScene
        name = Path(image.optical_path).name
        self.registered = scene.AddNewNodeByClass("vtkMRMLVectorVolumeNode", f"{name} (optical)")
        slicer.util.updateVolumeFromArray(self.registered, np.ascontiguousarray(pixels[np.newaxis]))
        self.logic.place_volume(self.registered, spacing, origin)
        self.registered.CreateDefaultDisplayNodes()
        self.registered.GetDisplayNode().SetInterpolate(True)
        self.transform_node = scene.AddNewNodeByClass(
            "vtkMRMLLinearTransformNode", f"{image.name} registration"
        )
        self.registered.SetAndObserveTransformNodeID(self.transform_node.GetID())
        self.update_transform()
        self._create_points()
        self.zoom.start()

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

    def bounds(self):
        """``(R0, R1, A0, A1)`` of the registered optical image in the MSI frame."""
        if not self.loaded:
            return None
        b = [0.0] * 6
        self.registered.GetRASBounds(b)
        return b[0], b[1], b[2], b[3]

    def optical_pixel(self, ras_world) -> tuple[int, int] | None:
        """Level-0 optical pixel ``(y, x)`` shown at a point of the MSI frame."""
        from ImzDeskLib.geometry import ras_to_yx

        if not self.loaded or self.transform_node is None:
            return None
        m = slicer.util.arrayFromTransformMatrix(self.transform_node)
        local = np.linalg.solve(m, [ras_world[0], ras_world[1], 0.0, 1.0])
        y, x = np.round(ras_to_yx(self.level0_spacing, local[:3])[0]).astype(int)
        h, w = self.logic.image.optical.shape
        return (int(y), int(x)) if 0 <= y < h and 0 <= x < w else None

    # -- landmarks -------------------------------------------------------------------------
    def _points(self, name: str, color, view: str):
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsFiducialNode", name)
        node.CreateDefaultDisplayNodes()
        node.SetMarkupLabelFormat("%d")
        display = node.GetDisplayNode()
        display.SetSelectedColor(*color)
        display.SetColor(*color)
        display.SetActiveColor(1.0, 1.0, 0.4)
        style_marker(display, label=True)
        display.SetVisibility(self.points_visible)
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
        self.optical_points.SetAndObserveTransformNodeID(self.transform_node.GetID())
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

    def add_point(self, view: str, ras_world) -> None:
        """Add a landmark where the user clicked.

        A click in the red view adds an MSI point, in the yellow view an
        optical point. If the clicked list already has a point waiting for its
        partner, that point is moved instead, so a misplaced click is fixed by
        clicking again.
        """
        import vtk

        own, other = (
            (self.msi_points, self.optical_points)
            if view == "Red"
            else (self.optical_points, self.msi_points)
        )
        if own is None or other is None:
            return
        n_own, n_other = own.GetNumberOfControlPoints(), other.GetNumberOfControlPoints()
        p = vtk.vtkVector3d(ras_world[0], ras_world[1], 0.0)
        if n_own > n_other:
            own.SetNthControlPointPositionWorld(n_own - 1, p)
        else:
            own.AddControlPointWorld(p)

    def waiting_for(self) -> str | None:
        """Which view needs the next click to complete a pair (``"Red"``, ``"Yellow"`` or None)."""
        if self.msi_points is None or self.optical_points is None:
            return None
        m, o = (
            self.msi_points.GetNumberOfControlPoints(),
            self.optical_points.GetNumberOfControlPoints(),
        )
        if m > o:
            return "Yellow"
        if o > m:
            return "Red"
        return None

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
                pos = [0.0, 0.0, 0.0]
                node.GetNthControlPointPosition(
                    i, pos
                )  # local: the optical frame for optical points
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

    def set_points_visible(self, on: bool) -> None:
        self.points_visible = on
        for node in (self.msi_points, self.optical_points):
            if node is not None and node.GetDisplayNode() is not None:
                node.GetDisplayNode().SetVisibility(on)


class OpticalPage(Page):
    """Inspector page "Optical image"."""

    def __init__(self, controller) -> None:
        Page.__init__(
            self, "optical", _("Optical image"), "microscope", _("Optical image and registration")
        )
        self.c = controller
        self._observed = []
        self._refreshing = False
        b = self.body

        # association ----------------------------------------------------------------------
        self.add_button = flat_button("plus", _("Link another optical image"))
        self.remove_button = flat_button("trash-2", _("Unlink the shown optical image"))
        b.addWidget(section(_("Images"), self.add_button, self.remove_button))
        self.links = qt.QListWidget()
        self.links.objectName = "OpticalLinks"
        self.links.toolTip = _(
            "Optical images linked to this MSI, each with its own registration. "
            "Click one to show it."
        )
        self.links.setSizePolicy(qt.QSizePolicy.Preferred, qt.QSizePolicy.Fixed)
        self.links.horizontalScrollBarPolicy = qt.Qt.ScrollBarAlwaysOff
        self.links.contextMenuPolicy = qt.Qt.CustomContextMenu
        b.addWidget(self.links)
        self.status = qt.QLabel()
        self.status.wordWrap = True
        b.addWidget(self.status)
        self.details = muted("")
        b.addWidget(self.details)
        fl = form()
        mpp_row = qt.QHBoxLayout()
        self.mpp_x = double_spin(0, 1e5, 0, 0.1, 3)
        self.mpp_y = double_spin(0, 1e5, 0, 0.1, 3)
        for w in (self.mpp_x, self.mpp_y):
            w.specialValueText = _("auto")
            w.suffix = " µm"
            w.keyboardTracking = False
            w.toolTip = _("Pixel size override; 'auto' uses the file's own")
        mpp_row.addWidget(self.mpp_x)
        mpp_row.addWidget(qt.QLabel("×"))
        mpp_row.addWidget(self.mpp_y)
        fl.addRow(_("Pixel size"), mpp_row)
        b.addLayout(fl)

        # view ------------------------------------------------------------------------------
        b.addWidget(section(_("View")))
        vf = form()
        self.opacity = ctk.ctkSliderWidget()
        self.opacity.minimum, self.opacity.maximum, self.opacity.singleStep = 0, 1, 0.05
        self.opacity.decimals = 2
        self.opacity.value = 0.5
        self.opacity.toolTip = _("Opacity of the optical image in the Overlay layout")
        vf.addRow(_("Overlay"), self.opacity)
        self.link_check = qt.QCheckBox(_("Pan and zoom both views together"))
        self.link_check.checked = True
        vf.addRow(_("Split"), self.link_check)
        b.addLayout(vf)

        # registration ---------------------------------------------------------------------
        self.reset_button = flat_button(
            "rotate-ccw", _("Delete the stored registration and landmarks")
        )
        b.addWidget(section(_("Registration"), self.reset_button))
        self.kind = Segmented([(k, v, None) for k, v in KIND_LABELS.items()], self._on_kind)
        self.kind.set_value("affine")
        b.addWidget(self.kind)
        self.place_button = button(_("Place landmarks"), "map-pin", _("Landmark tool (K)"))
        self.place_button.checkable = True
        b.addWidget(self.place_button)
        self.step_hint = hint("")
        b.addWidget(self.step_hint)
        self.table = qt.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["#", _("MSI x, y"), _("Optical x, y"), _("Error")])
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(qt.QHeaderView.Stretch)
        hh.setSectionResizeMode(0, qt.QHeaderView.ResizeToContents)
        self.table.verticalHeader().hide()
        self.table.selectionBehavior = qt.QAbstractItemView.SelectRows
        self.table.editTriggers = qt.QAbstractItemView.NoEditTriggers
        self.table.setMinimumHeight(120)
        self.table.alternatingRowColors = True
        self.table.contextMenuPolicy = qt.Qt.CustomContextMenu
        b.addWidget(self.table)
        row = qt.QHBoxLayout()
        self.rmse = qt.QLabel()
        row.addWidget(self.rmse, 1)
        self.remove_pair_button = flat_button("minus", _("Remove the selected pair (Delete)"))
        self.clear_button = flat_button("trash-2", _("Remove every landmark"))
        row.addWidget(self.remove_pair_button)
        row.addWidget(self.clear_button)
        b.addLayout(row)
        self.finish()

        self._save_timer = qt.QTimer()
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(700)
        self._save_timer.connect("timeout()", self.save)

        self.links.connect("itemClicked(QListWidgetItem*)", self._on_link_clicked)
        self.links.connect("customContextMenuRequested(QPoint)", self._on_links_menu)
        self.add_button.connect("clicked()", self._on_add)
        self.mpp_x.connect("valueChanged(double)", lambda v: self._on_mpp())
        self.mpp_y.connect("valueChanged(double)", lambda v: self._on_mpp())
        self.remove_button.connect("clicked()", self._on_remove)
        self.opacity.connect("valueChanged(double)", self.c.set_overlay_opacity)
        self.link_check.connect("toggled(bool)", self.c.set_linked)
        self.place_button.connect("clicked()", self._on_place)
        self.remove_pair_button.connect("clicked()", self.remove_selected_pair)
        self.table.connect("customContextMenuRequested(QPoint)", self._on_table_menu)
        self.clear_button.connect("clicked()", self._on_clear_points)
        self.reset_button.connect("clicked()", self._on_reset)

    @property
    def logic(self):
        return self.c.logic

    @property
    def view(self) -> OpticalView:
        return self.logic.optical

    # -- state -----------------------------------------------------------------------------
    def update(self) -> None:
        """Refresh after an image was opened or closed, or the optical image changed."""
        image = self.logic.image if self.logic else None
        has_image = image is not None
        self._fill_links()
        self.mpp_x.blockSignals(True)
        self.mpp_y.blockSignals(True)
        link = image.optical_link if has_image else None
        mpp = link.mpp if link and link.mpp else (0.0, 0.0)
        self.mpp_y.value, self.mpp_x.value = mpp
        self.mpp_x.blockSignals(False)
        self.mpp_y.blockSignals(False)
        has_optical = link is not None
        self.add_button.enabled = has_image
        for w in (self.mpp_x, self.mpp_y, self.remove_button):
            w.enabled = has_optical
        loaded = has_optical and self.view.loaded
        for w in (
            self.opacity,
            self.link_check,
            self.kind,
            self.place_button,
            self.table,
            self.remove_pair_button,
            self.clear_button,
        ):
            w.enabled = loaded
        if loaded:
            self.kind.set_value(self.view.stored_kind)
        self._describe()
        self._observe_points()
        self.refresh_table(save=False)

    def _fill_links(self) -> None:
        """List the linked images by name (a stable order), the shown one selected."""
        self.links.blockSignals(True)
        self.links.clear()
        image = self.logic.image if self.logic else None
        opticals = image.opticals if image is not None else []
        for i, linked in enumerate(sorted(opticals, key=lambda o: o.path.name.lower())):
            registered = linked.transform is not None
            item = qt.QListWidgetItem(icon("image"), linked.path.name)
            item.setData(qt.Qt.UserRole, str(linked.path))
            item.setToolTip(
                f"{linked.path}\n" + (_("Registered") if registered else _("Not registered"))
            )
            if not registered:
                item.setForeground(qt.QBrush(qt.QColor("#C77700")))
            self.links.addItem(item)
            if linked.path == opticals[0].path:
                self.links.setCurrentRow(i)
                font = item.font()
                font.setBold(True)
                item.setFont(font)
        rows = max(1, min(self.links.count, 5))
        self.links.setFixedHeight(rows * max(self.links.sizeHintForRow(0), 22) + 6)
        self.links.visible = bool(opticals)
        self.links.blockSignals(False)

    def _describe(self) -> None:
        image = self.logic.image if self.logic else None
        if image is None:
            self.status.text = _("No image open.")
            self.details.text = ""
            return
        if image.optical_path is None:
            self.status.text = _("No optical image linked.")
            self.details.text = _(
                "Click + to link one. Images next to the MSI are suggested; an MSI can have "
                "several, each registered on its own."
            )
            return
        try:
            optical = image.optical
        except Exception as exc:
            self.status.text = _("Cannot read {name}").format(name=image.optical_path.name)
            self.details.text = str(exc)
            return
        h, w = optical.shape
        mpp = image.optical_mpp
        res = f"{mpp[1]:g} × {mpp[0]:g} µm/px" if mpp else _("unknown pixel size")
        reg = (
            "<span style='color:#2E9E5B'>● " + _("registered") + "</span>"
            if image.transform is not None
            else "<span style='color:#C77700'>● " + _("not registered") + "</span>"
        )
        self.status.text = f"<b>{image.optical_path.name}</b> &nbsp; {reg}"
        levels = _("{n} pyramid levels").format(n=optical.n_levels) if optical.n_levels > 1 else ""
        self.details.text = ", ".join(t for t in (f"{w} × {h} px", res, levels) if t)

    # -- association -----------------------------------------------------------------------
    def _on_add(self) -> None:
        image = self.logic.image
        if image is None:
            return
        linked = {o.path.resolve() for o in image.opticals}
        menu = qt.QMenu(self.add_button)
        for p in self.logic.entry.optical_candidates():
            if p.resolve() not in linked:
                action = menu.addAction(icon("image"), p.name)
                action.connect("triggered()", lambda p=p: self.associate(str(p)))
        if not menu.isEmpty():
            menu.addSeparator()
        browse = menu.addAction(icon("folder-open"), _("Choose a file…"))
        browse.connect("triggered()", self._on_browse)
        menu.exec_(self.add_button.mapToGlobal(qt.QPoint(0, self.add_button.height)))

    def _on_browse(self) -> None:
        image = self.logic.image
        if image is None:
            return
        start = str(
            image.optical_path.parent if image.optical_path else self.logic.entry.path.parent
        )
        path = qt.QFileDialog.getOpenFileName(
            slicer.util.mainWindow(),
            _("Optical image"),
            start,
            _("Images") + f" ({IMAGE_FILTER});;" + _("All files") + " (*)",
        )
        if path:
            self.associate(path)

    def _on_link_clicked(self, item) -> None:
        self.show_link(item.data(qt.Qt.UserRole))

    def show_link(self, path: str) -> None:
        """Show another linked optical image, with its own registration."""
        image = self.logic.image
        if image is None or not path:
            return
        if image.optical_path is not None and Path(path) == image.optical_path:
            return
        self.flush()  # landmarks being edited belong to the image shown so far
        image.select_optical(path)
        self.view.clear()
        self.c.optical_changed()

    def _on_links_menu(self, pos) -> None:
        item = self.links.itemAt(pos)
        if item is None:
            return
        path = item.data(qt.Qt.UserRole)
        menu = qt.QMenu(self.links)
        show = menu.addAction(icon("eye"), _("Show"))
        show.connect("triggered()", lambda: self.show_link(path))
        reveal = menu.addAction(icon("folder-symlink"), _("Show in folder"))
        reveal.connect("triggered()", lambda: reveal_path(path))
        menu.addSeparator()
        remove = menu.addAction(icon("trash-2"), _("Unlink…"))
        remove.connect("triggered()", lambda: self.unlink(path))
        menu.exec_(self.links.viewport().mapToGlobal(pos))

    def _mpp_override(self):
        y, x = self.mpp_y.value, self.mpp_x.value
        return (y, x) if y > 0 and x > 0 else None

    def _on_mpp(self) -> None:
        image = self.logic.image
        if image is None or image.optical_path is None:
            return
        override = self._mpp_override()
        current = image.optical_link.mpp if image.optical_link else None
        if (override is None and current is None) or (
            override is not None and current is not None and tuple(current) == override
        ):
            return
        if (self.mpp_x.value > 0) != (self.mpp_y.value > 0):
            return  # wait for both
        self.associate(str(image.optical_path), mpp=override)

    def associate(self, path: str, mpp=None) -> None:
        """Link an optical image (or update the shown one's pixel size) and show it."""
        image = self.logic.image
        if image is None or not path:
            return
        self.flush()
        with slicer.util.tryWithErrorDisplay(
            _("Could not open the optical image."), waitCursor=True
        ):
            from imzdesk import open_optical

            open_optical(path).close()  # fail early on unreadable files
            image.link_optical(path, mpp)
            self.view.clear()
            self.c.optical_changed()

    def _on_remove(self) -> None:
        image = self.logic.image
        if image is not None and image.optical_path is not None:
            self.unlink(str(image.optical_path))

    def unlink(self, path: str) -> None:
        """Unlink an optical image after confirmation, deleting its registration."""
        from ImzDeskLib.registration import save_landmarks

        image = self.logic.image
        if image is None:
            return
        if not slicer.util.confirmOkCancelDisplay(
            _("Unlink {name} from this MSI? Its registration and landmarks are deleted.").format(
                name=Path(path).name
            )
        ):
            return
        self.flush()
        self._save_timer.stop()
        link = next(o.link for o in image.opticals if str(o.path) == path)
        save_landmarks(image, None, link)
        image.unlink_optical(link)
        self.view.clear()
        self.c.optical_changed()

    # -- registration ----------------------------------------------------------------------
    def _on_kind(self, kind: str) -> None:
        self.refresh_table(save=True)

    def _on_place(self) -> None:
        self.c.set_tool("landmark" if self.place_button.checked else "navigate")

    def set_placing(self, on: bool) -> None:
        self.place_button.checked = on
        self._update_hint()

    def _update_hint(self) -> None:
        if not self.view.loaded:
            self.step_hint.text = _("Associate an optical image to register it.")
            return
        waiting = self.view.waiting_for()
        if not self.place_button.checked:
            self.step_hint.text = _(
                "Press K (or the button above), then click a spot on the MSI and the same spot "
                "on the optical image. Drag points to refine them."
            )
        elif waiting == "Yellow":
            self.step_hint.text = "➜ " + _("Now click the same spot on the optical image (right).")
        elif waiting == "Red":
            self.step_hint.text = "➜ " + _("Now click the same spot on the MSI (left).")
        else:
            self.step_hint.text = "➜ " + _(
                "Click a recognisable spot on the MSI (left) or the optical image (right)."
            )

    def _observe_points(self) -> None:
        for node, tag in self._observed:
            node.RemoveObserver(tag)
        self._observed = []
        if self.logic is None:
            return
        for node in (self.view.msi_points, self.view.optical_points):
            if node is None:
                continue
            for event in (
                slicer.vtkMRMLMarkupsNode.PointModifiedEvent,
                slicer.vtkMRMLMarkupsNode.PointAddedEvent,
                slicer.vtkMRMLMarkupsNode.PointRemovedEvent,
                slicer.vtkMRMLMarkupsNode.PointEndInteractionEvent,
            ):
                self._observed.append((node, node.AddObserver(event, self._on_points)))

    def _on_points(self, caller=None, event=None) -> None:
        if self._refreshing:
            return
        self._refreshing = True
        qt.QTimer.singleShot(0, lambda: self.refresh_table(save=True))  # coalesce bursts

    def refresh_table(self, save: bool = False) -> None:
        """Show the landmark pairs and the residuals of a fit; refit the transform."""
        self._refreshing = False
        self.table.setRowCount(0)
        self.rmse.text = ""
        self._update_hint()
        if self.logic is None or not self.view.loaded or self.view.msi_points is None:
            return
        kind = self.kind.value or "affine"
        landmarks = self.view.landmark_set(kind)
        residuals = {}
        fitted = None
        n_complete = len(landmarks.pairs()[0])
        try:
            _lm, fitted = self.view.fit(kind)
        except ValueError:
            need = {"rigid": 2, "similarity": 2, "affine": 3}[kind]
            if landmarks.landmarks:
                self.rmse.text = _("{n} of {need} pairs needed").format(n=n_complete, need=need)
        complete = [
            i
            for i, lm in enumerate(landmarks.landmarks)
            if lm.msi is not None and lm.optical is not None
        ]
        if fitted is not None:
            residuals = dict(zip(complete, fitted.residuals_um, strict=True))
            color = (
                "#2E9E5B"
                if fitted.rmse_um <= 2 * max(self.logic.image.mpp or (100, 100))
                else "#C77700"
            )
            self.rmse.text = (
                f"<span style='color:{color}'><b>RMS {fitted.rmse_um:.1f} µm</b></span> · "
                + _("{n} pairs").format(n=len(complete))
            )
            self.view.update_transform(fitted.transform)
        else:
            self.view.update_transform()  # back to the stored registration
        for i, lm in enumerate(landmarks.landmarks):
            r = self.table.rowCount
            self.table.insertRow(r)

            def fmt(p):
                return f"{p[1]:.1f}, {p[0]:.1f}" if p is not None else "…"

            err = f"{residuals[i]:.1f} µm" if i in residuals else ""
            for c, text in enumerate((str(i + 1), fmt(lm.msi), fmt(lm.optical), err)):
                item = qt.QTableWidgetItem(text)
                if (
                    c == 3
                    and i in residuals
                    and fitted is not None
                    and residuals[i] > 2 * fitted.rmse_um
                ):
                    item.setForeground(qt.QBrush(qt.QColor("#D64545")))
                self.table.setItem(r, c, item)
        self.reset_button.enabled = self.logic.image.transform is not None or bool(
            landmarks.landmarks
        )
        if save:
            self.c.set_save_state("pending")
            self._save_timer.start()

    def save(self) -> None:
        """Store the landmarks, and the transform when it could be fitted."""
        from ImzDeskLib.registration import save_landmarks

        image = self.logic.image if self.logic else None
        if image is None or not self.view.loaded:
            return
        kind = self.kind.value or "affine"
        try:
            landmarks = self.view.landmark_set(kind)
            try:
                _lm, result = self.view.fit(kind)
            except ValueError:
                result = None
            save_landmarks(image, landmarks if landmarks.landmarks else None)
            if result is not None:
                image.save_transform(result.transform)
            self.view.stored_kind = kind
        except Exception as exc:
            log.exception("saving the registration failed")
            self.c.set_save_state("error", str(exc))
            return
        self._describe()
        self.c.entry_changed()
        self.c.set_save_state("saved")

    def flush(self) -> None:
        """Save now if a save is pending."""
        if self._save_timer.isActive():
            self._save_timer.stop()
            self.save()

    def remove_selected_pair(self) -> None:
        self.remove_pairs({i.row() for i in self.table.selectedIndexes()})

    def remove_pairs(self, rows) -> None:
        """Remove the landmark pairs in table ``rows`` (the last first, so indices hold)."""
        for r in sorted(rows, reverse=True):
            self.view.remove_pair(r)

    def _on_table_menu(self, pos) -> None:
        """Right-click on a landmark: remove it, or every selected one if it is among them."""
        row = self.table.rowAt(pos.y())
        if row < 0:
            return
        rows = {i.row() for i in self.table.selectedIndexes()}
        if row not in rows:  # act on the clicked row, as file managers do
            self.table.selectRow(row)
            rows = {row}
        menu = qt.QMenu(self.table)
        text = (
            _("Remove landmark {n}").format(n=row + 1)
            if len(rows) == 1
            else _("Remove {n} landmarks").format(n=len(rows))
        )
        remove = menu.addAction(icon("trash-2"), text)
        remove.connect("triggered()", lambda: self.remove_pairs(rows))
        menu.exec_(self.table.viewport().mapToGlobal(pos))

    def _on_clear_points(self) -> None:
        if slicer.util.confirmOkCancelDisplay(_("Remove every landmark point?")):
            self.view.clear_points()

    def _on_reset(self) -> None:
        from ImzDeskLib.registration import save_landmarks

        if not slicer.util.confirmOkCancelDisplay(
            _("Delete the stored registration and landmarks of this image?")
        ):
            return
        self._save_timer.stop()
        image = self.logic.image
        self._refreshing = True  # no autosave while clearing
        self.view.clear_points()
        image.save_transform(None)
        save_landmarks(image, None)
        self.view.update_transform()
        self._describe()
        self.refresh_table(save=False)
        self.c.entry_changed()
