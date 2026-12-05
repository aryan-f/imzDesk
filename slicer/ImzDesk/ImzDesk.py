"""imzDesk: inspect and annotate mass spectrometry images in 3D Slicer."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import ctk
import numpy as np
import qt
import vtk
from slicer.i18n import tr as _
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)
from slicer.util import VTKObservationMixin

import slicer

log = logging.getLogger(__name__)

SETTINGS_PREFIX = "imzDesk/"
SEGMENT_PREFIX = "imzDesk_"
COLORMAPS = ["Inferno", "Viridis", "Magma", "Plasma", "Cividis", "Grey", "Iron", "Rainbow"]


def _requirements(module_dir: Path):
    import slicer.packaging

    return slicer.packaging.load_requirements(module_dir / "Resources" / "requirements.txt")


def dependencies_satisfied(module_dir: Path) -> bool:
    """Whether every Python package the module needs is installed."""
    import slicer.packaging

    return slicer.packaging.pip_check(_requirements(module_dir))


def install_dependencies(module_dir: Path) -> None:
    """Install the missing Python packages (the caller already asked the user)."""
    import slicer.packaging

    slicer.packaging.pip_ensure(
        _requirements(module_dir), prompt_install=False, requester="imzDesk"
    )


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    """``"#rrggbb"`` → floats in [0, 1]."""
    c = color.lstrip("#")
    return tuple(int(c[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def rgb_to_hex(rgb) -> str:
    """Floats in [0, 1] → ``"#RRGGBB"``."""
    return "#" + "".join(f"{round(max(0.0, min(1.0, v)) * 255):02X}" for v in rgb[:3])


#
# Module
#


class ImzDesk(ScriptedLoadableModule):
    """Module definition shown in Slicer's module list."""

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("imzDesk")
        self.parent.categories = [_("Mass Spectrometry")]
        self.parent.dependencies = ["Segmentations", "SegmentEditor"]
        self.parent.contributors = ["Aryan Farahmand (Med-i Lab, Queen's University)"]
        self.parent.helpText = _(
            "Browse a workspace of imzML mass spectrometry images, view them as "
            "TIC heatmaps and paint semantic segmentation labels. Everything is "
            "stored in <code>.imzDesk</code> folders next to the images and can be "
            'read in Python with the <a href="https://pypi.org/project/imzdesk/">imzdesk</a> package.'
        )
        self.parent.acknowledgementText = _(
            "Developed at the Med-i Lab / Perk Lab, Queen's University."
        )


#
# Widget
#


class ImzDeskWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):
    """The module panel."""

    def __init__(self, parent=None) -> None:
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self.logic: ImzDeskLogic | None = None
        self.entries = []
        self.editor = None

    @property
    def module_dir(self) -> Path:
        return Path(os.path.dirname(slicer.modules.imzdesk.path))

    # -- setup ---------------------------------------------------------------------------
    def setup(self) -> None:
        ScriptedLoadableModuleWidget.setup(self)
        if dependencies_satisfied(self.module_dir):
            self._build()
        else:
            self._build_installer()
        self.layout.addStretch(1)

    def _build_installer(self) -> None:
        box = qt.QGroupBox(_("Python packages needed"))
        lay = qt.QVBoxLayout(box)
        reqs = ", ".join(str(r) for r in _requirements(self.module_dir))
        text = qt.QLabel(
            _(
                "imzDesk needs a few Python packages that are not installed in Slicer yet "
                "({reqs}). They will be downloaded from PyPI into Slicer's own Python "
                "environment."
            ).format(reqs=reqs)
        )
        text.wordWrap = True
        lay.addWidget(text)
        button = qt.QPushButton(_("Install and continue"))
        lay.addWidget(button)
        self.layout.addWidget(box)

        def install():
            with slicer.util.tryWithErrorDisplay(
                _("Installing the packages failed."), waitCursor=True
            ):
                install_dependencies(self.module_dir)
                box.deleteLater()
                self._build()

        button.connect("clicked()", install)

    def _build(self) -> None:
        self.logic = ImzDeskLogic()

        # Workspace -----------------------------------------------------------------------
        ws_box = ctk.ctkCollapsibleButton()
        ws_box.text = _("Workspace")
        self.layout.addWidget(ws_box)
        ws = qt.QFormLayout(ws_box)
        self.path_edit = ctk.ctkPathLineEdit()
        self.path_edit.filters = ctk.ctkPathLineEdit.Dirs
        self.path_edit.settingKey = SETTINGS_PREFIX + "WorkspaceHistory"
        self.path_edit.toolTip = _("Folder that contains imzML images, searched recursively")
        ws.addRow(_("Folder:"), self.path_edit)
        row = qt.QHBoxLayout()
        self.filter_edit = qt.QLineEdit()
        self.filter_edit.placeholderText = _("Filter by name…")
        self.filter_edit.clearButtonEnabled = True
        rescan = qt.QPushButton(_("Rescan"))
        row.addWidget(self.filter_edit)
        row.addWidget(rescan)
        ws.addRow(row)
        self.tree = qt.QTreeWidget()
        self.tree.setHeaderLabels([_("Image"), _("Labels"), _("Optical")])
        self.tree.setMinimumHeight(220)
        self.tree.header().setSectionResizeMode(0, qt.QHeaderView.Stretch)
        self.tree.header().setStretchLastSection(False)
        self.tree.toolTip = _("Double-click an image to open it")
        ws.addRow(self.tree)
        self.ws_status = qt.QLabel()
        ws.addRow(self.ws_status)

        # Image -------------------------------------------------------------------------------
        img_box = ctk.ctkCollapsibleButton()
        img_box.text = _("Image")
        self.layout.addWidget(img_box)
        img = qt.QFormLayout(img_box)
        self.info_label = qt.QLabel(_("No image open."))
        self.info_label.wordWrap = True
        self.info_label.textInteractionFlags = qt.Qt.TextSelectableByMouse
        img.addRow(self.info_label)
        self.cmap_combo = qt.QComboBox()
        self.cmap_combo.addItems(COLORMAPS)
        saved = qt.QSettings().value(SETTINGS_PREFIX + "Colormap", "Inferno")
        if saved in COLORMAPS:
            self.cmap_combo.currentText = saved
        img.addRow(_("TIC colormap:"), self.cmap_combo)

        # Annotation ----------------------------------------------------------------------
        ann_box = ctk.ctkCollapsibleButton()
        ann_box.text = _("Annotation")
        self.layout.addWidget(ann_box)
        ann = qt.QVBoxLayout(ann_box)
        self.editor = slicer.qMRMLSegmentEditorWidget()
        self.editor.setMRMLScene(slicer.mrmlScene)
        self.editor.setSegmentationNodeSelectorVisible(False)
        self.editor.setSourceVolumeNodeSelectorVisible(False)
        self.editor.setSwitchToSegmentationsButtonVisible(False)
        self.editor.setShow3DButtonVisible(False)
        self.editor.unorderedEffectsVisible = False
        self.editor.setEffectNameOrder(["Paint", "Erase", "Islands", "Smoothing", "Scissors"])
        self.editor.enabled = False
        ann.addWidget(self.editor)
        buttons = qt.QHBoxLayout()
        self.save_button = qt.QPushButton(_("Save labels"))
        self.save_button.toolTip = _("Write the segments to the image's .imzDesk folder")
        self.revert_button = qt.QPushButton(_("Revert"))
        self.revert_button.toolTip = _("Discard changes since the last save")
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.revert_button)
        ann.addLayout(buttons)

        # Metadata ----------------------------------------------------------------------------
        meta_box = ctk.ctkCollapsibleButton()
        meta_box.text = _("Metadata")
        self.layout.addWidget(meta_box)
        meta = qt.QFormLayout(meta_box)
        self.subject_edit = qt.QLineEdit()
        meta.addRow(_("Subject ID:"), self.subject_edit)
        self.fields_table = qt.QTableWidget(0, 2)
        self.fields_table.setHorizontalHeaderLabels([_("Field"), _("Value")])
        self.fields_table.horizontalHeader().setSectionResizeMode(qt.QHeaderView.Stretch)
        self.fields_table.verticalHeader().hide()
        self.fields_table.setMinimumHeight(120)
        meta.addRow(self.fields_table)
        mrow = qt.QHBoxLayout()
        add_field = qt.QPushButton(_("Add field"))
        remove_field = qt.QPushButton(_("Remove field"))
        self.save_meta_button = qt.QPushButton(_("Save metadata"))
        for b in (add_field, remove_field, self.save_meta_button):
            mrow.addWidget(b)
        meta.addRow(mrow)
        meta_box.collapsed = True

        # Connections -------------------------------------------------------------------------
        self.path_edit.connect("currentPathChanged(QString)", self.on_workspace_changed)
        rescan.connect("clicked()", self.refresh_tree)
        self.filter_edit.connect("textChanged(QString)", self.apply_filter)
        self.tree.connect("itemDoubleClicked(QTreeWidgetItem*,int)", self.on_item_activated)
        self.cmap_combo.connect("currentTextChanged(QString)", self.on_colormap_changed)
        self.save_button.connect("clicked()", self.on_save_labels)
        self.revert_button.connect("clicked()", self.on_revert)
        add_field.connect("clicked()", self.on_add_field)
        remove_field.connect("clicked()", self.on_remove_field)
        self.save_meta_button.connect("clicked()", self.on_save_metadata)
        self.addObserver(
            slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.on_scene_start_close
        )
        self.update_enabled()

        last = qt.QSettings().value(SETTINGS_PREFIX + "Workspace", "")
        if last and os.path.isdir(last):
            self.path_edit.currentPath = last

    def cleanup(self) -> None:
        self.removeObservers()

    def enter(self) -> None:
        if self.editor is not None:
            self.ensure_editor_node()
            self.editor.installKeyboardShortcuts()
            self.editor.updateWidgetFromMRML()

    def exit(self) -> None:
        if self.editor is not None:
            self.editor.setActiveEffect(None)
            self.editor.uninstallKeyboardShortcuts()

    def on_scene_start_close(self, caller=None, event=None) -> None:
        if self.logic is not None:
            self.logic.forget_nodes()
        self.update_enabled()

    # -- workspace -------------------------------------------------------------------------
    def on_workspace_changed(self, path: str) -> None:
        if not path or not os.path.isdir(path):
            return
        if not self.confirm_discard():
            return
        with slicer.util.tryWithErrorDisplay(_("Could not open the workspace."), waitCursor=True):
            self.logic.close_image()
            self.logic.open_workspace(path)
            qt.QSettings().setValue(SETTINGS_PREFIX + "Workspace", path)
            self.refresh_tree()
            self.update_enabled()

    def refresh_tree(self) -> None:
        if self.logic is None or self.logic.workspace is None:
            return
        with slicer.util.WaitCursor():
            self.entries = self.logic.workspace.scan()
        self.tree.clear()
        folders: dict[str, qt.QTreeWidgetItem] = {}

        def folder_item(path: str):
            if path == "":
                return self.tree.invisibleRootItem()
            if path not in folders:
                parent_path, _sep, name = path.rpartition("/")
                parent = folder_item(parent_path)
                item = qt.QTreeWidgetItem(parent, [name])
                item.setIcon(0, qt.QApplication.style().standardIcon(qt.QStyle.SP_DirIcon))
                item.setFlags(qt.Qt.ItemIsEnabled)
                folders[path] = item
            return folders[path]

        for i, entry in enumerate(self.entries):
            parent = folder_item(entry.folder)
            item = qt.QTreeWidgetItem(
                parent,
                [
                    entry.name,
                    "✓" if entry.has_sidecar("labels.npy") else "",
                    "✓" if entry.has_sidecar("optical.yaml") else "",
                ],
            )
            item.setData(0, qt.Qt.UserRole, i)
            item.setToolTip(0, entry.id)
        self.tree.expandAll()
        self.tree.resizeColumnToContents(1)
        self.tree.resizeColumnToContents(2)
        self.ws_status.text = _("{n} images").format(n=len(self.entries))
        self.apply_filter(self.filter_edit.text)

    def apply_filter(self, text: str) -> None:
        text = text.strip().lower()

        def visit(item) -> bool:
            idx = item.data(0, qt.Qt.UserRole)
            if idx is not None:
                visible = not text or text in self.entries[int(idx)].id.lower()
            else:
                visible = False
                for c in range(item.childCount()):
                    visible = visit(item.child(c)) or visible
            item.setHidden(not visible)
            return visible

        root = self.tree.invisibleRootItem()
        for c in range(root.childCount()):
            visit(root.child(c))

    def on_item_activated(self, item, column) -> None:
        idx = item.data(0, qt.Qt.UserRole)
        if idx is None:
            return
        entry = self.entries[int(idx)]
        if self.logic.entry is not None and self.logic.entry.id == entry.id:
            return
        if not self.confirm_discard():
            return
        self.open_entry(entry)

    def open_entry(self, entry) -> None:
        progress = qt.QProgressDialog(
            _("Reading {name}…").format(name=entry.name), "", 0, 100, slicer.util.mainWindow()
        )
        progress.setCancelButton(None)
        progress.minimumDuration = 500
        progress.windowModality = qt.Qt.WindowModal

        def report(fraction: float) -> None:
            progress.value = int(fraction * 100)
            slicer.app.processEvents()

        try:
            with slicer.util.tryWithErrorDisplay(
                _("Could not open {name}.").format(name=entry.name), waitCursor=True
            ):
                self.logic.load(entry, colormap=self.cmap_combo.currentText, progress=report)
                self.ensure_editor_node()
                self.editor.setSegmentationNode(self.logic.segmentation_node)
                self.editor.setSourceVolumeNode(self.logic.volume_node)
                self.show_metadata()
        finally:
            progress.close()
        self.update_info()
        self.update_enabled()

    def ensure_editor_node(self) -> None:
        """Give the embedded Segment Editor its own parameter node (recreated after a scene close)."""
        node = slicer.mrmlScene.GetSingletonNode("ImzDesk", "vtkMRMLSegmentEditorNode")
        if node is None:
            node = slicer.vtkMRMLSegmentEditorNode()
            node.SetSingletonTag("ImzDesk")
            slicer.mrmlScene.AddNode(node)
        if self.editor.mrmlSegmentEditorNode() is not node:
            self.editor.setMRMLSegmentEditorNode(node)

    # -- image -----------------------------------------------------------------------------
    def update_info(self) -> None:
        img = self.logic.image if self.logic else None
        if img is None:
            self.info_label.text = _("No image open.")
            return
        h, w = img.shape
        mpp = (
            f"{img.mpp[0]:g} × {img.mpp[1]:g} µm/px"
            if img.mpp
            else _("unknown resolution (shown as 100 µm/px)")
        )
        lo, hi = img.mz_range
        self.info_label.text = (
            f"<b>{img.name}</b><br>{h} × {w} px · {mpp}<br>"
            f"{img.n_spectra:,} spectra · {img.mode} · {img.spectrum_type}<br>"
            f"m/z {lo:.2f} – {hi:.2f}"
        )

    def on_colormap_changed(self, name: str) -> None:
        qt.QSettings().setValue(SETTINGS_PREFIX + "Colormap", name)
        if self.logic is not None:
            self.logic.set_colormap(name)

    # -- annotation ------------------------------------------------------------------------
    def confirm_discard(self) -> bool:
        """Ask what to do with unsaved labels. Returns False to abort the action."""
        if self.logic is None or not self.logic.has_unsaved_labels():
            return True
        answer = qt.QMessageBox.question(
            slicer.util.mainWindow(),
            _("Unsaved labels"),
            _("The labels of {name} have unsaved changes.").format(name=self.logic.image.name),
            qt.QMessageBox.Save | qt.QMessageBox.Discard | qt.QMessageBox.Cancel,
            qt.QMessageBox.Save,
        )
        if answer == qt.QMessageBox.Cancel:
            return False
        if answer == qt.QMessageBox.Save:
            return self.on_save_labels()
        return True

    def on_save_labels(self) -> bool:
        with slicer.util.tryWithErrorDisplay(_("Could not save the labels."), waitCursor=True):
            self.logic.save_labels()
            self.refresh_row()
            slicer.util.showStatusMessage(_("Labels saved."), 3000)
            return True
        return False

    def on_revert(self) -> None:
        if self.logic is None or self.logic.entry is None:
            return
        entry = self.logic.entry
        self.logic.close_image()
        self.open_entry(entry)

    def refresh_row(self) -> None:
        entry = self.logic.entry
        it = qt.QTreeWidgetItemIterator(self.tree)
        while it.value():
            item = it.value()
            idx = item.data(0, qt.Qt.UserRole)
            if idx is not None and self.entries[int(idx)].id == entry.id:
                item.setText(1, "✓" if entry.has_sidecar("labels.npy") else "")
                item.setText(2, "✓" if entry.has_sidecar("optical.yaml") else "")
            it += 1

    # -- metadata --------------------------------------------------------------------------
    def show_metadata(self) -> None:
        meta = self.logic.image.metadata
        self.subject_edit.text = meta.subject_id
        fields = dict.fromkeys(self.logic.workspace.settings.metadata_fields, "") | meta.fields
        self.fields_table.setRowCount(0)
        for key, value in fields.items():
            self.on_add_field(key, value)

    def on_add_field(self, key: str = "", value: str = "") -> None:
        r = self.fields_table.rowCount
        self.fields_table.insertRow(r)
        self.fields_table.setItem(r, 0, qt.QTableWidgetItem(key))
        self.fields_table.setItem(r, 1, qt.QTableWidgetItem(value))

    def on_remove_field(self) -> None:
        rows = sorted({i.row() for i in self.fields_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.fields_table.removeRow(r)

    def on_save_metadata(self) -> None:
        fields = {}
        for r in range(self.fields_table.rowCount):
            k = self.fields_table.item(r, 0)
            v = self.fields_table.item(r, 1)
            key = k.text().strip() if k else ""
            if key:
                fields[key] = v.text() if v else ""
        with slicer.util.tryWithErrorDisplay(_("Could not save the metadata.")):
            self.logic.save_metadata(self.subject_edit.text.strip(), fields)
            slicer.util.showStatusMessage(_("Metadata saved."), 3000)

    def update_enabled(self) -> None:
        has_image = self.logic is not None and self.logic.image is not None
        for w in (
            self.editor,
            self.save_button,
            self.revert_button,
            self.save_meta_button,
            self.subject_edit,
            self.fields_table,
        ):
            w.enabled = has_image


#
# Logic
#


class ImzDeskLogic(ScriptedLoadableModuleLogic):
    """Everything the panel does, usable without it (e.g. from the Python console)."""

    def __init__(self) -> None:
        ScriptedLoadableModuleLogic.__init__(self)
        self.workspace = None
        self.entry = None
        self.image = None
        self.cache = None
        self.volume_node = None
        self.segmentation_node = None
        self._new_ids: dict[str, int] = {}

    # -- workspace / image ---------------------------------------------------------------
    def open_workspace(self, path: str | os.PathLike) -> None:
        from ImzDeskLib.workspace import Workspace

        self.workspace = Workspace(path)

    def load(self, entry, colormap: str = "Inferno", progress=None, show: bool = True) -> None:
        """Open ``entry`` and create its TIC volume and label segmentation."""
        from ImzDeskLib.cache import open_image, tic_values

        self.close_image()
        image, cache = open_image(entry.path, entry.ibd_path)
        self.entry, self.image, self.cache = entry, image, cache
        tic = image.raster(tic_values(image, cache, progress))
        self.volume_node = self.create_volume(f"{image.name} TIC", tic, image.mpp)
        self.set_colormap(colormap)
        self.segmentation_node = self.create_segmentation(f"{image.name} labels")
        if show:
            self.show()

    def close_image(self) -> None:
        """Remove the current image's nodes from the scene and release its files."""
        for node in (self.segmentation_node, self.volume_node):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        if self.image is not None:
            self.image.close()
        self.forget_nodes()

    def forget_nodes(self) -> None:
        self.entry = self.image = self.cache = None
        self.volume_node = self.segmentation_node = None
        self._new_ids = {}

    # -- volumes ---------------------------------------------------------------------------
    @staticmethod
    def spacing_mm(mpp) -> tuple[float, float]:
        """``(x, y)`` voxel size in mm; unknown resolutions are shown as 100 µm."""
        y_mpp, x_mpp = mpp if mpp else (100.0, 100.0)
        return x_mpp / 1000, y_mpp / 1000

    def create_volume(self, name: str, raster: np.ndarray, mpp) -> slicer.vtkMRMLScalarVolumeNode:
        """A one-slice volume showing ``raster`` (``(h, w)``) with physical spacing.

        Rows run top to bottom and columns left to right in the axial view
        (IJK → RAS directions ``diag(-1, -1, 1)``, as for 2D images read by ITK).
        """
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", name)
        values = np.nan_to_num(np.asarray(raster, dtype=np.float32), nan=0.0)
        slicer.util.updateVolumeFromArray(node, values[np.newaxis])
        sx, sy = self.spacing_mm(mpp)
        node.SetSpacing(sx, sy, max(sx, sy))
        node.SetOrigin(0.0, 0.0, 0.0)
        directions = vtk.vtkMatrix4x4()
        directions.SetElement(0, 0, -1)
        directions.SetElement(1, 1, -1)
        node.SetIJKToRASDirectionMatrix(directions)
        node.CreateDefaultDisplayNodes()
        display = node.GetDisplayNode()
        display.SetInterpolate(False)
        valid = values[np.isfinite(raster)] if np.isfinite(raster).any() else values.ravel()
        lo, hi = np.percentile(valid, [1, 99]) if valid.size else (0.0, 1.0)
        display.AutoWindowLevelOff()
        display.SetWindowLevelMinMax(float(lo), float(max(hi, lo + 1e-6)))
        return node

    def set_colormap(self, name: str) -> None:
        if self.volume_node is None:
            return
        color = slicer.mrmlScene.GetFirstNodeByName(name)
        if color is not None:
            self.volume_node.GetDisplayNode().SetAndObserveColorNodeID(color.GetID())

    def show(self) -> None:
        """Show the image alone in the red slice view."""
        lm = slicer.app.layoutManager()
        if lm is None:
            return
        lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutOneUpRedSliceView)
        red = lm.sliceWidget("Red")
        red.mrmlSliceNode().SetOrientationToAxial()
        for display in slicer.util.getNodesByClass("vtkMRMLSliceDisplayNode"):
            display.SetIntersectingSlicesVisibility(False)
        slicer.util.setSliceViewerLayers(
            background=self.volume_node, foreground=None, label=None, fit=True
        )

    # -- labels ----------------------------------------------------------------------------
    def classes(self) -> list:
        """Classes shown for the current image."""
        from ImzDeskLib.workspace import merge_classes

        labels = self.image.labels
        return merge_classes(
            self.image.label_classes,
            self.workspace.settings.classes if self.workspace else [],
            set(np.unique(labels).tolist()),
        )

    def create_segmentation(self, name: str) -> slicer.vtkMRMLSegmentationNode:
        """A segmentation with one segment per class, filled from the label file."""
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
        node.CreateDefaultDisplayNodes()
        node.SetReferenceImageGeometryParameterFromVolumeNode(self.volume_node)
        node.GetDisplayNode().SetOpacity2DFill(0.5)
        segmentation = node.GetSegmentation()
        labels = self.image.labels
        for c in self.classes():
            sid = f"{SEGMENT_PREFIX}{c.id}"
            segmentation.AddEmptySegment(sid, c.name, hex_to_rgb(c.color))
            mask = labels == c.id
            if mask.any():
                slicer.util.updateSegmentBinaryLabelmapFromArray(
                    mask[np.newaxis].astype(np.uint8), node, sid, self.volume_node
                )
        return node

    def labels_from_segmentation(self) -> tuple[np.ndarray, list]:
        """Label raster and classes for the segments currently in the scene.

        Segments created in the editor get a new class id, which they keep
        until the image is closed. Where segments overlap, the later wins.
        """
        from imzdesk import LabelClass

        segmentation = self.segmentation_node.GetSegmentation()
        settings = self.workspace.settings if self.workspace else None
        labels = np.zeros(self.image.shape, np.uint8)
        classes = []
        taken = set()
        for i in range(segmentation.GetNumberOfSegments()):
            sid = segmentation.GetNthSegmentID(i)
            if sid.startswith(SEGMENT_PREFIX) and sid[len(SEGMENT_PREFIX) :].isdigit():
                cid = int(sid[len(SEGMENT_PREFIX) :])
            elif sid in self._new_ids:
                cid = self._new_ids[sid]
            else:
                cid = settings.next_class_id(taken) if settings else max(taken | {0}) + 1
                self._new_ids[sid] = cid
            taken.add(cid)
            segment = segmentation.GetSegment(sid)
            classes.append(
                LabelClass(id=cid, name=segment.GetName(), color=rgb_to_hex(segment.GetColor()))
            )
            arr = slicer.util.arrayFromSegmentBinaryLabelmap(
                self.segmentation_node, sid, self.volume_node
            )
            if arr is not None:
                labels[arr[0] > 0] = cid
        return labels, classes

    def has_unsaved_labels(self) -> bool:
        if self.image is None or self.segmentation_node is None:
            return False
        if not slicer.mrmlScene.IsNodePresent(self.segmentation_node):
            return False
        labels, _classes = self.labels_from_segmentation()
        return not np.array_equal(labels, self.image.labels)

    def save_labels(self) -> None:
        """Write the label raster and its classes; add new classes to the workspace."""
        labels, classes = self.labels_from_segmentation()
        self.image.save_labels(labels, classes)
        if self.workspace is not None:
            settings = self.workspace.settings
            by_id = {c.id: c for c in settings.classes}
            changed = False
            for c in classes:
                if by_id.get(c.id) != c:
                    by_id[c.id] = c
                    changed = True
            if changed:
                settings.classes = list(by_id.values())
                self.workspace.save_settings(settings)

    # -- metadata --------------------------------------------------------------------------
    def save_metadata(self, subject_id: str, fields: dict[str, str]) -> None:
        from imzdesk import ImageMetadata

        self.image.save_metadata(ImageMetadata(subject_id=subject_id, fields=fields))


#
# Test
#


def write_test_imzml(path: Path, shape=(6, 8), mpp=(25.0, 50.0)) -> Path:
    """Write a tiny continuous-mode imzML whose TIC encodes the pixel position.

    Spectrum ``(y, x)`` has one peak at m/z 200 of height ``1 + 10 * y + x``.
    """
    import uuid

    h, w = shape
    mz = np.array([100.0, 200.0, 300.0], dtype=np.float32)
    ibd = path.with_suffix(".ibd")
    uid = uuid.uuid4()
    blob = bytearray(uid.bytes)
    mz_offset = len(blob)
    blob += mz.tobytes()
    spectra = []
    for y in range(h):
        for x in range(w):
            inten = np.array([0.0, 1 + 10 * y + x, 0.0], dtype=np.float32)
            spectra.append((x + 1, y + 1, len(blob), float(inten.sum())))
            blob += inten.tobytes()
    ibd.write_bytes(bytes(blob))
    items = []
    for i, (x, y, off, tic) in enumerate(spectra):
        items.append(f"""
<spectrum id="s{i}" defaultArrayLength="0" index="{i}">
 <referenceableParamGroupRef ref="spectrum"/>
 <cvParam cvRef="MS" accession="MS:1000285" name="total ion current" value="{tic}"/>
 <scanList count="1"><scan>
  <cvParam cvRef="IMS" accession="IMS:1000050" name="position x" value="{x}"/>
  <cvParam cvRef="IMS" accession="IMS:1000051" name="position y" value="{y}"/>
 </scan></scanList>
 <binaryDataArrayList count="2">
  <binaryDataArray encodedLength="0"><referenceableParamGroupRef ref="mzArray"/>
   <cvParam cvRef="IMS" accession="IMS:1000103" name="external array length" value="3"/>
   <cvParam cvRef="IMS" accession="IMS:1000102" name="external offset" value="{mz_offset}"/>
   <binary/></binaryDataArray>
  <binaryDataArray encodedLength="0"><referenceableParamGroupRef ref="intensityArray"/>
   <cvParam cvRef="IMS" accession="IMS:1000103" name="external array length" value="3"/>
   <cvParam cvRef="IMS" accession="IMS:1000102" name="external offset" value="{off}"/>
   <binary/></binaryDataArray>
 </binaryDataArrayList>
</spectrum>""")
    path.write_text(
        f"""<?xml version="1.0" encoding="ISO-8859-1"?>
<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1">
<fileDescription><fileContent>
 <cvParam cvRef="IMS" accession="IMS:1000030" name="continuous"/>
 <cvParam cvRef="IMS" accession="IMS:1000080" name="universally unique identifier" value="{{{uid}}}"/>
 <cvParam cvRef="MS" accession="MS:1000128" name="profile spectrum"/>
</fileContent></fileDescription>
<referenceableParamGroupList count="3">
 <referenceableParamGroup id="spectrum"><cvParam cvRef="MS" accession="MS:1000511" name="ms level" value="1"/></referenceableParamGroup>
 <referenceableParamGroup id="mzArray">
  <cvParam cvRef="MS" accession="MS:1000514" name="m/z array"/>
  <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>
 </referenceableParamGroup>
 <referenceableParamGroup id="intensityArray">
  <cvParam cvRef="MS" accession="MS:1000515" name="intensity array"/>
  <cvParam cvRef="MS" accession="MS:1000521" name="32-bit float"/>
  <cvParam cvRef="MS" accession="MS:1000576" name="no compression"/>
 </referenceableParamGroup>
</referenceableParamGroupList>
<scanSettingsList count="1"><scanSettings id="ss">
 <cvParam cvRef="IMS" accession="IMS:1000042" name="max count of pixels x" value="{w}"/>
 <cvParam cvRef="IMS" accession="IMS:1000043" name="max count of pixels y" value="{h}"/>
 <cvParam cvRef="IMS" accession="IMS:1000046" name="pixel size (x)" value="{mpp[1]}"/>
 <cvParam cvRef="IMS" accession="IMS:1000047" name="pixel size y" value="{mpp[0]}"/>
</scanSettings></scanSettingsList>
<run id="run"><spectrumList count="{len(spectra)}">{"".join(items)}
</spectrumList></run>
</mzML>
""",
        encoding="ISO-8859-1",
    )
    return path


class ImzDeskTest(ScriptedLoadableModuleTest):
    """Round trip: workspace → TIC volume → segmentation → saved labels."""

    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_load_annotate_save()

    def test_load_annotate_save(self):
        import tempfile

        from imzdesk import Image, LabelClass

        root = Path(tempfile.mkdtemp(prefix="imzdesk-test-"))
        (root / "cohort").mkdir()
        path = write_test_imzml(root / "cohort" / "a.imzML")
        labels = np.zeros((6, 8), np.uint8)
        labels[1:3, 2:5] = 2
        Image(path).save_labels(labels, [LabelClass(id=2, name="Tumour", color="#FF0000")])

        logic = ImzDeskLogic()
        logic.open_workspace(root)
        entries = logic.workspace.scan()
        self.assertEqual([e.id for e in entries], ["cohort/a.imzML"])
        logic.load(entries[0], show=False)

        vol = logic.volume_node
        arr = slicer.util.arrayFromVolume(vol)
        self.assertEqual(arr.shape, (1, 6, 8))
        self.assertEqual(arr[0, 4, 3], 1 + 10 * 4 + 3)
        np.testing.assert_allclose(vol.GetSpacing()[:2], (0.05, 0.025))
        # pixel (y=4, x=3) sits at RAS (-x * sx, -y * sy, 0)
        ijk_to_ras = vtk.vtkMatrix4x4()
        vol.GetIJKToRASMatrix(ijk_to_ras)
        ras = ijk_to_ras.MultiplyPoint((3, 4, 0, 1))
        np.testing.assert_allclose(ras[:3], (-0.15, -0.1, 0.0), atol=1e-9)

        seg = logic.segmentation_node.GetSegmentation()
        names = [seg.GetNthSegment(i).GetName() for i in range(seg.GetNumberOfSegments())]
        self.assertIn("Tumour", names)  # the image's own class
        self.assertIn("Background", names)  # workspace default class 1
        self.assertNotIn("Positive", names)  # workspace class 2 is "Tumour" in this image
        self.assertFalse(logic.has_unsaved_labels())

        # paint: add a new segment over the bottom row and save
        sid = seg.AddEmptySegment("", "Necrosis", (0.0, 0.0, 1.0))
        mask = np.zeros((1, 6, 8), np.uint8)
        mask[0, 5, :] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(mask, logic.segmentation_node, sid, vol)
        self.assertTrue(logic.has_unsaved_labels())
        logic.save_labels()
        self.assertFalse(logic.has_unsaved_labels())

        saved = Image(path)
        new_id = next(c.id for c in saved.label_classes if c.name == "Necrosis")
        self.assertTrue((saved.labels[5] == new_id).all())
        self.assertTrue((saved.labels[1:3, 2:5] == 2).all())
        self.assertIn("Necrosis", [c.name for c in logic.workspace.settings.classes])

        logic.close_image()
        self.assertIsNone(logic.image)
        self.delayDisplay("Test passed")
