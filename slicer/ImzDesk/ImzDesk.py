"""imzDesk: inspect, register, annotate and model mass spectrometry images in 3D Slicer."""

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

SEGMENT_PREFIX = "imzDesk_"
COLORMAPS = ["Inferno", "Viridis", "Magma", "Plasma", "Cividis", "Grey", "Iron", "Rainbow"]
EFFECTS = ["Paint", "Erase", "Magic wand", "Islands", "Smoothing", "Scissors"]
WAND_BIN_WIDTH = 1.0
MODULE_DIR = Path(__file__).resolve().parent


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


def register_wand_effect() -> None:
    """Add the magic wand to the Segment Editor (once per session)."""
    try:
        import qSlicerSegmentationsEditorEffectsPythonQt as effects
    except ImportError:
        return
    factory = slicer.qSlicerSegmentEditorEffectFactory.instance()
    if any(e.name == "Magic wand" for e in factory.registeredEffects()):
        return
    instance = effects.qSlicerSegmentEditorScriptedEffect(None)
    instance.setPythonSource(str(MODULE_DIR / "ImzDeskEffects" / "MagicWand.py").replace("\\", "/"))
    instance.self().register()


#
# Module
#


class ImzDesk(ScriptedLoadableModule):
    """Module definition shown in Slicer's module list."""

    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = _("imzDesk")
        self.parent.categories = [_("Mass Spectrometry")]
        self.parent.dependencies = ["Segmentations", "SegmentEditor", "Markups", "Plots"]
        self.parent.contributors = ["Aryan Farahmand (Med-i Lab, Queen's University)"]
        self.parent.helpText = _(
            "Browse a workspace of imzML mass spectrometry images, view them as TIC, "
            "ion or false-RGB images, register an optical image, paint semantic "
            "segmentation labels and evaluate PCA-LDA classifiers. Everything is "
            "stored in <code>.imzDesk</code> folders next to the images and can be "
            'read in Python with the <a href="https://pypi.org/project/imzdesk/">imzdesk</a> package.'
        )
        self.parent.acknowledgementText = _(
            "Developed at the Med-i Lab / Perk Lab, Queen's University."
        )
        slicer.app.connect("startupCompleted()", register_wand_effect)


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
        self.items: dict[str, qt.QTreeWidgetItem] = {}
        self.editor = None
        self.monitor = None
        self.thumbs = None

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
        self.layout.insertWidget(0, box)

        def install():
            with slicer.util.tryWithErrorDisplay(
                _("Installing the packages failed."), waitCursor=True
            ):
                install_dependencies(self.module_dir)
                box.deleteLater()
                self._build()

        button.connect("clicked()", install)

    def _build(self) -> None:
        from ImzDeskWidgets.common import JobMonitor, setting
        from ImzDeskWidgets.modeling import ModelingPanel
        from ImzDeskWidgets.optical import OpticalPanel
        from ImzDeskWidgets.rgb import RgbPanel

        register_wand_effect()
        self.logic = ImzDeskLogic()
        self.monitor = JobMonitor(2)
        self.thumbs = JobMonitor(1)
        self.logic.run_modal = self.monitor.run_modal
        layout = self.layout
        insert_at = 0

        def add_section(title: str):
            nonlocal insert_at
            box = ctk.ctkCollapsibleButton()
            box.text = title
            layout.insertWidget(insert_at, box)
            insert_at += 1
            return box

        # Workspace -----------------------------------------------------------------------
        ws_box = add_section(_("Workspace"))
        ws = qt.QFormLayout(ws_box)
        self.path_edit = ctk.ctkPathLineEdit()
        self.path_edit.filters = ctk.ctkPathLineEdit.Dirs
        self.path_edit.settingKey = "imzDesk/WorkspaceHistory"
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
        thumb_row = qt.QHBoxLayout()
        self.thumb_check = qt.QCheckBox(_("Thumbnails:"))
        self.thumb_check.checked = setting("ShowThumbnails", "true") in (True, "true")
        self.thumb_combo = qt.QComboBox()
        self.thumb_combo.toolTip = _("How thumbnails are drawn; stored in the workspace settings")
        thumb_row.addWidget(self.thumb_check)
        thumb_row.addWidget(self.thumb_combo, 1)
        ws.addRow(thumb_row)
        self.tree = qt.QTreeWidget()
        self.tree.setHeaderLabels([_("Image"), _("Labels"), _("Optical")])
        self.tree.setMinimumHeight(260)
        self.tree.iconSize = qt.QSize(48, 48)
        self.tree.header().setSectionResizeMode(0, qt.QHeaderView.Stretch)
        self.tree.header().setStretchLastSection(False)
        self.tree.toolTip = _("Double-click an image to open it")
        ws.addRow(self.tree)
        self.ws_status = qt.QLabel()
        ws.addRow(self.ws_status)

        # Image -------------------------------------------------------------------------------
        img_box = add_section(_("Image"))
        img = qt.QFormLayout(img_box)
        self.info_label = qt.QLabel(_("No image open."))
        self.info_label.wordWrap = True
        self.info_label.textInteractionFlags = qt.Qt.TextSelectableByMouse
        img.addRow(self.info_label)
        self.display_combo = qt.QComboBox()
        self.display_combo.addItem(_("TIC"), "tic")
        self.display_combo.addItem(_("Ion image"), "ion")
        self.display_combo.addItem(_("False RGB"), "rgb")
        img.addRow(_("Show:"), self.display_combo)
        self.cmap_combo = qt.QComboBox()
        self.cmap_combo.addItems(COLORMAPS)
        saved = setting("Colormap", "Inferno")
        if saved in COLORMAPS:
            self.cmap_combo.currentText = saved
        img.addRow(_("Colormap:"), self.cmap_combo)
        ion_row = qt.QHBoxLayout()
        self.ion_mz = qt.QDoubleSpinBox()
        self.ion_mz.setRange(0, 1e6)
        self.ion_mz.decimals = 4
        self.ion_mz.prefix = "m/z "
        self.ion_tol = qt.QDoubleSpinBox()
        self.ion_tol.setRange(0.0001, 100)
        self.ion_tol.decimals = 4
        self.ion_tol.value = 0.5
        self.ion_tol.prefix = "± "
        self.ion_button = qt.QPushButton(_("Show"))
        ion_row.addWidget(self.ion_mz, 1)
        ion_row.addWidget(self.ion_tol, 1)
        ion_row.addWidget(self.ion_button)
        img.addRow(_("Ion image:"), ion_row)

        spec_row = qt.QHBoxLayout()
        self.spectrum_check = qt.QCheckBox(_("Show spectrum"))
        self.spectrum_check.toolTip = _("Add a plot below the image")
        self.pick_widget = slicer.qSlicerMarkupsPlaceWidget()
        self.pick_widget.setMRMLScene(slicer.mrmlScene)
        self.pick_widget.buttonsVisible = False
        self.pick_widget.placeButton().show()
        self.pick_widget.placeButton().text = _("Pick pixel")
        self.pick_widget.placeButton().toolButtonStyle = qt.Qt.ToolButtonTextBesideIcon
        self.mean_button = qt.QPushButton(_("Mean spectrum"))
        spec_row.addWidget(self.spectrum_check)
        spec_row.addWidget(self.pick_widget)
        spec_row.addWidget(self.mean_button)
        img.addRow(_("Spectrum:"), spec_row)

        crop_row = qt.QHBoxLayout()
        self.crop_edit_button = qt.QPushButton(_("Edit"))
        self.crop_edit_button.toolTip = _("Drag the box handles in the view, then Apply")
        self.crop_apply_button = qt.QPushButton(_("Apply"))
        self.crop_clear_button = qt.QPushButton(_("Clear"))
        self.crop_label = qt.QLabel()
        for w in (self.crop_edit_button, self.crop_apply_button, self.crop_clear_button):
            crop_row.addWidget(w)
        crop_row.addWidget(self.crop_label, 1)
        img.addRow(_("Crop:"), crop_row)

        self.rgb_box = ctk.ctkCollapsibleGroupBox()
        self.rgb_box.title = _("False RGB")
        rgb_form = qt.QFormLayout(self.rgb_box)
        self.rgb_panel = RgbPanel(rgb_form, self.on_compute_rgb)
        img.addRow(self.rgb_box)
        self.rgb_box.collapsed = True

        # Optical -----------------------------------------------------------------------------
        opt_box = add_section(_("Optical image"))
        opt = qt.QFormLayout(opt_box)
        self.optical_panel = OpticalPanel(opt, self)
        opt_box.collapsed = True

        # Annotation ----------------------------------------------------------------------
        ann_box = add_section(_("Annotation"))
        ann = qt.QVBoxLayout(ann_box)
        self.editor = slicer.qMRMLSegmentEditorWidget()
        self.editor.setMRMLScene(slicer.mrmlScene)
        self.editor.setSegmentationNodeSelectorVisible(False)
        self.editor.setSourceVolumeNodeSelectorVisible(False)
        self.editor.setSwitchToSegmentationsButtonVisible(False)
        self.editor.setShow3DButtonVisible(False)
        self.editor.unorderedEffectsVisible = False
        self.editor.setEffectNameOrder(EFFECTS)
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
        meta_box = add_section(_("Metadata"))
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

        # Modeling ----------------------------------------------------------------------------
        model_box = add_section(_("Modeling"))
        model = qt.QFormLayout(model_box)
        self.modeling_panel = ModelingPanel(model, self)
        model_box.collapsed = True
        model_box.connect("contentsCollapsed(bool)", self._on_modeling_toggled)

        # Connections -------------------------------------------------------------------------
        self.path_edit.connect("currentPathChanged(QString)", self.on_workspace_changed)
        rescan.connect("clicked()", self.refresh_tree)
        self.filter_edit.connect("textChanged(QString)", self.apply_filter)
        self.thumb_check.connect("toggled(bool)", self._on_thumb_toggled)
        self.thumb_combo.connect("activated(int)", self._on_thumb_spec)
        self.tree.connect("itemDoubleClicked(QTreeWidgetItem*,int)", self.on_item_activated)
        self.display_combo.connect("activated(int)", self.on_display_changed)
        self.cmap_combo.connect("currentTextChanged(QString)", self.on_colormap_changed)
        self.ion_button.connect("clicked()", self.on_show_ion)
        self.spectrum_check.connect("toggled(bool)", lambda on: self.apply_layout())
        self.mean_button.connect("clicked()", self.on_mean_spectrum)
        self.crop_edit_button.connect("clicked()", self.on_edit_crop)
        self.crop_apply_button.connect("clicked()", self.on_apply_crop)
        self.crop_clear_button.connect("clicked()", self.on_clear_crop)
        self.save_button.connect("clicked()", self.on_save_labels)
        self.revert_button.connect("clicked()", self.on_revert)
        add_field.connect("clicked()", self.on_add_field)
        remove_field.connect("clicked()", self.on_remove_field)
        self.save_meta_button.connect("clicked()", self.on_save_metadata)
        self.addObserver(
            slicer.mrmlScene, slicer.mrmlScene.StartCloseEvent, self.on_scene_start_close
        )
        self.update_enabled()

        last = setting("Workspace", "")
        if last and os.path.isdir(last):
            self.path_edit.currentPath = last

    def cleanup(self) -> None:
        self.removeObservers()
        for monitor in (self.monitor, self.thumbs):
            if monitor is not None:
                monitor.shutdown()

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
        self.update_info()
        self.update_enabled()

    # -- workspace -------------------------------------------------------------------------
    def on_workspace_changed(self, path: str) -> None:
        from ImzDeskWidgets.common import set_setting

        if not path or not os.path.isdir(path):
            return
        if not self.confirm_discard():
            return
        with slicer.util.tryWithErrorDisplay(_("Could not open the workspace."), waitCursor=True):
            self.logic.close_image()
            self.logic.open_workspace(path)
            set_setting("Workspace", path)
            self.update_info()
            self.refresh_tree()
            self.update_enabled()

    def refresh_tree(self) -> None:
        if self.logic is None or self.logic.workspace is None:
            return
        with slicer.util.WaitCursor():
            self.entries = self.logic.workspace.scan()
        self.tree.clear()
        self.items = {}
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
            item = qt.QTreeWidgetItem(parent, [entry.name, "", ""])
            item.setData(0, qt.Qt.UserRole, i)
            item.setToolTip(0, entry.id)
            self.items[entry.id] = item
            self._mark(item, entry)
        self.tree.expandAll()
        self.tree.resizeColumnToContents(1)
        self.tree.resizeColumnToContents(2)
        self.ws_status.text = _("{n} images").format(n=len(self.entries))
        self.apply_filter(self.filter_edit.text)
        self._fill_thumb_combo()
        self.refresh_thumbnails()
        self.modeling_panel.refresh()

    @staticmethod
    def _mark(item, entry) -> None:
        item.setText(1, "✓" if entry.has_sidecar("labels.npy") else "")
        item.setText(2, "✓" if entry.has_sidecar("optical.yaml") else "")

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
        def work(job):
            from ImzDeskLib.cache import open_image, tic_values

            image, cache = open_image(entry.path, entry.ibd_path)
            job.report(0.0, _("Reading {name}…").format(name=entry.name))
            tic = tic_values(image, cache, lambda f: job.report(f))
            return image, cache, tic

        try:
            image, cache, tic = self.monitor.run_modal(
                _("Reading {name}…").format(name=entry.name), work, cancellable=False
            )
        except Exception as exc:
            slicer.util.errorDisplay(
                _("Could not open {name}: {error}").format(name=entry.name, error=exc)
            )
            return
        with slicer.util.tryWithErrorDisplay(
            _("Could not open {name}.").format(name=entry.name), waitCursor=True
        ):
            self.logic.load(entry, image, cache, tic, colormap=self.cmap_combo.currentText)
            self.ensure_editor_node()
            self.editor.setSegmentationNode(self.logic.segmentation_node)
            self.editor.setSourceVolumeNode(self.logic.volume_node)
            self.pick_widget.setCurrentNode(self.logic.spectrum.ensure_point())
            self.display_combo.setCurrentIndex(0)
            lo, hi = image.mz_range
            self.ion_mz.setRange(0, hi + 100)
            if not lo <= self.ion_mz.value <= hi:
                self.ion_mz.value = round((lo + hi) / 2, 2)
            self.show_metadata()
            self.optical_panel.update()
            self.apply_layout()
            if image.optical_path is not None and image.transform is not None:
                self.optical_panel.show()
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

    # -- thumbnails ------------------------------------------------------------------------
    def _fill_thumb_combo(self) -> None:
        from ImzDeskWidgets.rgb import load_presets

        spec = self.logic.workspace.settings.thumbnail
        self.thumb_combo.clear()
        self.thumb_combo.addItem(_("TIC ({cmap})").format(cmap=self.cmap_combo.currentText), "")
        for name in load_presets():
            self.thumb_combo.addItem(_("False RGB: {name}").format(name=name), name)
        if spec.mode == "rgb":
            idx = self.thumb_combo.findData(spec.name)
            if idx < 0:  # preset not known to this user: keep the workspace's copy
                self.thumb_combo.addItem(_("False RGB: {name}").format(name=spec.name), spec.name)
                idx = self.thumb_combo.count - 1
            self.thumb_combo.setCurrentIndex(idx)

    def _on_thumb_spec(self, index: int) -> None:
        from ImzDeskLib.features import ThumbnailSpec
        from ImzDeskWidgets.rgb import load_presets

        name = self.thumb_combo.itemData(index)
        settings = self.logic.workspace.settings
        if not name:
            spec = ThumbnailSpec(cmap=self.cmap_combo.currentText)
        else:
            presets = load_presets()
            params = presets.get(name) or settings.thumbnail.rgb
            spec = ThumbnailSpec(mode="rgb", rgb=params, name=name)
        if spec != settings.thumbnail:
            settings.thumbnail = spec
            self.logic.workspace.save_settings(settings)
        self.refresh_thumbnails()

    def _on_thumb_toggled(self, on: bool) -> None:
        from ImzDeskWidgets.common import set_setting

        set_setting("ShowThumbnails", "true" if on else "false")
        self.refresh_thumbnails()

    def refresh_thumbnails(self) -> None:
        """Draw thumbnails of every image in the background."""
        from ImzDeskLib.cache import open_image
        from ImzDeskLib.features import thumbnail
        from ImzDeskWidgets.common import colormap_lut, png_icon

        self.thumbs.cancel_all()
        blank = qt.QIcon()
        for item in self.items.values():
            item.setIcon(0, blank)
        if not self.thumb_check.checked or self.logic.workspace is None:
            self.tree.iconSize = qt.QSize(16, 16)
            return
        self.tree.iconSize = qt.QSize(48, 48)
        spec = self.logic.workspace.settings.thumbnail
        if spec.mode == "tic":
            spec = spec.model_copy(update={"cmap": self.cmap_combo.currentText})
        lut = colormap_lut(spec.cmap)

        for entry in self.entries:

            def work(job, entry=entry):
                job.report()
                image, cache = open_image(entry.path, entry.ibd_path)
                try:
                    return thumbnail(image, cache, spec, lut)
                finally:
                    image.close()

            def done(job, entry=entry):
                if job.cancelled:
                    return
                item = self.items.get(entry.id)
                try:
                    data = job.result()
                except Exception as exc:
                    log.warning("no thumbnail for %s: %s", entry.id, exc)
                    if item is not None:
                        item.setToolTip(0, f"{entry.id}\n{exc}")
                    return
                if item is not None:
                    item.setIcon(0, png_icon(data))

            self.thumbs.submit(entry.id, work, on_done=done)

    # -- image -----------------------------------------------------------------------------
    def update_info(self) -> None:
        img = self.logic.image if self.logic else None
        if img is None:
            self.info_label.text = _("No image open.")
            self.crop_label.text = ""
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
        c = img.crop
        self.crop_label.text = (
            _("rows {y0}–{y1}, columns {x0}–{x1}").format(
                y0=c.y0, y1=c.y1 - 1, x0=c.x0, x1=c.x1 - 1
            )
            if c
            else _("whole image")
        )

    def apply_layout(self, side_by_side: bool | None = None) -> None:
        """Arrange the views for the current options."""
        from ImzDeskWidgets.views import set_layout

        if self.logic is None or self.logic.image is None:
            return
        if side_by_side is None:
            side_by_side = self.optical_panel.side_radio.checked and self.logic.optical.loaded
        changed = set_layout(side_by_side, self.spectrum_check.checked)
        self.logic.show_background(fit=changed)
        self.optical_panel.assign_layers()

    def on_display_changed(self, index: int) -> None:
        mode = self.display_combo.itemData(index)
        if self.logic is None or self.logic.image is None:
            return
        if mode == "tic":
            self.logic.show_tic()
        elif mode == "ion":
            self.on_show_ion()
        elif self.logic.rgb_node is not None:
            self.logic.show_rgb()
        else:
            self.rgb_box.collapsed = False
            self.rgb_panel._on_compute()

    def on_colormap_changed(self, name: str) -> None:
        from ImzDeskWidgets.common import set_setting

        set_setting("Colormap", name)
        if self.logic is not None:
            self.logic.set_colormap(name)
            if self.logic.workspace is not None:
                self._fill_thumb_combo()
                if self.logic.workspace.settings.thumbnail.mode == "tic":
                    self.refresh_thumbnails()

    def on_show_ion(self) -> None:
        if self.logic is None or self.logic.image is None:
            return
        mz, tol = self.ion_mz.value, self.ion_tol.value
        try:
            values = self.monitor.run_modal(
                _("Ion image at m/z {mz:g}…").format(mz=mz),
                lambda job: self.logic.ion_values(mz, tol),
            )
        except Exception as exc:
            slicer.util.errorDisplay(
                _("Could not compute the ion image: {error}").format(error=exc)
            )
            return
        self.logic.show_scalar(values, f"m/z {mz:g} ± {tol:g}")
        self.display_combo.setCurrentIndex(self.display_combo.findData("ion"))

    def on_compute_rgb(self, params) -> None:
        from ImzDeskLib.features import false_rgb

        if self.logic is None or self.logic.image is None:
            return
        image, cache = self.logic.image, self.logic.cache
        try:
            rgb = self.monitor.run_modal(
                _("Computing false RGB ({method})…").format(method=params.method.upper()),
                lambda job: false_rgb(image, cache, params, lambda f: job.report(f)),
            )
        except Exception as exc:
            from ImzDeskLib.jobs import Cancelled

            if not isinstance(exc, Cancelled):
                slicer.util.errorDisplay(_("False RGB failed: {error}").format(error=exc))
            return
        self.logic.set_rgb(rgb, params)
        self.logic.show_rgb()
        self.display_combo.setCurrentIndex(self.display_combo.findData("rgb"))

    def on_mean_spectrum(self) -> None:
        if self.logic is None or self.logic.image is None:
            return
        if not self.spectrum_check.checked:
            self.spectrum_check.checked = True
        try:
            mz, intensity = self.monitor.run_modal(
                _("Mean spectrum…"), lambda job: self.logic.mean_spectrum(lambda f: job.report(f))
            )
        except Exception as exc:
            slicer.util.errorDisplay(str(exc))
            return
        self.logic.spectrum.show_mean(mz, intensity)

    # -- crop ------------------------------------------------------------------------------
    def on_edit_crop(self) -> None:
        self.logic.edit_crop()
        self.crop_apply_button.enabled = True

    def on_apply_crop(self) -> None:
        with slicer.util.tryWithErrorDisplay(_("Could not save the crop.")):
            self.logic.apply_crop()
        self._after_crop()

    def on_clear_crop(self) -> None:
        self.logic.clear_crop()
        self._after_crop()

    def _after_crop(self) -> None:
        self.crop_apply_button.enabled = False
        self.update_info()
        if self.display_combo.currentData == "rgb":
            self.on_compute_rgb(self.logic.rgb_params or self.rgb_panel.params())
        self.refresh_thumbnail_of(self.logic.entry)

    def refresh_thumbnail_of(self, entry) -> None:
        if entry is None or not self.thumb_check.checked:
            return
        from ImzDeskLib.cache import open_image
        from ImzDeskLib.features import thumbnail
        from ImzDeskWidgets.common import colormap_lut, png_icon

        spec = self.logic.workspace.settings.thumbnail
        if spec.mode == "tic":
            spec = spec.model_copy(update={"cmap": self.cmap_combo.currentText})
        lut = colormap_lut(spec.cmap)

        def work(job):
            image, cache = open_image(entry.path, entry.ibd_path)
            try:
                return thumbnail(image, cache, spec, lut)
            finally:
                image.close()

        def done(job):
            item = self.items.get(entry.id)
            if item is not None and not job.cancelled:
                try:
                    item.setIcon(0, png_icon(job.result()))
                except Exception as exc:
                    log.warning("no thumbnail for %s: %s", entry.id, exc)

        self.thumbs.submit(entry.id, work, on_done=done)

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
        if entry is None:
            return
        item = self.items.get(entry.id)
        if item is not None:
            self._mark(item, entry)
        self.modeling_panel.refresh()

    def _on_modeling_toggled(self, collapsed: bool) -> None:
        if not collapsed:
            self.modeling_panel.refresh()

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
            self.modeling_panel.refresh()

    def update_enabled(self) -> None:
        has_image = self.logic is not None and self.logic.image is not None
        for w in (
            self.editor,
            self.save_button,
            self.revert_button,
            self.save_meta_button,
            self.subject_edit,
            self.fields_table,
            self.display_combo,
            self.ion_mz,
            self.ion_tol,
            self.ion_button,
            self.spectrum_check,
            self.pick_widget,
            self.mean_button,
            self.crop_edit_button,
            self.crop_clear_button,
            self.rgb_panel.compute_button,
        ):
            w.enabled = has_image
        self.crop_apply_button.enabled = has_image and self.logic.crop_roi is not None
        if self.logic is not None:
            self.optical_panel.update()


#
# Logic
#


class ImzDeskLogic(ScriptedLoadableModuleLogic):
    """Everything the panel does, usable without it (e.g. from the Python console)."""

    def __init__(self) -> None:
        from ImzDeskWidgets.optical import OpticalView
        from ImzDeskWidgets.spectrum import SpectrumView

        ScriptedLoadableModuleLogic.__init__(self)
        self.workspace = None
        self.entry = None
        self.image = None
        self.cache = None
        self.volume_node = None
        self.rgb_node = None
        self.rgb_params = None
        self.segmentation_node = None
        self.crop_roi = None
        self.prediction_node = None
        self.prediction_colors = None
        self.background = "scalar"
        self.spectrum = SpectrumView(self)
        self.optical = OpticalView(self)
        self._new_ids: dict[str, int] = {}
        self._wand_features = None

        def run_modal(label, fn, cancellable=True):
            from ImzDeskLib.jobs import Job

            return fn(Job(label))

        self.run_modal = run_modal

    # -- workspace / image ---------------------------------------------------------------
    def open_workspace(self, path: str | os.PathLike) -> None:
        from ImzDeskLib.workspace import Workspace

        self.workspace = Workspace(path)

    def load(self, entry, image=None, cache=None, tic=None, colormap: str = "Inferno") -> None:
        """Show ``entry``: its TIC volume and label segmentation.

        ``image``, ``cache`` and ``tic`` may come from a worker thread that
        already opened the image; otherwise the image is opened here.
        """
        from ImzDeskLib.cache import open_image, tic_values

        self.close_image()
        if image is None:
            image, cache = open_image(entry.path, entry.ibd_path)
        if tic is None:
            tic = tic_values(image, cache)
        self.entry, self.image, self.cache = entry, image, cache
        self._tic = self._scalar = image.raster(tic)
        self.volume_node = self.create_volume(f"{image.name} TIC", self._tic, image.mpp)
        self.set_colormap(colormap)
        self.segmentation_node = self.create_segmentation(f"{image.name} labels")
        self.background = "scalar"
        if image.crop is not None:
            self.show_crop_outline()

    def close_image(self) -> None:
        """Remove the current image's nodes from the scene and release its files."""
        self.spectrum.clear()
        self.optical.clear()
        for node in (
            self.segmentation_node,
            self.volume_node,
            self.rgb_node,
            self.crop_roi,
            self.prediction_node,
            self.prediction_colors,
        ):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        if self.image is not None:
            self.image.close()
        self.forget_nodes()

    def forget_nodes(self) -> None:
        self.entry = self.image = self.cache = None
        self.volume_node = self.segmentation_node = self.rgb_node = None
        self.crop_roi = self.prediction_node = self.prediction_colors = None
        self.rgb_params = None
        self._new_ids = {}
        self._wand_features = None
        self.spectrum.forget()
        self.optical.forget()

    # -- volumes ---------------------------------------------------------------------------
    @staticmethod
    def spacing_mm(mpp) -> tuple[float, float]:
        """``(x, y)`` voxel size in mm; unknown resolutions are shown as 100 µm."""
        from ImzDeskLib.geometry import spacing_mm

        return spacing_mm(mpp)

    @staticmethod
    def place_volume(node, spacing, origin=(0.0, 0.0)) -> None:
        """Give a one-slice volume its geometry (see :mod:`ImzDeskLib.geometry`)."""
        sx, sy = spacing
        node.SetSpacing(sx, sy, max(sx, sy))
        node.SetOrigin(origin[0], origin[1], 0.0)
        directions = vtk.vtkMatrix4x4()
        directions.SetElement(0, 0, -1)
        directions.SetElement(1, 1, -1)
        node.SetIJKToRASDirectionMatrix(directions)

    def create_volume(self, name: str, raster: np.ndarray, mpp) -> slicer.vtkMRMLScalarVolumeNode:
        """A one-slice volume showing ``raster`` (``(h, w)``) with physical spacing.

        Rows run top to bottom and columns left to right in the axial view
        (IJK → RAS directions ``diag(-1, -1, 1)``, as for 2D images read by ITK).
        """
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", name)
        self._fill_scalar(node, raster)
        self.place_volume(node, self.spacing_mm(mpp))
        node.CreateDefaultDisplayNodes()
        node.GetDisplayNode().SetInterpolate(False)
        self._window(node, raster)
        return node

    @staticmethod
    def _fill_scalar(node, raster) -> None:
        values = np.nan_to_num(np.asarray(raster, dtype=np.float32), nan=0.0)
        slicer.util.updateVolumeFromArray(node, values[np.newaxis])

    def _window(self, node, raster) -> None:
        """Window the display to the 1–99th percentile of the pixels inside the crop."""
        raster = np.asarray(raster, dtype=np.float32)
        valid = np.isfinite(raster)
        if self.image is not None and raster.shape == self.image.shape:
            valid &= self.image.crop_mask
        values = raster[valid]
        lo, hi = np.percentile(values, [1, 99]) if values.size else (0.0, 1.0)
        display = node.GetDisplayNode()
        display.AutoWindowLevelOff()
        display.SetWindowLevelMinMax(float(lo), float(max(hi, lo + 1e-6)))

    def show_scalar(self, raster: np.ndarray, name: str) -> None:
        """Replace the scalar image (TIC or ion image) and show it."""
        self._fill_scalar(self.volume_node, raster)
        self.volume_node.SetName(f"{self.image.name} {name}")
        self._window(self.volume_node, raster)
        self._scalar = raster
        self.background = "scalar"
        self.show_background()

    def show_tic(self) -> None:
        """Show the TIC image."""
        self.show_scalar(self._tic, "TIC")

    def ion_values(self, mz: float, tolerance: float) -> np.ndarray:
        """Ion image raster (safe in a worker thread)."""
        from ImzDeskLib.features import ion_image

        return ion_image(self.image, mz, tolerance)

    def mean_spectrum(self, progress=None) -> tuple[np.ndarray, np.ndarray]:
        """Mean spectrum of the image, cached (safe in a worker thread)."""
        stacked = self.cache.array(
            "mean", lambda: np.vstack(self.image.mean_spectrum(progress=progress))
        )
        return stacked[0], stacked[1]

    def set_rgb(self, rgb: np.ndarray, params=None) -> None:
        """Store a false-RGB rendering ``(h, w, 3)`` in its vector volume."""
        if self.rgb_node is None or not slicer.mrmlScene.IsNodePresent(self.rgb_node):
            self.rgb_node = slicer.mrmlScene.AddNewNodeByClass(
                "vtkMRMLVectorVolumeNode", f"{self.image.name} false RGB"
            )
            slicer.util.updateVolumeFromArray(self.rgb_node, rgb[np.newaxis])
            self.place_volume(self.rgb_node, self.spacing_mm(self.image.mpp))
            self.rgb_node.CreateDefaultDisplayNodes()
            self.rgb_node.GetDisplayNode().SetInterpolate(False)
        else:
            slicer.util.updateVolumeFromArray(self.rgb_node, rgb[np.newaxis])
        self.rgb_params = params

    def show_rgb(self) -> None:
        """Show the false-RGB volume."""
        if self.rgb_node is not None:
            self.background = "rgb"
            self.show_background()

    def background_node(self):
        """The volume currently shown as the MSI."""
        if self.background == "rgb" and self.rgb_node is not None:
            return self.rgb_node
        return self.volume_node

    def set_colormap(self, name: str) -> None:
        if self.volume_node is None:
            return
        color = slicer.mrmlScene.GetFirstNodeByName(name)
        if color is not None:
            self.volume_node.GetDisplayNode().SetAndObserveColorNodeID(color.GetID())

    def red_composite(self):
        lm = slicer.app.layoutManager()
        if lm is None or lm.sliceWidget("Red") is None:
            return None
        return lm.sliceWidget("Red").sliceLogic().GetSliceCompositeNode()

    def show_background(self, fit: bool = False) -> None:
        """Show the MSI in the red view (keeping the optical overlay and prediction)."""
        comp = self.red_composite()
        node = self.background_node()
        if comp is None or node is None:
            return
        first = comp.GetBackgroundVolumeID() is None
        comp.SetBackgroundVolumeID(node.GetID())
        if self.prediction_node is not None:
            comp.SetLabelVolumeID(self.prediction_node.GetID())
        if fit or first:
            from ImzDeskWidgets.views import fit_slice

            fit_slice("Red")

    def show(self) -> None:
        """Show the image alone in the red slice view."""
        from ImzDeskWidgets.views import set_layout

        set_layout(False, False)
        self.show_background(fit=True)

    def ras_to_pixel(self, ras) -> tuple[int, int] | None:
        """MSI pixel under a RAS point, or ``None`` outside the image."""
        from ImzDeskLib.geometry import ras_to_yx

        if self.image is None:
            return None
        y, x = np.round(ras_to_yx(self.spacing_mm(self.image.mpp), ras)[0]).astype(int)
        h, w = self.image.shape
        return (int(y), int(x)) if 0 <= y < h and 0 <= x < w else None

    def displayed_values(self, view_widget=None) -> np.ndarray:
        """What the red view shows as the MSI: ``(h, w)`` scalars or ``(h, w, 3)`` colours.

        Pixels without a spectrum are ``nan``.
        """
        node = None
        if view_widget is not None:
            node = view_widget.sliceLogic().GetBackgroundLayer().GetVolumeNode()
        if node not in (self.volume_node, self.rgb_node):
            node = self.background_node()
        values = slicer.util.arrayFromVolume(node)[0].astype(np.float32)
        values[~self.image.mask] = np.nan
        return values

    def wand_features(self):
        """Spectra in 1-Da bins for the magic wand (memory-mapped, computed once)."""
        from ImzDeskLib.features import binned

        if self._wand_features is None:
            image, cache = self.image, self.cache
            self._wand_features = self.run_modal(
                _("Binning spectra for the magic wand…"),
                lambda job: binned(image, cache, WAND_BIN_WIDTH, None, lambda f: job.report(f)),
            )
        return self._wand_features

    # -- crop ------------------------------------------------------------------------------
    def _roi(self):
        if self.crop_roi is None or not slicer.mrmlScene.IsNodePresent(self.crop_roi):
            from ImzDeskWidgets.views import slice_node_id

            self.crop_roi = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLMarkupsROINode", "Crop")
            self.crop_roi.CreateDefaultDisplayNodes()
            display = self.crop_roi.GetDisplayNode()
            display.SetFillOpacity(0.0)
            display.SetSelectedColor(1.0, 1.0, 1.0)
            display.SetColor(1.0, 1.0, 1.0)
            red = slice_node_id("Red")
            if red:
                display.SetViewNodeIDs([red])
        return self.crop_roi

    def _place_roi(self, crop) -> None:
        from ImzDeskLib.geometry import crop_to_ras

        (r, a), (rr, ra) = crop_to_ras(crop, self.spacing_mm(self.image.mpp))
        roi = self._roi()
        roi.SetXYZ(r, a, 0.0)
        roi.SetRadiusXYZ(rr, ra, max(rr, ra))

    def edit_crop(self) -> None:
        """Show an editable box around the current crop (or the whole image)."""
        c = self.image.crop
        h, w = self.image.shape
        self._place_roi((c.y0, c.x0, c.y1, c.x1) if c else (0, 0, h, w))
        self.crop_roi.SetLocked(False)
        self.crop_roi.GetDisplayNode().SetHandlesInteractive(True)
        self.crop_roi.SetDisplayVisibility(True)

    def apply_crop(self) -> None:
        """Save the crop given by the box and lock the box."""
        from ImzDeskLib.geometry import ras_to_crop

        if self.crop_roi is None:
            return
        bounds = [0.0] * 6
        self.crop_roi.GetRASBounds(bounds)
        crop = ras_to_crop(bounds[:4], self.spacing_mm(self.image.mpp), self.image.shape)
        self.image.save_crop(crop)
        self._crop_changed()

    def clear_crop(self) -> None:
        """Use the whole image again."""
        self.image.save_crop(None)
        if self.crop_roi is not None and slicer.mrmlScene.IsNodePresent(self.crop_roi):
            slicer.mrmlScene.RemoveNode(self.crop_roi)
        self.crop_roi = None
        self._crop_changed()

    def show_crop_outline(self) -> None:
        """Draw the stored crop as a locked box."""
        c = self.image.crop
        if c is None:
            return
        self._place_roi((c.y0, c.x0, c.y1, c.x1))
        self.crop_roi.SetLocked(True)
        self.crop_roi.GetDisplayNode().SetHandlesInteractive(False)

    def _crop_changed(self) -> None:
        if self.image.crop is not None:
            self.show_crop_outline()
        self._window(self.volume_node, self._scalar)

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
        # labels belong to the MSI: keep them out of the optical (yellow) view
        from ImzDeskWidgets.views import slice_node_id

        red = slice_node_id("Red")
        if red:
            node.GetDisplayNode().SetViewNodeIDs([red])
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

    # -- predictions -----------------------------------------------------------------------
    def show_prediction(self, raster: np.ndarray, name: str) -> None:
        """Show a predicted label raster as a label layer over the image."""
        self.remove_prediction()
        scene = slicer.mrmlScene
        colors = scene.AddNewNodeByClass("vtkMRMLColorTableNode", f"{name} colors")
        colors.SetTypeToUser()
        colors.SetNumberOfColors(256)
        for i in range(256):
            colors.SetColor(i, "", 0.0, 0.0, 0.0, 0.0)
        for c in self.classes():
            r, g, b = hex_to_rgb(c.color)
            colors.SetColor(c.id, c.name, r, g, b, 1.0)
        node = scene.AddNewNodeByClass("vtkMRMLLabelMapVolumeNode", name)
        slicer.util.updateVolumeFromArray(node, np.asarray(raster, np.uint8)[np.newaxis])
        self.place_volume(node, self.spacing_mm(self.image.mpp))
        node.CreateDefaultDisplayNodes()
        node.GetDisplayNode().SetAndObserveColorNodeID(colors.GetID())
        self.prediction_node, self.prediction_colors = node, colors
        comp = self.red_composite()
        if comp is not None:
            comp.SetLabelVolumeID(node.GetID())
            comp.SetLabelOpacity(0.6)

    def remove_prediction(self) -> None:
        for node in (self.prediction_node, self.prediction_colors):
            if node is not None and slicer.mrmlScene.IsNodePresent(node):
                slicer.mrmlScene.RemoveNode(node)
        self.prediction_node = self.prediction_colors = None

    # -- metadata --------------------------------------------------------------------------
    def save_metadata(self, subject_id: str, fields: dict[str, str]) -> None:
        from imzdesk import ImageMetadata

        self.image.save_metadata(ImageMetadata(subject_id=subject_id, fields=fields))


#
# Test
#


def write_test_imzml(path: Path, shape=(6, 8), mpp=(25.0, 50.0)) -> Path:
    """Write a tiny continuous-mode imzML with two tissue types.

    Spectrum ``(y, x)`` has a peak at m/z 200 of height ``1 + 10 * y + x``, and
    a peak of height 50 at m/z 100 in the left half or at m/z 300 in the right half.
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
            left = x < w // 2
            inten = np.array([50.0 * left, 1 + 10 * y + x, 50.0 * (not left)], dtype=np.float32)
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
    """End-to-end checks of the logic in a real Slicer scene."""

    def setUp(self):
        import tempfile

        slicer.mrmlScene.Clear()
        self.root = Path(tempfile.mkdtemp(prefix="imzdesk-test-"))

    def runTest(self):
        for test in (
            self.test_load_annotate_save,
            self.test_display_crop_spectrum_wand,
            self.test_optical_registration,
            self.test_modeling,
            self.test_widget,
        ):
            self.setUp()
            test()
        self.delayDisplay("Test passed")

    def _workspace(self, n=1):
        from imzdesk import Image, ImageMetadata

        paths = []
        for i in range(n):
            (self.root / f"cohort{i}").mkdir()
            path = write_test_imzml(self.root / f"cohort{i}" / f"s{i}.imzML")
            Image(path).save_metadata(ImageMetadata(subject_id=f"P{i}"))
            paths.append(path)
        logic = ImzDeskLogic()
        logic.open_workspace(self.root)
        return logic, paths

    def test_load_annotate_save(self):
        from imzdesk import Image, LabelClass

        logic, (path,) = self._workspace()
        labels = np.zeros((6, 8), np.uint8)
        labels[1:3, 2:5] = 2
        Image(path).save_labels(labels, [LabelClass(id=2, name="Tumour", color="#FF0000")])
        entries = logic.workspace.scan()
        self.assertEqual([e.id for e in entries], ["cohort0/s0.imzML"])
        logic.load(entries[0])

        vol = logic.volume_node
        arr = slicer.util.arrayFromVolume(vol)
        self.assertEqual(arr.shape, (1, 6, 8))
        self.assertEqual(arr[0, 4, 3], 1 + 10 * 4 + 3 + 50)
        np.testing.assert_allclose(vol.GetSpacing()[:2], (0.05, 0.025))
        # pixel (y=4, x=3) sits at RAS (-x * sx, -y * sy, 0)
        ijk_to_ras = vtk.vtkMatrix4x4()
        vol.GetIJKToRASMatrix(ijk_to_ras)
        ras = ijk_to_ras.MultiplyPoint((3, 4, 0, 1))
        np.testing.assert_allclose(ras[:3], (-0.15, -0.1, 0.0), atol=1e-9)
        self.assertEqual(logic.ras_to_pixel(ras[:3]), (4, 3))
        self.assertIsNone(logic.ras_to_pixel((1.0, 1.0, 0.0)))

        seg = logic.segmentation_node.GetSegmentation()
        names = [seg.GetNthSegment(i).GetName() for i in range(seg.GetNumberOfSegments())]
        self.assertIn("Tumour", names)  # the image's own class
        self.assertIn("Background", names)  # workspace default class 1
        self.assertNotIn("Positive", names)  # workspace class 2 is "Tumour" in this image
        self.assertFalse(logic.has_unsaved_labels())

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

    def test_display_crop_spectrum_wand(self):
        from ImzDeskLib.processing import RgbParams
        from ImzDeskLib.wand import intensity_wand, spectral_wand

        logic, _paths = self._workspace()
        logic.load(logic.workspace.scan()[0])
        image = logic.image

        ion = logic.ion_values(200.0, 0.5)
        np.testing.assert_allclose(ion[4, 3], 1 + 10 * 4 + 3)
        logic.show_scalar(ion, "m/z 200")
        np.testing.assert_allclose(slicer.util.arrayFromVolume(logic.volume_node)[0], ion)
        logic.show_tic()

        from ImzDeskLib.features import false_rgb

        rgb = false_rgb(image, logic.cache, RgbParams())
        logic.set_rgb(rgb, RgbParams())
        logic.show_rgb()
        self.assertIs(logic.background_node(), logic.rgb_node)
        self.assertEqual(slicer.util.arrayFromVolume(logic.rgb_node).shape, (1, 6, 8, 3))
        self.assertEqual(logic.displayed_values().shape, (6, 8, 3))

        # crop through the ROI box
        logic.edit_crop()
        from ImzDeskLib.geometry import crop_to_ras

        (r, a), (rr, ra) = crop_to_ras((1, 2, 4, 6), logic.spacing_mm(image.mpp))
        logic.crop_roi.SetXYZ(r, a, 0)
        logic.crop_roi.SetRadiusXYZ(rr, ra, rr)
        logic.apply_crop()
        c = image.crop
        self.assertEqual((c.y0, c.x0, c.y1, c.x1), (1, 2, 4, 6))
        logic.clear_crop()
        self.assertIsNone(image.crop)
        self.assertIsNone(logic.crop_roi)

        # spectra
        logic.spectrum.show_pixel(2, 3)
        self.assertEqual(logic.spectrum.pixel, (2, 3))
        table = slicer.util.arrayFromTableColumn(logic.spectrum.table, "Intensity")
        np.testing.assert_allclose(table, [50, 24, 0])
        mz, mean = logic.mean_spectrum()
        self.assertEqual(mz.shape, mean.shape)
        logic.spectrum.show_mean(mz, mean)
        point = logic.spectrum.ensure_point()
        point.AddControlPoint(-0.25, -0.1, 0)  # pixel (y=4, x=5)
        self.assertEqual(logic.spectrum.pixel, (4, 5))

        # magic wand: spectra of the left half are alike, unlike the right half
        features = logic.wand_features()
        mask = spectral_wand(features, image.pixel_index, (0, 0), 0.6, contiguous=False)
        self.assertTrue(mask[:, :4].all())
        self.assertFalse(mask[:, 4:].any())
        logic.show_tic()
        values = logic.displayed_values()
        self.assertTrue(intensity_wand(values, (0, 0), 0.05)[0, 0])
        logic.close_image()

    def test_optical_registration(self):
        from PIL import Image as PILImage

        from imzdesk import AffineTransform

        logic, (path,) = self._workspace()
        optical_path = path.with_name("s0_optical.png")
        pixels = np.zeros((60, 80, 3), np.uint8)
        pixels[:, :40] = (200, 50, 50)
        PILImage.fromarray(pixels).save(optical_path)
        entry = logic.workspace.scan()[0]
        self.assertEqual(entry.optical_candidates()[0].name, "s0_optical.png")
        logic.load(entry)
        logic.image.set_optical(optical_path)

        data, downsample = logic.optical.read()
        self.assertEqual(data.shape, (60, 80, 3))
        logic.optical.load(data, downsample)
        self.assertTrue(logic.optical.loaded)

        # three pairs: optical (y, x) = 10 × MSI (y, x)
        from ImzDeskLib.geometry import spacing_mm, yx_to_ras

        msi_m = yx_to_ras(spacing_mm(logic.image.mpp))
        opt_m = yx_to_ras(logic.optical.level0_spacing)
        for yx in ((1, 1), (4, 2), (2, 6)):
            r, a, _1 = msi_m @ [*yx, 1]
            logic.optical.msi_points.AddControlPoint(r, a, 0)
            r, a, _1 = opt_m @ [10 * yx[0], 10 * yx[1], 1]
            logic.optical.optical_points.AddControlPoint(r, a, 0)
        landmarks, result = logic.optical.fit("affine")
        self.assertEqual(len(landmarks.landmarks), 3)
        np.testing.assert_allclose(result.transform.matrix, np.diag([0.1, 0.1, 1.0]), atol=1e-6)
        logic.optical.update_transform(result.transform)
        # the registered optical pixel (20, 30) lands on MSI pixel (2, 3)
        m = slicer.util.arrayFromTransformMatrix(logic.optical.transform_node)
        opt_ras = np.array([*(opt_m @ [20, 30, 1])[:2], 0, 1])
        msi_ras = m @ opt_ras
        self.assertEqual(logic.ras_to_pixel(msi_ras[:3]), (2, 3))

        logic.image.save_transform(result.transform)
        from ImzDeskLib.registration import load_landmarks, save_landmarks

        save_landmarks(logic.image, landmarks)
        logic.optical.clear()
        logic.optical.load(data, downsample)  # landmarks come back
        self.assertEqual(logic.optical.msi_points.GetNumberOfControlPoints(), 3)
        self.assertEqual(load_landmarks(logic.image).kind, "affine")
        self.assertIsInstance(logic.image.transform, AffineTransform)
        logic.close_image()

    def test_modeling(self):
        from ImzDeskLib.modeling import Experiment, ExperimentSpec, runs_dir

        from imzdesk import Image

        logic, paths = self._workspace(2)
        labels = np.zeros((6, 8), np.uint8)
        labels[:, :3] = 1
        labels[:, 5:] = 2
        for p in paths:
            Image(p).save_labels(labels)
        entries = logic.workspace.scan()
        spec = ExperimentSpec(images=[e.id for e in entries], classes=[1, 2], k=2)
        lookup = {e.id: (e.path, e.ibd_path) for e in entries}
        result = Experiment(spec, lookup, runs_dir(self.root)).run()
        self.assertGreater(result.report.pixel_accuracy, 0.99)
        logic.load(entries[0])
        logic.show_prediction(result.prediction(entries[0].id), "prediction")
        arr = slicer.util.arrayFromVolume(logic.prediction_node)
        self.assertEqual(arr.shape, (1, 6, 8))
        self.assertTrue((arr[0, :, :4] == 1).all())
        logic.remove_prediction()
        self.assertIsNone(logic.prediction_node)
        logic.close_image()

    def test_widget(self):
        """Build the panel, open a workspace and an image, and use the main buttons."""
        self._workspace(2)
        parent = slicer.qMRMLWidget()
        parent.setLayout(qt.QVBoxLayout())
        parent.setMRMLScene(slicer.mrmlScene)
        widget = ImzDeskWidget(parent)
        widget.setup()
        if widget.logic is None:  # dependencies missing: nothing more to test
            return
        widget.thumb_check.checked = True  # a per-user setting: do not depend on it
        widget.path_edit.currentPath = str(self.root)
        self.assertEqual(len(widget.entries), 2)
        widget.open_entry(widget.entries[0])
        self.assertIsNotNone(widget.logic.image)
        widget.ion_mz.value = 200.0
        widget.on_show_ion()
        widget.rgb_panel.set_params(widget.rgb_panel.params())
        widget.on_compute_rgb(widget.rgb_panel.params())
        self.assertIsNotNone(widget.logic.rgb_node)
        widget.spectrum_check.checked = True
        widget.on_mean_spectrum()
        widget.modeling_panel.refresh()
        for _i in range(500):  # let the thumbnail jobs finish
            slicer.app.processEvents()
            if not widget.thumbs.jobs:
                break
            qt.QThread.msleep(20)
        item = widget.items[widget.entries[0].id]
        self.assertFalse(item.icon(0).isNull())
        widget.logic.close_image()
        widget.cleanup()
