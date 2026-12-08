"""Inspector page "Labels": classes and the painting tools' options.

The Segment Editor does the painting; its own tool bar, undo buttons and
pickers are hidden because the imzDesk tool bar and shortcuts replace them.
Labels are saved automatically shortly after every change.
"""

from __future__ import annotations

import logging

import qt
from slicer.i18n import tr as _

import slicer

from .common import ask_text, set_setting, setting
from .icons import pixmap
from .inspector import Page
from .style import button, flat_button, hint, muted, section

BACKGROUND_NAME = "Background"
BACKGROUND_SEGMENT = "imzDesk_0"  # ImzDesk.BACKGROUND_SEGMENT: the segment of class 0

ERASER_PREVIEW = (0.12, 0.12, 0.14)
log = logging.getLogger(__name__)

TOOL_EFFECTS = {
    "marquee": "Selection",
    "lasso": "Selection",
    "wand": "Magic wand",
    "brush": "Paint",
    "eraser": "Erase",
}
EFFECTS = ["Selection", "Magic wand", "Paint", "Erase", "Islands", "Smoothing", "Scissors"]
PALETTE = [
    "#D62728",
    "#2CA02C",
    "#1F77B4",
    "#FF7F0E",
    "#9467BD",
    "#8C564B",
    "#E377C2",
    "#17BECF",
    "#BCBD22",
    "#7F7F7F",
]


class _MenuFilter(qt.QObject):
    """Replaces the class table's own context menu (Slicer's, with items such as
    "Jump slices" that make no sense here) with ours, and its double-clicks: on a
    colour Slicer opens its terminology dialog (anatomical codes with their
    colours), on a name it edits in place; both go to our dialogs instead."""

    def __init__(self, view, on_menu, on_double_click) -> None:
        qt.QObject.__init__(self, view)
        self.view = view
        self.on_menu = on_menu
        self.on_double_click = on_double_click

    def eventFilter(self, obj, event):
        if event.type() == qt.QEvent.ContextMenu:
            self.on_menu(event.pos(), event.globalPos())
            return True
        if event.type() == qt.QEvent.MouseButtonDblClick:
            return bool(self.on_double_click(event.pos()))
        return False


class LabelsPage(Page):
    """Classes (segments) of the open image and the options of the active tool."""

    def __init__(self, controller) -> None:
        Page.__init__(self, "labels", _("Labels"), "brush", _("Labels (classes and painting)"))
        self.c = controller
        b = self.body

        self.add_button = flat_button("plus", _("Add a class"))
        self.remove_button = flat_button("minus", _("Remove the selected class from this image"))
        self.up_button = flat_button("chevron-up", _("Move the selected class up (Alt+Up)"))
        self.down_button = flat_button("chevron-down", _("Move the selected class down (Alt+Down)"))
        b.addWidget(
            section(
                _("Classes"), self.up_button, self.down_button, self.add_button, self.remove_button
            )
        )
        self.tool = None
        self.locked: set[int] = set()  # ids of the classes whose pixels no tool may change
        self._feedback = _StrokePreview(self)
        self.editor = slicer.qMRMLSegmentEditorWidget()
        self.editor.setMRMLScene(slicer.mrmlScene)
        self.editor.setSegmentationNodeSelectorVisible(False)
        self.editor.setSourceVolumeNodeSelectorVisible(False)
        self.editor.setSwitchToSegmentationsButtonVisible(False)
        self.editor.setShow3DButtonVisible(False)
        self.editor.unorderedEffectsVisible = False
        self.editor.setEffectNameOrder(EFFECTS)
        self.editor.jumpToSelectedSegmentEnabled = False
        self.editor.setMaximumNumberOfUndoStates(30)
        for name in (
            "EffectsGroupBox",
            "UndoRedoGroupBox",
            "AddSegmentButton",
            "RemoveSegmentButton",
            "SliceRotateWarningButton",
            "SpecifyGeometryButton",
            "MaskingGroupBox",
        ):
            w = self.editor.findChild("QWidget", name)
            if w is not None:
                w.visible = False
                w.setMaximumHeight(0) if name in ("EffectsGroupBox", "UndoRedoGroupBox") else None
        table = self.editor.findChild("qMRMLSegmentsTableView", "SegmentsTableView")
        if table is not None:
            for prop in ("layerColumnVisible", "opacityColumnVisible"):
                try:
                    setattr(table, prop, False)
                except AttributeError:
                    pass
            filt = table.findChild("QWidget", "FilterBar")
            if filt is not None:
                filt.visible = False
            try:
                table.headerVisible = False
            except AttributeError:
                view = table.findChild("QTableView")
                if view is not None:
                    view.horizontalHeader().hide()
        self._table_view = None
        self.table = table
        self._flatten_editor_layout()
        self._menu_filter = None
        view = table.findChild("QTableView") if table is not None else None
        if view is not None:
            self._menu_filter = _MenuFilter(view, self._on_table_menu, self._on_table_double_click)
            view.viewport().installEventFilter(self._menu_filter)
            view.editTriggers = qt.QAbstractItemView.NoEditTriggers  # renaming is our dialog
            self._table_view = view
            # the status column holds a lock button per class instead of Slicer's status
            column = table.model().statusColumn
            view.horizontalHeader().setSectionResizeMode(column, qt.QHeaderView.Fixed)
            view.setColumnWidth(column, 28)
            proxy = view.model()
            for signal in (
                "rowsInserted(QModelIndex,int,int)",
                "rowsRemoved(QModelIndex,int,int)",
                "rowsMoved(QModelIndex,int,int,QModelIndex,int)",
                "modelReset()",
                "layoutChanged()",
            ):
                proxy.connect(signal, self.place_locks)
        help_browser = self.editor.findChild("QWidget", "EffectHelpBrowser")
        if help_browser is not None:
            help_browser.visible = False
        # brush options are ours (size slider, class locks); only the wand keeps its own
        self.options_box = self.editor.findChild("QWidget", "OptionsGroupBox")
        self.masking_box = self.editor.findChild("QWidget", "MaskingGroupBox")
        self._shown_options = False
        if table is not None:
            table.toolTip = _(
                "Double-click a name to rename the class, or its colour to change it. "
                "The lock keeps a class's pixels from every tool. "
                "Keys 1–9 pick a class. Background is always there and keeps its name."
            )
        self.editor.enabled = False
        b.addWidget(self.editor)
        opacity_row = qt.QHBoxLayout()
        opacity_row.addWidget(qt.QLabel(_("Opacity")))
        self.opacity_slider = qt.QSlider(qt.Qt.Horizontal)
        self.opacity_slider.setRange(0, 100)
        self.opacity_slider.toolTip = _("Opacity of the labels over the image")
        self.opacity_value = qt.QLabel("")
        self.opacity_value.setMinimumWidth(44)
        opacity_row.addWidget(self.opacity_slider, 1)
        opacity_row.addWidget(self.opacity_value)
        b.addLayout(opacity_row)

        b.addSpacing(10)
        b.addWidget(section(_("Painting")))
        size_row = qt.QHBoxLayout()
        size_row.addWidget(qt.QLabel(_("Brush")))
        self.brush_slider = qt.QSlider(qt.Qt.Horizontal)
        self.brush_slider.setRange(1, 60)
        self.brush_slider.value = 3
        self.brush_value = qt.QLabel("3 px")
        self.brush_value.setMinimumWidth(44)
        size_row.addWidget(self.brush_slider, 1)
        size_row.addWidget(self.brush_value)
        b.addLayout(size_row)
        self.tool_hint = hint("")
        b.addWidget(self.tool_hint)
        self.state_label = muted("")
        b.addWidget(self.state_label)

        b.addSpacing(10)
        b.addWidget(section(_("From the optical image")))
        self.background_button = button(_("Label the slide's background"), "scan")
        self.background_button.toolTip = _(
            "Find the tissue in the registered optical image and give the selected class "
            "to the pixels on bare glass (less than a quarter on tissue). "
            "Locked classes keep their pixels; Ctrl+Z undoes it."
        )
        b.addWidget(self.background_button)
        self.background_hint = hint(
            _("Select the class for the background (e.g. Background) first.")
        )
        b.addWidget(self.background_hint)
        self.finish()
        self.background_button.connect("clicked()", self.c.label_background)

        self.add_button.connect("clicked()", self._on_add)
        self.remove_button.connect("clicked()", self._on_remove)
        self.brush_slider.connect("valueChanged(int)", self._on_brush)
        self.up_button.connect("clicked()", lambda: self.move_class(-1))
        self.down_button.connect("clicked()", lambda: self.move_class(1))
        opacity = setting("LabelOpacity", 50)
        try:
            opacity = int(opacity)
        except (TypeError, ValueError):
            opacity = 50
        self.opacity_slider.value = max(0, min(100, opacity))
        self._on_opacity(self.opacity_slider.value)
        self.opacity_slider.connect("valueChanged(int)", self._on_opacity)

    # -- editor wiring -----------------------------------------------------------------------
    def ensure_editor_node(self) -> None:
        """Give the editor its own parameter node (recreated after a scene close)."""
        node = slicer.mrmlScene.GetSingletonNode("ImzDesk", "vtkMRMLSegmentEditorNode")
        if node is None:
            node = slicer.vtkMRMLSegmentEditorNode()
            node.SetSingletonTag("ImzDesk")
            slicer.mrmlScene.AddNode(node)
        if self.editor.mrmlSegmentEditorNode() is not node:
            self.editor.setMRMLSegmentEditorNode(node)
        self._apply_editing()

    def attach(self, segmentation_node, volume_node) -> None:
        """Edit ``segmentation_node`` on the geometry of ``volume_node``."""
        self.ensure_editor_node()
        self.editor.setSegmentationNode(segmentation_node)
        self.editor.setSourceVolumeNode(volume_node)
        self.editor.enabled = segmentation_node is not None
        seg = segmentation_node.GetSegmentation() if segmentation_node else None
        self.fit_table()
        self.place_locks()
        if seg is not None and seg.GetNumberOfSegments() and not self.editor.currentSegmentID():
            self.editor.setCurrentSegmentID(seg.GetNthSegmentID(0))

    def _hide_editor_parts(self) -> None:
        """Only the wand keeps the editor's own options; masking is done by the class locks."""
        if self.options_box is not None:
            self.options_box.visible = self._shown_options
        if self.masking_box is not None:
            self.masking_box.visible = False

    def _flatten_editor_layout(self) -> None:
        """Drop the editor's indent, margins and trailing stretch, so it lines up with the page."""
        root = self.editor.layout()
        if root is None:
            return
        root.setContentsMargins(0, 0, 0, 0)

        def walk(layout) -> None:
            for i in range(layout.count()):
                item = layout.itemAt(i)
                spacer = item.spacerItem()
                if spacer is not None:
                    spacer.changeSize(0, 0, qt.QSizePolicy.Fixed, qt.QSizePolicy.Fixed)
                elif item.layout() is not None:
                    walk(item.layout())
            layout.invalidate()

        walk(root)

    def fit_table(self) -> None:
        """Size the class list to its rows, now and once the view has updated them."""
        self._fit_table()
        qt.QTimer.singleShot(0, self._fit_table)

    def _fit_table(self) -> None:
        if self.table is None:
            return
        node = self.c.logic.segmentation_node if self.c.logic else None
        n = node.GetSegmentation().GetNumberOfSegments() if node is not None else 0
        view = self.table.findChild("QTableView")
        if view is not None and view.model() is not None and view.model().rowCount() > 0:
            rows = sum(view.rowHeight(i) for i in range(view.model().rowCount()))
            rows = max(rows, view.rowHeight(0) * max(1, n))
        else:
            rows = 24 * max(1, n)
        height = rows + 2 * (view.frameWidth if view is not None else 1)
        if view is not None:
            view.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
            view.setMinimumHeight(0)
            view.setFixedHeight(height)
        self.table.setFixedHeight(height)
        frame = self.table.parent()
        if frame is not None and frame.className() == "ctkExpandableWidget":
            grip = frame.findChild("ctkSizeGrip")
            if grip is not None:
                grip.visible = False
            m = frame.layout().contentsMargins() if frame.layout() is not None else None
            frame.setFixedHeight(height + (m.top() + m.bottom() if m is not None else 0))

    def set_tool(self, tool: str) -> None:
        """Activate the Segment Editor effect for ``tool`` (or none)."""
        effect = TOOL_EFFECTS.get(tool)
        self.tool = tool if effect is not None else None
        if effect is None:
            self.editor.setActiveEffect(None)
            self._shown_options = False
            self._hide_editor_parts()
            self.tool_hint.text = _(
                "Pick Marquee (M), Lasso (L), Wand (W), Brush (B) or Eraser (E) in the tool bar."
            )
            return
        self.ensure_editor_node()
        if effect == "Selection":
            shape = self.c.tool_variants.get(tool)
            current = self.editor.activeEffect()
            if current is not None and current.name == effect:
                current.self().cancel()  # a different shape: drop the one being drawn
            else:
                self.editor.setActiveEffectByName(effect)
            self.editor.activeEffect().setParameter("Shape", shape)
            self.editor.activeEffect().self().logic = self.c.logic
        else:
            self.editor.setActiveEffectByName(effect)
        self._shown_options = tool == "wand"
        self._hide_editor_parts()
        qt.QTimer.singleShot(0, self._hide_editor_parts)  # the editor re-shows them later
        e = self.editor.activeEffect()
        if e is not None and effect in ("Paint", "Erase"):
            e.setParameter("BrushSphere", 0)
            # pixel mode paints single voxels whatever the size (and Erase ignores it);
            # a round brush covers the MSI pixels whose centres fall inside it
            e.setParameter("BrushPixelMode", 0)
            if effect == "Erase":
                e.setParameter("EraseAllSegments", 1)  # clear whatever class is there
            self._on_brush(self.brush_slider.value)
            self._feedback.install()
        self._apply_editing()
        self.tool_hint.text = self._hint(tool)
        for w in (self.brush_slider, self.brush_value):
            w.enabled = tool in ("brush", "eraser")

    def _hint(self, tool: str) -> str:
        shift = _("Shift at the start removes them from it instead.")
        if tool == "marquee":
            return (
                _(
                    "Drag across the pixels to give them the selected class; Ctrl keeps the shape "
                    "square or round."
                )
                + " "
                + shift
            )
        if tool == "lasso":
            return (
                {
                    "freehand": _("Drag around the pixels to give them the selected class."),
                    "polygon": _(
                        "Click the corners around the pixels to give them the selected class; "
                        "double-click, Enter or a click on the first corner closes the outline. "
                        "Backspace removes the last corner."
                    ),
                    "magnetic": _(
                        "Click on an edge of the image and move along it: the outline snaps to "
                        "edges and fastens itself (click to fasten it by hand). Double-click, Enter "
                        "or a click on the first point closes it; Backspace removes the last point."
                    ),
                }[self.c.tool_variants.get("lasso", "freehand")]
                + " "
                + shift
            )
        return {
            "brush": _("Drag over the image to paint the selected class. [ and ] change the size."),
            "eraser": _("Drag over the image to clear labels. [ and ] change the size."),
            "wand": _(
                "Click a pixel to add similar pixels to the selected class; "
                "Shift-click removes them."
            ),
        }[tool]

    def _on_brush(self, value: int) -> None:
        self.brush_value.text = f"{value} px"
        e = self.editor.activeEffect()
        logic = self.c.logic
        if e is None or e.name not in ("Paint", "Erase") or logic is None or logic.image is None:
            return
        # the diameter is in MSI pixels (along the finer axis when they are not square)
        pixel = min(logic.spacing_mm(logic.image.mpp))
        e.setParameter("BrushDiameterIsRelative", 0)
        for name in ("BrushMinimumAbsoluteDiameter", "BrushAbsoluteMinimumDiameter"):
            e.setParameter(name, float(pixel * 0.5))
        for name in ("BrushMaximumAbsoluteDiameter", "BrushAbsoluteMaximumDiameter"):
            e.setParameter(name, float(pixel * 200))
        e.setParameter("BrushAbsoluteDiameter", float(value * pixel))

    def current_class(self) -> str | None:
        """Name of the selected class, or ``None``."""
        node = self.editor.segmentationNode()
        sid = self.editor.currentSegmentID()
        if node is None or not sid:
            return None
        segment = node.GetSegmentation().GetSegment(sid)
        return segment.GetName() if segment is not None else None

    def label_selected(self, mask, remove: bool = False) -> bool:
        """Give the selected class to the pixels of ``mask`` (``(h, w)`` bool), or take
        it from them, as the wand does: undoable, and locked classes keep their pixels."""
        import vtk

        effect = self.editor.effectByName(TOOL_EFFECTS["wand"])
        volume = self.editor.sourceVolumeNode()
        if effect is None or volume is None or not self.editor.currentSegmentID():
            return False
        self.ensure_editor_node()
        source = slicer.vtkOrientedImageData()
        source.SetExtent(volume.GetImageData().GetExtent())
        m = vtk.vtkMatrix4x4()
        volume.GetIJKToRASMatrix(m)
        source.SetImageToWorldMatrix(m)
        effect.self().apply(source, mask, remove)
        return True

    def _selection(self):
        """The marquee/lasso effect while it is active, else ``None``."""
        e = self.editor.activeEffect()
        return e.self() if e is not None and e.name == TOOL_EFFECTS["lasso"] else None

    def cancel_shape(self) -> bool:
        """Drop the marquee or lasso shape being drawn; ``False`` if there is none."""
        e = self._selection()
        return e is not None and e.cancel()

    def finish_shape(self) -> bool:
        """Close the lasso being drawn and label its pixels; ``False`` if there is none."""
        e = self._selection()
        return e is not None and e.finish()

    def undo_shape_point(self) -> bool:
        """Remove the last corner of the lasso being drawn; ``False`` if there is none."""
        e = self._selection()
        return e is not None and e.drawing() and (e.undo_point() or True)

    def undo(self) -> None:
        """Undo the last label edit (the editor's own, hidden, button does it reliably).

        Undo and redo may change locked classes: they take back what was done.
        """
        self.c.reverting_labels(lambda: self._click("UndoButton"))

    def redo(self) -> None:
        self.c.reverting_labels(lambda: self._click("RedoButton"))

    def _click(self, name: str) -> None:
        button = self.editor.findChild("QAbstractButton", name)
        if button is not None and button.enabled:
            button.click()

    def change_brush(self, delta: int) -> None:
        self.brush_slider.value = max(1, min(60, self.brush_slider.value + delta))

    def _apply_editing(self) -> None:
        """The tools may paint anywhere, taking pixels from other classes; the
        workbench then gives locked classes their pixels back (see :meth:`set_locked`)."""
        node = self.editor.mrmlSegmentEditorNode()
        if node is None:
            return
        node.SetOverwriteMode(slicer.vtkMRMLSegmentEditorNode.OverwriteAllSegments)
        node.SetMaskMode(slicer.vtkMRMLSegmentationNode.EditAllowedEverywhere)

    # -- class locks -------------------------------------------------------------------------
    def _class_id(self, sid: str) -> int | None:
        logic = self.c.logic
        if logic is None or logic.segmentation_node is None:
            return None
        return dict(logic.segment_class_ids()).get(sid)

    def is_locked(self, sid: str) -> bool:
        """Whether the class of segment ``sid`` is locked."""
        return self._class_id(sid) in self.locked

    def set_locked(self, sid: str, on: bool) -> None:
        """Lock (or unlock) the class of segment ``sid``.

        A locked class keeps its pixels: no tool can give them another class or
        clear them, though it may still gain unlabeled pixels and those of
        classes that are not locked. Locks hold for the session, across images.
        """
        cid = self._class_id(sid)
        if cid is None or (cid in self.locked) == on:
            return
        (self.locked.add if on else self.locked.discard)(cid)
        self.place_locks()
        self.c.locks_changed()
        segment = self._segment(sid)
        if segment is not None:
            text = _("{name} is locked") if on else _("{name} is unlocked")
            slicer.util.showStatusMessage(text.format(name=segment.GetName()), 2000)

    def place_locks(self, *_args) -> None:
        """Put a lock button on every row of the class table (again once rows changed)."""
        self._place_locks()
        qt.QTimer.singleShot(0, self._place_locks)  # the view lays out new rows later

    def _place_locks(self) -> None:
        view, table = self._table_view, self.table
        logic = self.c.logic
        if view is None or view.model() is None or logic is None:
            return
        if logic.segmentation_node is None:
            return
        ids = dict(logic.segment_class_ids())
        proxy, column = view.model(), table.model().statusColumn
        for row in range(proxy.rowCount()):
            sid = table.segmentIDForRow(row)
            index = proxy.index(row, column)
            lock = view.indexWidget(index)
            if lock is None or lock.property("segment") != sid:
                lock = self._lock_button(sid)
                view.setIndexWidget(index, lock)
            on = ids.get(sid) in self.locked
            lock.blockSignals(True)
            lock.checked = on
            lock.blockSignals(False)
            lock.toolTip = (
                _("Locked: no tool changes this class's pixels. Click to unlock.")
                if on
                else _("Lock this class, so no tool changes its pixels")
            )

    def _lock_button(self, sid: str):
        lock = qt.QToolButton()
        lock.setProperty("segment", sid)
        lock.checkable = True
        lock.autoRaise = True
        lock.focusPolicy = qt.Qt.NoFocus
        pal = qt.QApplication.palette()
        faint = pal.color(qt.QPalette.Disabled, qt.QPalette.WindowText).name()
        strong = pal.color(qt.QPalette.WindowText).name()
        ic = qt.QIcon()
        ic.addPixmap(pixmap("lock-open", 14, faint), qt.QIcon.Normal, qt.QIcon.Off)
        ic.addPixmap(pixmap("lock", 14, strong), qt.QIcon.Normal, qt.QIcon.On)
        lock.setIcon(ic)
        lock.setIconSize(qt.QSize(14, 14))
        lock.connect("toggled(bool)", lambda on, sid=sid: self.set_locked(sid, on))
        return lock

    def stroke_color(self) -> tuple[float, float, float]:
        """Colour of the stroke preview: the selected class, or dark for the eraser."""
        if self.tool == "eraser":
            return ERASER_PREVIEW
        node = self.c.logic.segmentation_node if self.c.logic else None
        sid = self.editor.currentSegmentID()
        segment = node.GetSegmentation().GetSegment(sid) if node is not None and sid else None
        return tuple(segment.GetColor()) if segment is not None else (1.0, 1.0, 0.2)

    def select_class(self, index: int) -> None:
        """Select the ``index``-th class (0-based)."""
        node = self.c.logic.segmentation_node if self.c.logic else None
        if node is None:
            return
        seg = node.GetSegmentation()
        if 0 <= index < seg.GetNumberOfSegments():
            self.editor.setCurrentSegmentID(seg.GetNthSegmentID(index))
            name = seg.GetNthSegment(index).GetName()
            slicer.util.showStatusMessage(_("Class: {name}").format(name=name), 1500)

    # -- classes -----------------------------------------------------------------------------
    def move_class(self, delta: int) -> None:
        """Move the selected class up (``-1``) or down (``1``)."""
        logic = self.c.logic
        sid = self.editor.currentSegmentID()
        if logic is None or not sid:
            return
        if logic.move_class(sid, delta):
            if self.table is not None:
                # the table does not redraw moved rows' swatches: rebuild it
                self.table.setSegmentationNode(None)
                self.table.setSegmentationNode(logic.segmentation_node)
            self.editor.setCurrentSegmentID(sid)
            if self.table is not None:
                self.table.setSelectedSegmentIDs([sid])
            self.fit_table()
            self.c.labels_modified()

    def _on_opacity(self, value: int) -> None:
        self.opacity_value.text = f"{value} %"
        set_setting("LabelOpacity", value)
        if self.c.logic is not None:
            self.c.logic.set_label_opacity(value / 100)

    def _on_add(self) -> None:
        node = self.c.logic.segmentation_node if self.c.logic else None
        if node is None:
            return
        name = ask_text(_("New class"), _("Name:"), "")
        if not name or not name.strip() or self._name_taken(name):
            return
        seg = node.GetSegmentation()
        from ImzDesk import hex_to_rgb

        color = PALETTE[seg.GetNumberOfSegments() % len(PALETTE)]
        sid = seg.AddEmptySegment("", name.strip(), hex_to_rgb(color))
        self.editor.setCurrentSegmentID(sid)
        self.fit_table()
        self.c.labels_modified()

    def _on_table_double_click(self, pos) -> bool:
        """Rename or recolour the class double-clicked in the table."""
        view = self._table_view
        index = view.indexAt(pos)
        model = self.table.model() if self.table is not None else None
        if not index.isValid() or model is None:
            return False
        column = index.column()
        if column not in (model.colorColumn, model.nameColumn):
            return False
        view.selectRow(index.row())
        sid = self.editor.currentSegmentID()
        if sid:
            (self._recolor if column == model.colorColumn else self._rename)(sid)
        return True

    def _on_table_menu(self, pos, global_pos) -> None:
        from .icons import icon

        node = self.c.logic.segmentation_node if self.c.logic else None
        view = self._table_view
        index = view.indexAt(pos)
        if node is None or not index.isValid():
            return
        view.selectRow(index.row())
        sid = self.editor.currentSegmentID()
        if not sid:
            return
        seg = node.GetSegmentation()
        n, i = seg.GetNumberOfSegments(), seg.GetSegmentIndex(sid)
        background = sid == BACKGROUND_SEGMENT
        locked = self.is_locked(sid)
        menu = qt.QMenu(view)
        menu.addAction(
            icon("lock-open" if locked else "lock"),
            _("Unlock") if locked else _("Lock"),
            lambda: self.set_locked(sid, not locked),
        )
        menu.addSeparator()
        rename = menu.addAction(icon("pencil"), _("Rename…"), lambda: self._rename(sid))
        rename.enabled = not background
        menu.addAction(icon("palette"), _("Change colour…"), lambda: self._recolor(sid))
        menu.addSeparator()
        up = menu.addAction(icon("chevron-up"), _("Move up"), lambda: self.move_class(-1))
        up.enabled = i > 1 and not background  # Background stays first
        down = menu.addAction(icon("chevron-down"), _("Move down"), lambda: self.move_class(1))
        down.enabled = i < n - 1 and not background
        menu.addSeparator()
        menu.addAction(icon("eye"), _("Show only this class"), lambda: self._show_only(sid))
        menu.addAction(_("Show all classes"), lambda: self._show_only(None))
        menu.addSeparator()
        clear = menu.addAction(icon("eraser"), _("Clear its labels"), lambda: self._clear(sid))
        clear.enabled = not locked
        remove = menu.addAction(icon("trash-2"), _("Remove from this image"), self._on_remove)
        remove.enabled = not background and not locked
        menu.exec_(global_pos)

    def _segment(self, sid: str):
        node = self.c.logic.segmentation_node if self.c.logic else None
        return node.GetSegmentation().GetSegment(sid) if node is not None else None

    def _name_taken(self, name: str, sid: str | None = None) -> bool:
        """Whether ``name`` is Background's or another class's (case aside); says so."""
        node = self.c.logic.segmentation_node if self.c.logic else None
        seg = node.GetSegmentation() if node is not None else None
        key = name.strip().casefold()
        others = {
            seg.GetNthSegment(i).GetName().strip().casefold()
            for i in range(seg.GetNumberOfSegments() if seg is not None else 0)
            if seg.GetNthSegmentID(i) != sid
        }
        if key == BACKGROUND_NAME.casefold():
            slicer.util.errorDisplay(_("Background is a class of its own already."))
            return True
        if key in others:
            slicer.util.errorDisplay(_("A class with this name exists already."))
            return True
        return False

    def _rename(self, sid: str) -> None:
        segment = self._segment(sid)
        if segment is None:
            return
        if sid == BACKGROUND_SEGMENT:
            slicer.util.showStatusMessage(_("Background keeps its name."), 3000)
            return
        name = ask_text(_("Rename class"), _("Name:"), segment.GetName())
        if not name or not name.strip() or name.strip() == segment.GetName():
            return
        if self._name_taken(name, sid):
            return
        segment.SetName(name.strip())
        self.c.labels_modified()

    def _recolor(self, sid: str) -> None:
        segment = self._segment(sid)
        if segment is None:
            return
        r, g, b = segment.GetColor()
        color = qt.QColorDialog.getColor(qt.QColor.fromRgbF(r, g, b), self, _("Class colour"))
        if color.isValid():
            segment.SetColor(color.redF(), color.greenF(), color.blueF())
            self.c.labels_modified()

    def _show_only(self, sid: str | None) -> None:
        node = self.c.logic.segmentation_node if self.c.logic else None
        if node is None or node.GetDisplayNode() is None:
            return
        display, seg = node.GetDisplayNode(), node.GetSegmentation()
        for k in range(seg.GetNumberOfSegments()):
            other = seg.GetNthSegmentID(k)
            display.SetSegmentVisibility(other, sid is None or other == sid)

    def _refuse_locked(self, sid: str) -> bool:
        """Say so and return ``True`` if the class of ``sid`` is locked."""
        if not self.is_locked(sid):
            return False
        name = self._segment(sid).GetName()
        slicer.util.errorDisplay(_("{name} is locked. Unlock it first.").format(name=name))
        return True

    def _clear(self, sid: str) -> None:
        segment = self._segment(sid)
        if segment is None or self._refuse_locked(sid):
            return
        if not slicer.util.confirmOkCancelDisplay(
            _("Clear every {name} label on this image?").format(name=segment.GetName())
        ):
            return
        import numpy as np

        logic = self.c.logic
        self.editor.saveStateForUndo()
        empty = np.zeros((1, *logic.image.shape), np.uint8)
        slicer.util.updateSegmentBinaryLabelmapFromArray(
            empty, logic.segmentation_node, sid, logic.volume_node
        )
        self.c.labels_modified()

    def _on_remove(self) -> None:
        node = self.c.logic.segmentation_node if self.c.logic else None
        sid = self.editor.currentSegmentID()
        if node is None or not sid:
            return
        if sid == BACKGROUND_SEGMENT:
            slicer.util.errorDisplay(
                _(
                    "Background is always a class. To unlabel its pixels, right-click it and "
                    "choose Clear its labels."
                )
            )
            return
        if self._refuse_locked(sid):
            return
        seg = node.GetSegmentation()
        name = seg.GetSegment(sid).GetName()
        if not slicer.util.confirmOkCancelDisplay(
            _("Remove the class {name} and its labels from this image?").format(name=name)
        ):
            return
        seg.RemoveSegment(sid)
        self.fit_table()
        self.c.labels_modified()


class _StrokePreview:
    """Shows the brush stroke being painted as filled discs in the class colour.

    Slicer's Paint effect previews a stroke as one pale outline circle per brush
    stamp until the mouse is released. Its feedback actor is found in each slice
    view and its circles are turned into polygons, so they are drawn filled and
    without outlines, in the colour of the selected class (dark for the eraser).
    """

    FEEDBACK_COLOR = (0.7, 0.7, 0.0)  # how the effect creates its feedback actor

    def __init__(self, page) -> None:
        self.page = page
        self.observed = {}  # interactor address -> (interactor, tags)
        self.styled = set()  # actor addresses already restyled
        self.pipelines = []  # filters inserted, kept alive with their callbacks

    def install(self) -> None:
        """Observe the slice views (once each) so new feedback actors get restyled."""
        import vtk

        lm = slicer.app.layoutManager()
        if lm is None:
            return
        for name in lm.sliceViewNames():
            view = lm.sliceWidget(name).sliceView()
            iren = view.interactor()
            key = iren.GetAddressAsString("vtkObject")
            if key in self.observed:
                continue
            # a high priority runs before the effect, which consumes button presses
            tags = [
                iren.AddObserver(event, lambda *a, v=view: self._update(v), 10.0)
                for event in (vtk.vtkCommand.MouseMoveEvent, vtk.vtkCommand.LeftButtonPressEvent)
            ]
            self.observed[key] = (iren, tags)

    def _update(self, view) -> None:
        if self.page.tool not in ("brush", "eraser"):
            return
        try:
            for actor in self._feedback_actors(view):
                actor.GetProperty().SetColor(*self.page.stroke_color())
        except Exception:  # never let a cosmetic hook break painting
            log.debug("could not style the stroke preview", exc_info=True)

    def _feedback_actors(self, view):
        import vtk

        renderers = view.renderWindow().GetRenderers()
        renderers.InitTraversal()
        for _r in range(renderers.GetNumberOfItems()):
            actors = renderers.GetNextItem().GetActors2D()
            actors.InitTraversal()
            for _a in range(actors.GetNumberOfItems()):
                actor = actors.GetNextActor2D()
                key = actor.GetAddressAsString("vtkObject")
                if key in self.styled:
                    yield actor
                    continue
                mapper = actor.GetMapper()
                prop = actor.GetProperty()
                if not isinstance(mapper, vtk.vtkPolyDataMapper2D):
                    continue
                color = prop.GetColor()
                if any(abs(c - f) > 1e-6 for c, f in zip(color, self.FEEDBACK_COLOR, strict=True)):
                    continue
                source = mapper.GetInputConnection(0, 0)
                if source is None:
                    continue
                # join the cut segments into one closed loop per stamp, then draw
                # every loop as its own polygon (overlapping loops cannot be
                # triangulated together)
                strip = vtk.vtkStripper()
                strip.SetInputConnection(source)
                fill = vtk.vtkProgrammableFilter()
                fill.SetInputConnection(strip.GetOutputPort())
                fill.SetExecuteMethod(lambda f=fill: _loops_to_polygons(f))
                mapper.SetInputConnection(fill.GetOutputPort())
                self.pipelines.append((strip, fill))
                prop.SetOpacity(1.0)
                self.styled.add(key)
                yield actor


def _loops_to_polygons(fill) -> None:
    """Execute method of a programmable filter: polylines in, polygons out."""
    src = fill.GetPolyDataInput()
    out = fill.GetPolyDataOutput()
    out.SetPoints(src.GetPoints())
    out.SetPolys(src.GetLines())
