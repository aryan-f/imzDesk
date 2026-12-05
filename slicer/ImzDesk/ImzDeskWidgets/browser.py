"""The image browser: the workspace's images as a compact folder tree."""

from __future__ import annotations

import os

import qt
from slicer.i18n import tr as _

from .common import copy_text, reveal_path
from .icons import icon, pixmap
from .style import ACCENT, flat_button, muted

ROLE_INDEX = qt.Qt.UserRole
ROLE_FOLDER = qt.Qt.UserRole + 1


class ImageBrowser(qt.QWidget):
    """Folder tree of the workspace's images with a filter box.

    Parameters
    ----------
    controller : ImzDeskWidget
        Provides ``entries``, ``open_entry(entry)`` and ``choose_workspace()``.
    """

    def __init__(self, controller) -> None:
        qt.QWidget.__init__(self)
        self.objectName = "ImzDeskPanel"
        self.controller = controller
        self.entries = []
        self.root = None
        self.items: dict[str, qt.QTreeWidgetItem] = {}
        self.current_id: str | None = None
        self._status_icons = {
            "labels": qt.QIcon(pixmap("tag", 14, "#2F9E44")),
            "optical": qt.QIcon(pixmap("microscope", 14, "#7048E8")),
            "registered": qt.QIcon(pixmap("link", 14, "#0C8599")),
        }

        lay = qt.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        header = qt.QWidget()
        header.objectName = "BrowserHeader"
        h = qt.QVBoxLayout(header)
        h.setContentsMargins(10, 8, 6, 6)
        h.setSpacing(6)
        top = qt.QHBoxLayout()
        top.setSpacing(2)
        self.name_label = qt.QLabel(_("No workspace"))
        self.name_label.objectName = "WorkspaceName"
        top.addWidget(self.name_label, 1)
        self.open_button = flat_button("folder-open", _("Open a workspace folder… (Ctrl+O)"))
        self.rescan_button = flat_button("refresh-cw", _("Rescan the workspace"))
        top.addWidget(self.open_button)
        top.addWidget(self.rescan_button)
        h.addLayout(top)
        self.path_label = muted("", wrap=False)
        self.path_label.textInteractionFlags = qt.Qt.TextSelectableByMouse
        h.addWidget(self.path_label)
        self.filter_edit = qt.QLineEdit()
        self.filter_edit.placeholderText = _("Filter images…")
        self.filter_edit.clearButtonEnabled = True
        self.filter_edit.addAction(icon("search"), qt.QLineEdit.LeadingPosition)
        h.addWidget(self.filter_edit)
        lay.addWidget(header)

        self.tree = qt.QTreeWidget()
        self.tree.objectName = "ImageTree"
        self.tree.headerHidden = True
        self.tree.columnCount = 3
        self.tree.rootIsDecorated = True
        self.tree.indentation = 14
        self.tree.uniformRowHeights = True
        self.tree.iconSize = qt.QSize(14, 14)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, qt.QHeaderView.Stretch)
        self.tree.header().setSectionResizeMode(1, qt.QHeaderView.ResizeToContents)
        self.tree.header().setSectionResizeMode(2, qt.QHeaderView.ResizeToContents)
        self.tree.setFocusPolicy(qt.Qt.StrongFocus)
        self.tree.setContextMenuPolicy(qt.Qt.CustomContextMenu)
        lay.addWidget(self.tree, 1)

        self.empty = qt.QWidget()
        e = qt.QVBoxLayout(self.empty)
        e.setContentsMargins(16, 24, 16, 24)
        e.addWidget(muted(_("Pick a folder with imzML images. It is searched recursively.")))
        self.empty_button = qt.QPushButton(_("Open workspace…"))
        self.empty_button.setIcon(icon("folder-open"))
        e.addWidget(self.empty_button)
        e.addStretch(1)
        lay.addWidget(self.empty, 1)

        self.footer = muted("", wrap=False)
        self.footer.setContentsMargins(10, 4, 10, 6)
        lay.addWidget(self.footer)

        self.open_button.connect("clicked()", controller.choose_workspace)
        self.empty_button.connect("clicked()", controller.choose_workspace)
        self.rescan_button.connect("clicked()", controller.refresh_workspace)
        self.filter_edit.connect("textChanged(QString)", self.apply_filter)
        self.tree.connect("itemClicked(QTreeWidgetItem*,int)", self._on_item)
        self.tree.connect("itemActivated(QTreeWidgetItem*,int)", self._on_item)
        self.tree.connect("customContextMenuRequested(QPoint)", self._on_context_menu)
        self.set_entries(None, [])

    # -- content -----------------------------------------------------------------------------
    def set_entries(self, root, entries) -> None:
        """Show ``entries`` (workspace image entries) of the workspace at ``root``."""
        self.entries = list(entries)
        self.root = root
        has_ws = root is not None
        self.name_label.text = (
            os.path.basename(str(root).rstrip("/\\")) if has_ws else _("No workspace")
        )
        self.path_label.text = str(root) if has_ws else ""
        self.path_label.toolTip = str(root) if has_ws else ""
        self.tree.visible = has_ws
        self.filter_edit.visible = has_ws
        self.rescan_button.enabled = has_ws
        self.empty.visible = not has_ws
        self.tree.clear()
        self.items = {}
        folders: dict[str, qt.QTreeWidgetItem] = {}
        folder_icon = icon("folder")

        def folder_item(path: str):
            if path == "":
                return self.tree.invisibleRootItem()
            if path not in folders:
                parent_path, _sep, name = path.rpartition("/")
                parent = folder_item(parent_path)
                item = qt.QTreeWidgetItem(parent, [name, "", ""])
                item.setIcon(0, folder_icon)
                item.setData(0, ROLE_FOLDER, path)
                item.setFlags(qt.Qt.ItemIsEnabled)
                folders[path] = item
            return folders[path]

        image_icon = icon("image")
        for i, entry in enumerate(self.entries):
            parent = folder_item(entry.folder)
            item = qt.QTreeWidgetItem(parent, [entry.name, "", ""])
            item.setIcon(0, image_icon)
            item.setData(0, ROLE_INDEX, i)
            item.setToolTip(0, entry.id)
            self.items[entry.id] = item
            self.mark(entry)
        for item in folders.values():
            n = self._count(item)
            item.setText(2, str(n))
            item.setForeground(2, qt.QBrush(qt.QColor(128, 128, 128)))
            item.setTextAlignment(2, qt.Qt.AlignRight | qt.Qt.AlignVCenter)
        self.tree.expandAll()
        n = len(self.entries)
        self.footer.text = (
            (_("{n} images").format(n=n) if n != 1 else _("1 image")) if has_ws else ""
        )
        self.apply_filter(self.filter_edit.text)
        self.set_current(self.current_id)

    @staticmethod
    def _count(item) -> int:
        n = 0
        for c in range(item.childCount()):
            child = item.child(c)
            n += 1 if child.data(0, ROLE_INDEX) is not None else ImageBrowser._count(child)
        return n

    def mark(self, entry) -> None:
        """Refresh the status icons of one image: optical image (registered or not) and labels."""
        item = self.items.get(entry.id)
        if item is None:
            return
        if entry.has_sidecar("optical.yaml"):
            registered = entry.has_sidecar("registration.npy")
            item.setIcon(1, self._status_icons["registered" if registered else "optical"])
            item.setToolTip(
                1,
                _("Optical image, registered")
                if registered
                else _("Optical image, not registered"),
            )
        else:
            item.setIcon(1, qt.QIcon())
            item.setToolTip(1, "")
        if entry.has_sidecar("labels.npy"):
            item.setIcon(2, self._status_icons["labels"])
            item.setToolTip(2, _("Labeled"))
        else:
            item.setIcon(2, qt.QIcon())
            item.setToolTip(2, "")

    def set_current(self, entry_id: str | None) -> None:
        """Highlight the open image."""
        font = self.tree.font
        if self.current_id and self.current_id in self.items:
            item = self.items[self.current_id]
            f = qt.QFont(font)
            f.setBold(False)
            item.setFont(0, f)
            item.setForeground(0, qt.QBrush(self.tree.palette.color(qt.QPalette.Text)))
        self.current_id = entry_id
        if entry_id and entry_id in self.items:
            item = self.items[entry_id]
            f = qt.QFont(font)
            f.setBold(True)
            item.setFont(0, f)
            item.setForeground(0, qt.QBrush(qt.QColor(ACCENT)))
            self.tree.blockSignals(True)
            self.tree.setCurrentItem(item)
            self.tree.blockSignals(False)
            self.tree.scrollToItem(item)

    def visible_entries(self) -> list:
        """Entries shown with the current filter, in tree order."""
        out = []

        def visit(item):
            for c in range(item.childCount()):
                child = item.child(c)
                if child.isHidden():
                    continue
                idx = child.data(0, ROLE_INDEX)
                if idx is not None:
                    out.append(self.entries[int(idx)])
                else:
                    visit(child)

        visit(self.tree.invisibleRootItem())
        return out

    # -- events ------------------------------------------------------------------------------
    def apply_filter(self, text: str) -> None:
        text = text.strip().lower()

        def visit(item) -> bool:
            idx = item.data(0, ROLE_INDEX)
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

    def _on_item(self, item, column) -> None:
        idx = item.data(0, ROLE_INDEX)
        if idx is None:
            item.setExpanded(not item.isExpanded())
            return
        entry = self.entries[int(idx)]
        if entry.id != self.current_id:
            self.controller.open_entry(entry)

    # -- context menu ------------------------------------------------------------------------
    def _on_context_menu(self, pos) -> None:
        from pathlib import Path

        item = self.tree.itemAt(pos)
        if item is None or self.root is None:
            return
        menu = qt.QMenu(self.tree)
        idx = item.data(0, ROLE_INDEX)
        if idx is not None:
            entry = self.entries[int(idx)]
            path = Path(entry.path)
            menu.addAction(icon("image"), _("Open"), lambda: self.controller.open_entry(entry))
            menu.addSeparator()
            menu.addAction(icon("copy"), _("Copy path"), lambda: copy_text(str(path)))
            menu.addAction(_("Copy relative path"), lambda: copy_text(entry.id))
            menu.addAction(_("Copy name"), lambda: copy_text(entry.name))
            menu.addSeparator()
            menu.addAction(icon("folder-open"), _("Show in folder"), lambda: reveal_path(path))
        else:
            folder = Path(self.root) / (item.data(0, ROLE_FOLDER) or "")
            menu.addAction(icon("copy"), _("Copy path"), lambda: copy_text(str(folder)))
            menu.addAction(icon("folder-open"), _("Open folder"), lambda: reveal_path(folder))
            menu.addSeparator()
            menu.addAction(_("Expand all"), self.tree.expandAll)
            menu.addAction(_("Collapse all"), self.tree.collapseAll)
        menu.exec_(self.tree.viewport().mapToGlobal(pos))
