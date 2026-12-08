"""The imzDesk window: while the module is open it takes over Slicer's main
window with its own tool bar, an image browser on the left, the inspector on
the right and a status bar that follows the cursor. Leaving the module brings
Slicer's interface back."""

from __future__ import annotations

import qt
from slicer.i18n import tr as _

import slicer

from .foundation import ask_hf_token
from .icons import icon
from .style import ACCENT, DANGER, SUCCESS, stylesheet

TOOLS = [
    (
        "navigate",
        _("Navigate"),
        "hand",
        "V",
        _("Drag to pan, scroll to zoom"),
    ),
    (
        "probe",
        _("Probe spectra"),
        "crosshair",
        "P",
        _(
            "Click a pixel or paint a region to plot its spectrum; Shift adds another probe, "
            "Ctrl adds to the selected one"
        ),
    ),
    (
        "crop",
        _("Crop"),
        "crop",
        "C",
        _("Drag the box to the region to keep; Enter applies, Esc cancels"),
    ),
    ("marquee", _("Marquee"), "square-dashed", "M", ""),
    ("lasso", _("Lasso"), "lasso", "L", ""),
    ("wand", _("Magic wand"), "wand-sparkles", "W", _("Select similar pixels with one click")),
    ("brush", _("Brush"), "brush", "B", _("Paint the selected class")),
    ("eraser", _("Eraser"), "eraser", "E", _("Clear labels")),
    ("landmark", _("Landmarks"), "map-pin", "K", _("Place registration landmark pairs")),
]
# tools with several variants, picked from a menu on their button (press and hold, or
# right-click), as in Photoshop; Shift and the tool's key cycles through them
TOOL_VARIANTS = {
    "marquee": [
        (
            "rectangle",
            _("Rectangular marquee"),
            "square-dashed",
            _("Drag across pixels to label a rectangle; Ctrl keeps it square"),
        ),
        (
            "ellipse",
            _("Elliptical marquee"),
            "circle-dashed",
            _("Drag across pixels to label an ellipse; Ctrl keeps it round"),
        ),
    ],
    "lasso": [
        ("freehand", _("Lasso"), "lasso", _("Drag around the pixels to label")),
        (
            "polygon",
            _("Polygonal lasso"),
            "pentagon",
            _("Click the corners; double-click or Enter closes the outline"),
        ),
        (
            "magnetic",
            _("Magnetic lasso"),
            "magnet",
            _("Click an edge and follow it; the outline snaps to the image's edges"),
        ),
    ],
}
LAYOUTS = [
    ("msi", _("MSI"), "square", _("The MSI alone")),
    ("split", _("Split"), "columns-2", _("The MSI and the optical image side by side")),
    ("overlay", _("Overlay"), "layers-2", _("The optical image over the MSI")),
]


SIDEBAR_KEYS = {"left": "ImageListVisible", "right": "SidePanelVisible"}


def _setting_bool(key: str, default: bool) -> bool:
    from .common import setting

    value = setting(key, None)
    return default if value is None else str(value).lower() in ("true", "1")


class MainToolBar(qt.QToolBar):
    """Modes, image navigation, layouts, tools and the save state."""

    def __init__(self, controller) -> None:
        qt.QToolBar.__init__(self, _("imzDesk"))
        self.objectName = "ImzDeskToolBar"
        self.c = controller
        self.movable = False
        self.floatable = False
        self.iconSize = qt.QSize(18, 18)
        self.toolButtonStyle = qt.Qt.ToolButtonIconOnly
        self.image_actions: list[qt.QAction] = []

        self.left_action = self._action(
            "panel-left", _("Image list (Ctrl+B)"), lambda: self.c.shell.toggle_sidebar("left")
        )
        self.left_action.checkable = True
        self.left_action.setShortcut(qt.QKeySequence("Ctrl+B"))
        self.left_action.shortcutContext = qt.Qt.WindowShortcut
        brand = qt.QLabel("imzDesk")
        brand.objectName = "Brand"
        self.addWidget(brand)

        self.mode_group = qt.QButtonGroup(self)
        self.mode_buttons = {}
        for key, label, icon_name, tip in (
            ("images", _("Images"), "layers", _("Inspect, register and annotate images")),
            ("modeling", _("Modeling"), "chart-scatter", _("Train and evaluate classifiers")),
        ):
            b = qt.QToolButton()
            b.objectName = "ModeButton"
            b.text = label
            b.setIcon(icon(icon_name, active=ACCENT))
            b.iconSize = qt.QSize(16, 16)
            b.toolButtonStyle = qt.Qt.ToolButtonTextBesideIcon
            b.checkable = True
            b.toolTip = tip
            self.mode_group.addButton(b)
            self.addWidget(b)
            self.mode_buttons[key] = b
            b.connect("clicked()", lambda key=key: self.c.set_mode(key))
        self.addSeparator()

        self.prev_action = self._action(
            "chevron-left", _("Previous image (←)"), self.c.previous_image
        )
        self.next_action = self._action("chevron-right", _("Next image (→)"), self.c.next_image)
        self.title = qt.QLabel(_("No image"))
        self.title.objectName = "ImageTitle"
        self.folder = qt.QLabel("")
        self.folder.objectName = "ImageFolder"
        self.image_actions += [
            self.prev_action,
            self.next_action,
            self.addWidget(self.title),
            self.addWidget(self.folder),
        ]
        spacer = qt.QWidget()
        spacer.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Preferred)
        self.image_actions.append(self.addWidget(spacer))

        self.layout_group = qt.QActionGroup(self)
        self.layout_actions = {}
        for key, label, icon_name, tip in LAYOUTS:
            a = self._action(
                icon_name, f"{label} — {tip}", lambda key=key: self.c.set_layout_mode(key)
            )
            a.checkable = True
            self.layout_group.addAction(a)
            self.layout_actions[key] = a
        self.opacity = qt.QSlider(qt.Qt.Horizontal)
        self.opacity.setRange(0, 100)
        self.opacity.value = 50
        self.opacity.setFixedWidth(90)
        self.opacity.toolTip = _("Opacity of the optical image")
        self.opacity_action = self.addWidget(self.opacity)
        self.link_action = self._action("link", _("Pan and zoom both views together"), None)
        self.link_action.checkable = True
        self.link_action.connect("toggled(bool)", self.c.set_linked)
        self.image_actions.append(self.addSeparator())

        self.tool_group = qt.QActionGroup(self)
        self.tool_actions = {}
        self.variant_buttons = {}
        for key, label, icon_name, keyseq, tip in TOOLS:
            if key in TOOL_VARIANTS:
                a = self._variant_tool(key, keyseq)
            else:
                a = self._action(
                    icon_name, f"{label} ({keyseq}) — {tip}", lambda key=key: self.c.set_tool(key)
                )
            a.checkable = True
            a.setShortcut(qt.QKeySequence(keyseq))
            a.shortcutContext = qt.Qt.WindowShortcut
            self.tool_group.addAction(a)
            self.tool_actions[key] = a
        self.image_actions.append(self.addSeparator())
        self.spectrum_action = self._action("chart-line", _("Spectrum plot (S)"), None)
        self.spectrum_action.checkable = True
        self.spectrum_action.setShortcut(qt.QKeySequence("S"))
        self.spectrum_action.connect("toggled(bool)", self.c.set_spectrum_visible)
        self.fit_action = self._action(
            "maximize", _("Fit the image to the view (F)"), self.c.fit_view
        )
        self.fit_action.setShortcut(qt.QKeySequence("F"))

        spacer2 = qt.QWidget()
        spacer2.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Preferred)
        self.addWidget(spacer2)
        self.save_label = qt.QLabel("")
        self.save_label.objectName = "SaveState"
        self.addWidget(self.save_label)

        self.menu_button = qt.QToolButton()
        self.menu_button.setIcon(icon("menu"))
        self.menu_button.popupMode = qt.QToolButton.InstantPopup
        self.menu_button.toolTip = _("Menu")
        self.menu = qt.QMenu(self.menu_button)
        self.menu_button.setMenu(self.menu)
        self.addWidget(self.menu_button)
        self.right_action = self._action(
            "panel-right",
            _("Side panel (Ctrl+Alt+B)"),
            lambda: self.c.shell.toggle_sidebar("right"),
        )
        self.right_action.checkable = True
        self.right_action.setShortcut(qt.QKeySequence("Ctrl+Alt+B"))
        self.right_action.shortcutContext = qt.Qt.WindowShortcut
        self.image_actions.remove(self.right_action)  # the side panel is there in Modeling too
        self._build_menu()
        self.opacity.connect("valueChanged(int)", lambda v: self.c.set_overlay_opacity(v / 100))

    def _action(self, icon_name: str, tip: str, slot) -> qt.QAction:
        a = qt.QAction(icon(icon_name, active=ACCENT), tip.split(" — ")[0], self)
        a.toolTip = tip
        if slot is not None:
            a.connect("triggered()", slot)
        self.addAction(a)
        self.image_actions.append(a)
        return a

    def _variant_tool(self, key: str, keyseq: str) -> qt.QAction:
        """A tool button showing the chosen variant, with a menu of all of them."""
        a = qt.QAction(self)
        a.connect("triggered()", lambda: self.c.set_tool(key))
        button = qt.QToolButton()
        button.setDefaultAction(a)
        button.popupMode = qt.QToolButton.DelayedPopup
        button.iconSize = self.iconSize
        menu = qt.QMenu(button)
        group = qt.QActionGroup(menu)
        items = {}
        for variant, label, icon_name, _tip in TOOL_VARIANTS[key]:
            item = menu.addAction(icon(icon_name), label)
            item.checkable = True
            group.addAction(item)
            item.connect(
                "triggered()", lambda variant=variant: self.c.set_tool_variant(key, variant)
            )
            items[variant] = item
        button.setMenu(menu)
        button.contextMenuPolicy = qt.Qt.CustomContextMenu
        button.connect("customContextMenuRequested(QPoint)", lambda _pos: button.showMenu())
        self.image_actions.append(self.addWidget(button))
        self.variant_buttons[key] = (button, a, items, keyseq)
        self.show_variant(key, TOOL_VARIANTS[key][0][0])
        return a

    def show_variant(self, key: str, variant: str) -> None:
        """Show ``variant`` on the button of tool ``key``."""
        _button, a, items, keyseq = self.variant_buttons[key]
        for v, label, icon_name, tip in TOOL_VARIANTS[key]:
            if v == variant:
                a.setIcon(icon(icon_name, active=ACCENT))
                a.text = label
                a.toolTip = _(
                    "{label} ({key}) — {tip}. Hold or right-click for the other shapes; "
                    "Shift+{key} switches between them."
                ).format(label=label, key=keyseq, tip=tip)
        for v, item in items.items():
            item.checked = v == variant

    def _build_menu(self) -> None:
        m = self.menu
        m.addAction(icon("folder-open"), _("Open workspace…"), self.c.choose_workspace)
        self.recent_menu = m.addMenu(icon("folder"), _("Recent workspaces"))
        self.recent_menu.connect("aboutToShow()", self._fill_recent)
        m.addAction(icon("refresh-cw"), _("Rescan workspace"), self.c.refresh_workspace)
        m.addSeparator()
        m.addAction(_("Hugging Face token…"), ask_hf_token)
        m.addSeparator()
        m.addAction(icon("info"), _("Keyboard shortcuts"), self.c.show_shortcuts)
        m.addAction(icon("book-open"), _("Documentation"), self.c.open_docs)
        m.addSeparator()
        console = m.addAction(_("Python console"))
        console.connect(
            "triggered()",
            lambda: slicer.util.setPythonConsoleVisible(
                not slicer.util.mainWindow()
                .findChild("QDockWidget", "PythonConsoleDockWidget")
                .visible
            ),
        )
        m.addAction(_("Error log"), lambda: slicer.util.setErrorLogVisible(True))
        m.addSeparator()
        m.addAction(icon("external-link"), _("Leave imzDesk (Slicer interface)"), self.c.leave)

    def _fill_recent(self) -> None:
        self.recent_menu.clear()
        for path in self.c.recent_workspaces():
            self.recent_menu.addAction(path, lambda path=path: self.c.open_workspace(path))
        if not self.recent_menu.actions():
            a = self.recent_menu.addAction(_("None yet"))
            a.enabled = False

    # -- state -------------------------------------------------------------------------------
    def sync(self) -> None:
        """Show the controller's state."""
        c = self.c
        images = c.mode == "images"
        self.mode_buttons[c.mode].checked = True
        for a in self.image_actions:
            a.visible = images
        has_image = c.logic is not None and c.logic.image is not None
        has_optical = has_image and c.logic.image.optical_path is not None
        n = len(c.browser.visible_entries()) if c.browser else 0
        self.prev_action.enabled = has_image and n > 1
        self.next_action.enabled = has_image and n > 1
        if has_image:
            self.title.text = c.logic.image.name
            self.folder.text = c.logic.entry.folder
        else:
            self.title.text = _("No image open")
            self.folder.text = ""
        for key, a in self.layout_actions.items():
            a.enabled = has_image and (key == "msi" or has_optical)
            a.checked = key == c.effective_layout()
        overlay = images and c.effective_layout() == "overlay"
        split = images and c.effective_layout() == "split"
        self.opacity_action.visible = overlay
        self.link_action.visible = split
        self.link_action.blockSignals(True)
        self.link_action.checked = c.linked
        self.link_action.blockSignals(False)
        self.opacity.blockSignals(True)
        self.opacity.value = round(c.opacity * 100)
        self.opacity.blockSignals(False)
        for key, a in self.tool_actions.items():
            a.enabled = has_image and (key != "landmark" or has_optical)
            a.checked = key == c.tool
        for key in self.variant_buttons:
            self.show_variant(key, c.tool_variants[key])
        self.spectrum_action.enabled = has_image
        self.spectrum_action.blockSignals(True)
        self.spectrum_action.checked = c.spectrum_visible
        self.spectrum_action.blockSignals(False)
        self.fit_action.enabled = has_image

    def set_save_state(self, state: str, message: str = "") -> None:
        texts = {
            "pending": ("circle-dot", _("Unsaved changes"), None),
            "saving": ("loader-circle", _("Saving…"), None),
            "saved": ("circle-check", _("All changes saved"), SUCCESS),
            "error": ("circle-alert", _("Not saved"), DANGER),
            "idle": (None, "", None),
        }
        _icon, text, color = texts.get(state, texts["idle"])
        self.save_label.text = text
        self.save_label.toolTip = message
        self.save_label.styleSheet = f"color: {color};" if color else ""


class JobStatus(qt.QWidget):
    """Progress of background jobs in the status bar."""

    def __init__(self) -> None:
        qt.QWidget.__init__(self)
        lay = qt.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 4, 0)
        lay.setSpacing(6)
        self.label = qt.QLabel()
        self.bar = qt.QProgressBar()
        self.bar.setFixedWidth(120)
        self.bar.setMaximumHeight(10)
        self.bar.textVisible = False
        self.cancel = qt.QToolButton()
        self.cancel.setIcon(icon("x"))
        self.cancel.autoRaise = True
        self.cancel.toolTip = _("Cancel")
        lay.addWidget(self.label)
        lay.addWidget(self.bar)
        lay.addWidget(self.cancel)
        self.jobs = []
        self.cancel.connect("clicked()", self._cancel)
        self.visible = False

    def update(self, jobs) -> None:
        self.jobs = [j for j in jobs if not j.done]
        if not self.jobs:
            self.visible = False
            return
        job = self.jobs[0]
        more = f" (+{len(self.jobs) - 1})" if len(self.jobs) > 1 else ""
        self.label.text = (job.message or job.label) + more
        self.bar.value = int(job.fraction * 100)
        self.visible = True

    def _cancel(self) -> None:
        for j in self.jobs:
            j.cancel()


class Shell:
    """Takes over Slicer's main window while imzDesk is the current module."""

    def __init__(self, controller) -> None:
        self.c = controller
        self.active = False
        self.toolbar = None
        self.dock = None
        self.cursor_label = None
        self.job_status = None
        self.shortcuts: list[qt.QShortcut] = []
        self._muted: list[tuple[qt.QAction, qt.QKeySequence]] = []
        self._saved = None
        # sidebars the user has shown (remembered between sessions) and their widths
        self.sidebars = {side: _setting_bool(SIDEBAR_KEYS[side], True) for side in SIDEBAR_KEYS}
        self.widths = {"left": 270, "right": 370}

    @staticmethod
    def main_window():
        return slicer.util.mainWindow()

    def build(self) -> None:
        mw = self.main_window()
        if mw is None or self.toolbar is not None:
            return
        self.toolbar = MainToolBar(self.c)
        self.toolbar.styleSheet = stylesheet()
        self.dock = qt.QDockWidget(_("Images"))
        self.dock.objectName = "ImzDeskImagesDock"
        self.dock.setWidget(self.c.browser)
        self.dock.setTitleBarWidget(qt.QWidget())
        self.dock.features = qt.QDockWidget.NoDockWidgetFeatures
        self.dock.styleSheet = stylesheet()
        self.cursor_label = qt.QLabel()
        self.cursor_label.setContentsMargins(8, 0, 8, 0)
        self.job_status = JobStatus()

    def enter(self) -> None:
        mw = self.main_window()
        if mw is None or self.active:
            return
        self.build()
        self._saved = {
            "state": mw.saveState(),
            "menubar": mw.menuBar().visible,
            "statusbar": mw.statusBar().visible,
        }
        slicer.util.setToolbarsVisible(False)
        slicer.util.setMenuBarsVisible(False)
        slicer.util.setModulePanelTitleVisible(False)
        slicer.util.setModuleHelpSectionVisible(False)
        slicer.util.setDataProbeVisible(False)
        for name in ("PythonConsoleDockWidget", "ErrorLogDockWidget"):
            d = mw.findChild("QDockWidget", name)
            if d is not None:
                d.hide()
        panel = mw.findChild("QDockWidget", "PanelDockWidget")
        if panel is not None:
            mw.addDockWidget(qt.Qt.RightDockWidgetArea, panel)
            panel.setTitleBarWidget(qt.QWidget())
            panel.show()
        mw.addToolBar(qt.Qt.TopToolBarArea, self.toolbar)
        self.toolbar.show()
        mw.addDockWidget(qt.Qt.LeftDockWidgetArea, self.dock)
        self.dock.show()
        if panel is not None:
            mw.resizeDocks([self.dock, panel], [270, 370], qt.Qt.Horizontal)
        sb = mw.statusBar()
        sb.visible = True
        sb.addWidget(self.cursor_label, 1)
        sb.addPermanentWidget(self.job_status)
        self.cursor_label.show()
        self._install_shortcuts(mw)
        self.active = True
        self.apply_sidebars()

    def exit(self) -> None:
        mw = self.main_window()
        if mw is None or not self.active:
            return
        for s in self.shortcuts:
            s.setEnabled(False)
            s.deleteLater()
        self.shortcuts = []
        for action, seq in self._muted:
            action.setShortcut(seq)
        self._muted = []
        self.toolbar.hide()
        mw.removeToolBar(self.toolbar)
        self.dock.hide()
        mw.removeDockWidget(self.dock)
        sb = mw.statusBar()
        sb.removeWidget(self.cursor_label)
        sb.removeWidget(self.job_status)
        panel = mw.findChild("QDockWidget", "PanelDockWidget")
        if panel is not None:
            panel.setTitleBarWidget(None)
        if self._saved is not None:
            mw.restoreState(self._saved["state"])
            mw.menuBar().visible = self._saved["menubar"]
            sb.visible = self._saved["statusbar"]
        slicer.util.setModulePanelTitleVisible(True)
        slicer.util.setModuleHelpSectionVisible(True)
        slicer.util.setDataProbeVisible(True)
        self.active = False

    def sidebar(self, side: str):
        """The dock of the ``"left"`` (image list) or ``"right"`` (side panel) sidebar."""
        if side == "left":
            return self.dock
        mw = self.main_window()
        return mw.findChild("QDockWidget", "PanelDockWidget") if mw is not None else None

    def toggle_sidebar(self, side: str) -> None:
        """Show or hide a sidebar, remembering the choice."""
        from .common import set_setting

        self.sidebars[side] = not self.sidebars[side]
        set_setting(SIDEBAR_KEYS[side], "true" if self.sidebars[side] else "false")
        self.apply_sidebars()

    def apply_sidebars(self) -> None:
        """Show the sidebars the user wants (the image list only in the Images workspace),
        at the widths they had."""
        mw = self.main_window()
        if mw is None or not self.active:
            return
        for side in ("left", "right"):
            dock = self.sidebar(side)
            if dock is None:
                continue
            show = self.sidebars[side] and (side == "right" or self.c.mode == "images")
            if dock.visible and not show:
                self.widths[side] = dock.width
            was = dock.visible
            dock.visible = show
            if show and not was:
                mw.resizeDocks([dock], [self.widths[side]], qt.Qt.Horizontal)
        for side in ("left", "right"):
            action = getattr(self.toolbar, f"{side}_action")
            action.blockSignals(True)
            action.checked = self.sidebars[side]
            action.blockSignals(False)

    def _install_shortcuts(self, mw) -> None:
        c = self.c
        keys = [
            ("Left", c.previous_image),
            ("Right", c.next_image),
            ("PgUp", c.previous_image),
            ("PgDown", c.next_image),
            ("Esc", c.escape),
            ("Return", c.confirm),
            ("Enter", c.confirm),
            ("Ctrl+Z", c.undo),
            ("Ctrl+Shift+Z", c.redo),
            ("Ctrl+Y", c.redo),
            ("[", lambda: c.change_brush(-1)),
            ("]", lambda: c.change_brush(1)),
            ("Alt+Up", lambda: c.labels_page.move_class(-1)),
            ("Alt+Down", lambda: c.labels_page.move_class(1)),
            ("Delete", c.delete_selection),
            ("Ctrl+O", c.choose_workspace),
            ("Ctrl+S", c.flush_saves),
            ("Shift+M", lambda: c.cycle_tool_variant("marquee")),
            ("Shift+L", lambda: c.cycle_tool_variant("lasso")),
            ("Ctrl+1", lambda: c.set_mode("images")),
            ("Ctrl+2", lambda: c.set_mode("modeling")),
        ]
        keys += [(str(i), lambda i=i: c.labels_page.select_class(i - 1)) for i in range(1, 10)]
        ours = {qt.QKeySequence(seq).toString() for seq, _fn in keys}
        ours |= {a.shortcut.toString() for a in self.toolbar.actions() if not a.shortcut.isEmpty()}
        # Slicer's own actions (Load data, Save, ...) would make these keys ambiguous
        mine = set(self.toolbar.actions())
        for action in mw.findChildren("QAction"):
            if action in mine or action.shortcut.isEmpty():
                continue
            if action.shortcut.toString() in ours:
                self._muted.append((action, action.shortcut))
                action.setShortcut(qt.QKeySequence())
        for seq, fn in keys:
            s = qt.QShortcut(qt.QKeySequence(seq), mw)
            s.context = qt.Qt.WindowShortcut
            s.connect("activated()", fn)
            self.shortcuts.append(s)

    def set_cursor_text(self, text: str) -> None:
        if self.cursor_label is not None:
            self.cursor_label.text = text
