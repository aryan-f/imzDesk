"""The right-hand inspector: pages chosen from a vertical bar of icons."""

from __future__ import annotations

import qt

from .icons import icon
from .style import ACCENT, scroll


class Page(qt.QWidget):
    """A titled, scrollable inspector page; add content to ``body``."""

    def __init__(self, key: str, title: str, icon_name: str, tooltip: str = "") -> None:
        qt.QWidget.__init__(self)
        self.key = key
        self.title = title
        self.icon_name = icon_name
        self.tooltip = tooltip or title
        outer = qt.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        header = qt.QWidget()
        header.objectName = "PageHeader"
        h = qt.QHBoxLayout(header)
        h.setContentsMargins(12, 9, 8, 9)
        self.title_label = qt.QLabel(title)
        self.title_label.objectName = "PageTitle"
        h.addWidget(self.title_label, 1)
        self.header_layout = h
        outer.addWidget(header)
        content = qt.QWidget()
        self.body = qt.QVBoxLayout(content)
        self.body.setContentsMargins(12, 4, 12, 12)
        self.body.setSpacing(6)
        outer.addWidget(scroll(content), 1)

    def finish(self) -> None:
        """Call after adding the content."""
        self.body.addStretch(1)


class Inspector(qt.QWidget):
    """Pages plus the activity bar that switches between them."""

    def __init__(self) -> None:
        qt.QWidget.__init__(self)
        self.objectName = "ImzDeskPanel"
        lay = qt.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.stack = qt.QStackedWidget()
        lay.addWidget(self.stack, 1)
        self.bar = qt.QWidget()
        self.bar.objectName = "ActivityBar"
        self.bar_layout = qt.QVBoxLayout(self.bar)
        self.bar_layout.setContentsMargins(0, 4, 0, 4)
        self.bar_layout.setSpacing(0)
        self.bar_layout.addStretch(1)
        lay.addWidget(self.bar)
        self.group = qt.QButtonGroup(self)
        self.pages: dict[str, Page] = {}
        self.buttons: dict[str, qt.QToolButton] = {}
        self.on_page = None
        self.hidden: set[str] = set()

    def add(self, page: Page) -> Page:
        self.pages[page.key] = page
        self.stack.addWidget(page)
        b = qt.QToolButton()
        b.setIcon(icon(page.icon_name, active=ACCENT))
        b.iconSize = qt.QSize(20, 20)
        b.toolTip = page.tooltip
        b.checkable = True
        b.autoRaise = True
        self.group.addButton(b)
        self.bar_layout.insertWidget(self.bar_layout.count() - 1, b)
        self.buttons[page.key] = b
        b.connect("clicked()", lambda key=page.key: self.show_page(key))
        if len(self.pages) == 1:
            self.show_page(page.key)
        return page

    def show_page(self, key: str) -> None:
        page = self.pages.get(key)
        if page is None:
            return
        if key in self.hidden:
            return
        self.stack.setCurrentWidget(page)
        self.buttons[key].checked = True
        if self.on_page is not None:
            self.on_page(key)

    @property
    def current(self) -> str | None:
        w = self.stack.currentWidget()
        return getattr(w, "key", None) if w is not None else None

    def set_visible_pages(self, keys) -> None:
        """Show only the pages ``keys`` (the first becomes current if needed)."""
        keys = list(keys)
        self.hidden = set(self.buttons) - set(keys)
        for key, b in self.buttons.items():
            b.visible = key in keys
        self.bar.visible = len(keys) > 1
        if self.current not in keys and keys:
            self.show_page(keys[0])
