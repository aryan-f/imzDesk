"""Look and feel: colours, the style sheet and small building blocks of the panels."""

from __future__ import annotations

import qt

from .icons import icon

ACCENT = "#4F6BED"
ACCENT_SOFT = "rgba(79, 107, 237, 0.16)"
VIEW_BACKGROUND = "#141518"
WARNING = "#C77700"
DANGER = "#D64545"
SUCCESS = "#2E9E5B"
SERIES = ["#4F6BED", "#E8590C", "#2F9E44", "#C2255C", "#7048E8", "#0C8599", "#E67700", "#5C940D"]


def is_dark() -> bool:
    """Whether the application palette is dark."""
    return qt.QApplication.palette().color(qt.QPalette.Window).lightness() < 128


def stylesheet() -> str:
    """Style sheet for imzDesk's own widgets (toolbar, docks, inspector)."""
    dark = is_dark()
    rule = "rgba(255,255,255,0.10)" if dark else "rgba(0,0,0,0.10)"
    hover = "rgba(255,255,255,0.07)" if dark else "rgba(0,0,0,0.05)"
    muted = "rgba(255,255,255,0.55)" if dark else "rgba(0,0,0,0.55)"
    card = "rgba(255,255,255,0.04)" if dark else "rgba(0,0,0,0.025)"
    return f"""
    #ImzDeskToolBar {{ spacing: 2px; padding: 3px 6px; border: none;
        border-bottom: 1px solid {rule}; }}
    #ImzDeskToolBar QToolButton {{ border: 1px solid transparent; border-radius: 5px;
        padding: 4px; }}
    #ImzDeskToolBar QToolButton:hover {{ background: {hover}; }}
    #ImzDeskToolBar QToolButton:checked {{ background: {ACCENT_SOFT};
        border-color: rgba(79,107,237,0.45); }}
    #ImzDeskToolBar QToolButton#ModeButton {{ padding: 4px 10px; font-weight: 600; }}
    #ImzDeskToolBar QLabel#ImageTitle {{ font-weight: 600; padding: 0 6px; }}
    #ImzDeskToolBar QLabel#ImageFolder {{ color: {muted}; }}
    #ImzDeskToolBar QLabel#Brand {{ font-weight: 800; font-size: 14px; padding: 0 8px 0 2px;
        color: {ACCENT}; }}
    #ImzDeskToolBar QLabel#SaveState {{ color: {muted}; padding: 0 6px; }}

    QWidget#ImzDeskPanel QLabel#SectionTitle {{ font-weight: 700; }}
    QWidget#ImzDeskPanel QFrame#SectionRule {{ background: {rule}; max-height: 1px;
        min-height: 1px; border: none; }}
    QWidget#ImzDeskPanel QLabel#Muted, QLabel#Muted {{ color: {muted}; }}
    QWidget#ImzDeskPanel QLabel#PageTitle {{ font-weight: 700; font-size: 14px; }}
    QWidget#ImzDeskPanel QWidget#PageHeader {{ border-bottom: 1px solid {rule}; }}
    QWidget#ImzDeskPanel QLabel#Hint {{ color: {muted}; }}
    QLabel#Badge {{ border-radius: 8px; padding: 1px 7px; background: {ACCENT_SOFT};
        color: {ACCENT}; font-weight: 600; }}

    QWidget#ActivityBar {{ border-left: 1px solid {rule}; }}
    QWidget#ActivityBar QToolButton {{ border: none; border-radius: 0; padding: 8px;
        border-right: 2px solid transparent; }}
    QWidget#ActivityBar QToolButton:hover {{ background: {hover}; }}
    QWidget#ActivityBar QToolButton:checked {{ border-right: 2px solid {ACCENT};
        background: {hover}; }}

    QWidget#Segmented QToolButton {{ border: 1px solid {rule}; padding: 3px 9px;
        border-radius: 0; margin: 0; }}
    QWidget#Segmented QToolButton[pos="first"] {{ border-top-left-radius: 5px;
        border-bottom-left-radius: 5px; }}
    QWidget#Segmented QToolButton[pos="last"] {{ border-top-right-radius: 5px;
        border-bottom-right-radius: 5px; }}
    QWidget#Segmented QToolButton:hover {{ background: {hover}; }}
    QWidget#Segmented QToolButton:checked {{ background: {ACCENT}; color: white;
        border-color: {ACCENT}; }}

    QToolButton#Flat {{ border: none; border-radius: 4px; padding: 3px; }}
    QToolButton#Flat:hover {{ background: {hover}; }}
    QPushButton#Primary {{ background: {ACCENT}; color: white; border: none;
        border-radius: 5px; padding: 6px 12px; font-weight: 600; }}
    QPushButton#Primary:disabled {{ background: rgba(79,107,237,0.35); }}
    QPushButton#Primary:hover {{ background: #6079F0; }}
    QPushButton:checked:!pressed {{ background: {ACCENT_SOFT}; color: {ACCENT};
        border: 1px solid {ACCENT}; border-radius: 4px; padding: 4px 8px; }}

    QTreeWidget#ImageTree {{ border: none; }}
    QTreeWidget#ImageTree::item {{ padding: 3px 0; }}
    QWidget#BrowserHeader QLabel#WorkspaceName {{ font-weight: 700; }}

    QFrame#Card {{ background: {card}; border: 1px solid {rule}; border-radius: 8px; }}
    QFrame#Card QLabel#CardValue {{ font-size: 20px; font-weight: 700; }}
    QFrame#Card QLabel#CardLabel {{ color: {muted}; }}
    QWidget#Dashboard {{ background: palette(base); }}
    QLabel#DashTitle {{ font-size: 18px; font-weight: 700; }}
    QListWidget#RunList {{ border: none; border-right: 1px solid {rule}; }}
    QListWidget#RunList::item {{ padding: 6px 8px; border-bottom: 1px solid {rule}; }}
    QListWidget#RunList::item:selected {{ background: {ACCENT_SOFT}; color: palette(text); }}
    """


def section(title: str, *actions: qt.QWidget) -> qt.QWidget:
    """A section header: bold title, optional action buttons, a thin rule below."""
    w = qt.QWidget()
    v = qt.QVBoxLayout(w)
    v.setContentsMargins(0, 8, 0, 2)
    v.setSpacing(4)
    row = qt.QHBoxLayout()
    row.setSpacing(2)
    label = qt.QLabel(title)
    label.objectName = "SectionTitle"
    row.addWidget(label, 1)
    for a in actions:
        row.addWidget(a)
    v.addLayout(row)
    line = qt.QFrame()
    line.objectName = "SectionRule"
    v.addWidget(line)
    return w


def muted(text: str = "", wrap: bool = True) -> qt.QLabel:
    """A secondary label."""
    label = qt.QLabel(text)
    label.objectName = "Muted"
    label.wordWrap = wrap
    return label


def hint(text: str) -> qt.QLabel:
    """A small explanatory text."""
    label = qt.QLabel(text)
    label.objectName = "Hint"
    label.wordWrap = True
    return label


def flat_button(icon_name: str, tooltip: str, checkable: bool = False, text: str = ""):
    """A borderless icon button."""
    b = qt.QToolButton()
    b.objectName = "Flat"
    b.setIcon(icon(icon_name, active=ACCENT))
    b.iconSize = qt.QSize(16, 16)
    b.toolTip = tooltip
    b.checkable = checkable
    b.autoRaise = True
    if text:
        b.text = text
        b.toolButtonStyle = qt.Qt.ToolButtonTextBesideIcon
    return b


def primary_button(text: str, icon_name: str | None = None) -> qt.QPushButton:
    """The accent-coloured main action of a page."""
    b = qt.QPushButton(text)
    b.objectName = "Primary"
    if icon_name:
        b.setIcon(icon(icon_name, color="#ffffff"))
    return b


def button(text: str, icon_name: str | None = None, tooltip: str = "") -> qt.QPushButton:
    """A regular push button with an optional icon."""
    b = qt.QPushButton(text)
    if icon_name:
        b.setIcon(icon(icon_name))
    if tooltip:
        b.toolTip = tooltip
    return b


class Segmented(qt.QWidget):
    """Exclusive choice shown as joined buttons.

    Parameters
    ----------
    options : list of (key, label, icon or None, tooltip)
    on_change : callable(key), optional
    """

    def __init__(self, options, on_change=None, parent=None) -> None:
        qt.QWidget.__init__(self, parent)
        self.objectName = "Segmented"
        self.on_change = on_change
        lay = qt.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = qt.QButtonGroup(self)
        self.group.exclusive = True
        self.buttons: dict[str, qt.QToolButton] = {}
        for i, opt in enumerate(options):
            key, label, icon_name = opt[0], opt[1], opt[2]
            tip = opt[3] if len(opt) > 3 else label
            b = qt.QToolButton()
            b.checkable = True
            b.text = label
            b.toolTip = tip
            if icon_name:
                b.setIcon(icon(icon_name, active="#ffffff"))
                b.iconSize = qt.QSize(15, 15)
                b.toolButtonStyle = (
                    qt.Qt.ToolButtonTextBesideIcon if label else qt.Qt.ToolButtonIconOnly
                )
            b.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Fixed)
            # no focus on click: arrow keys would otherwise step through the options
            b.setFocusPolicy(qt.Qt.TabFocus)
            if i == 0:
                b.setProperty("pos", "first")
            if i == len(options) - 1:
                b.setProperty("pos", "last")
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[key] = b
            b.connect("clicked()", lambda key=key: self._clicked(key))

    def _clicked(self, key: str) -> None:
        if self.on_change is not None:
            self.on_change(key)

    @property
    def value(self) -> str | None:
        for key, b in self.buttons.items():
            if b.checked:
                return key
        return None

    def set_value(self, key: str | None) -> None:
        """Check ``key`` without calling ``on_change``."""
        b = self.buttons.get(key) if key else None
        if b is not None:
            b.checked = True

    def set_enabled(self, key: str, on: bool) -> None:
        if key in self.buttons:
            self.buttons[key].enabled = on


def form() -> qt.QFormLayout:
    """A compact form layout with right-aligned labels."""
    f = qt.QFormLayout()
    f.setContentsMargins(0, 2, 0, 2)
    f.setHorizontalSpacing(10)
    f.setVerticalSpacing(6)
    f.labelAlignment = qt.Qt.AlignRight | qt.Qt.AlignVCenter
    f.fieldGrowthPolicy = qt.QFormLayout.AllNonFixedFieldsGrow
    return f


def align_labels(*layouts) -> None:
    """Give the label columns of several form layouts one width, so they line up."""
    labels = []
    for lay in layouts:
        for row in range(lay.rowCount()):
            item = lay.itemAt(row, qt.QFormLayout.LabelRole)
            if item is not None and item.widget() is not None:
                labels.append(item.widget())
    width = max((w.sizeHint.width() for w in labels), default=0)
    for w in labels:
        w.setMinimumWidth(width)
        w.alignment = qt.Qt.AlignRight | qt.Qt.AlignVCenter


def swatch(color: str, size: int = 12) -> qt.QIcon:
    """A rounded colour square."""
    pm = qt.QPixmap(size * 2, size * 2)
    pm.fill(qt.QColor(0, 0, 0, 0))
    p = qt.QPainter(pm)
    p.setRenderHint(qt.QPainter.Antialiasing)
    p.setBrush(qt.QBrush(qt.QColor(color)))
    p.setPen(qt.QPen(qt.QColor(0, 0, 0, 60)))
    p.drawRoundedRect(1, 1, size * 2 - 2, size * 2 - 2, 5, 5)
    p.end()
    return qt.QIcon(pm)


def colormap_icon(lut, width: int = 64, height: int = 12) -> qt.QIcon:
    """A gradient strip for a colormap ``(n, 3)`` in [0, 1]."""
    pm = qt.QPixmap(width, height)
    p = qt.QPainter(pm)
    n = len(lut)
    for x in range(width):
        r, g, b = lut[int(x / (width - 1) * (n - 1))]
        p.setPen(qt.QColor(int(r * 255), int(g * 255), int(b * 255)))
        p.drawLine(x, 0, x, height)
    p.end()
    return qt.QIcon(pm)


def card(label: str, value: str = "—", tooltip: str = "") -> tuple[qt.QFrame, qt.QLabel]:
    """A metric card; returns the frame and its value label."""
    f = qt.QFrame()
    f.objectName = "Card"
    v = qt.QVBoxLayout(f)
    v.setContentsMargins(12, 8, 12, 8)
    v.setSpacing(0)
    val = qt.QLabel(value)
    val.objectName = "CardValue"
    lab = qt.QLabel(label)
    lab.objectName = "CardLabel"
    v.addWidget(val)
    v.addWidget(lab)
    if tooltip:
        f.toolTip = tooltip
    return f, val


def scroll(widget: qt.QWidget) -> qt.QScrollArea:
    """Wrap ``widget`` in a frameless vertical scroll area."""
    area = qt.QScrollArea()
    area.widgetResizable = True
    area.frameShape = qt.QFrame.NoFrame
    area.horizontalScrollBarPolicy = qt.Qt.ScrollBarAlwaysOff
    area.setWidget(widget)
    return area
