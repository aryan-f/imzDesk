"""Line icons (Lucide, ISC licence) drawn in the palette's text colour."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import qt

_ICONS = Path(__file__).resolve().parent.parent / "Resources" / "Icons" / "lucide.json"


@cache
def _bodies() -> dict[str, str]:
    return json.loads(_ICONS.read_text(encoding="utf-8"))


def _svg(name: str, color: str, stroke: float = 2.0) -> bytes:
    body = _bodies()[name].replace("currentColor", color)
    if stroke != 2.0:
        body = body.replace('stroke-width="2"', f'stroke-width="{stroke:g}"')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24">'
        f"{body}</svg>"
    ).encode()


def pixmap(name: str, size: int = 18, color: str | None = None) -> qt.QPixmap:
    """The icon ``name`` rendered at ``size`` logical pixels."""
    if color is None:
        color = qt.QApplication.palette().color(qt.QPalette.WindowText).name()
    ratio = qt.QApplication.instance().devicePixelRatio() if qt.QApplication.instance() else 1.0
    px = round(size * max(ratio, 1.0) * 2)  # render large, Qt scales down crisply
    pm = qt.QPixmap()
    pm.loadFromData(qt.QByteArray(_svg(name, color)), "SVG")
    if pm.isNull():
        return pm
    return pm.scaled(px, px, qt.Qt.KeepAspectRatio, qt.Qt.SmoothTransformation)


def icon(name: str, color: str | None = None, active: str | None = None) -> qt.QIcon:
    """A ``QIcon``: normal in ``color`` (default: text colour), checked in ``active``.

    The disabled state is drawn faded.
    """
    pal = qt.QApplication.palette()
    normal = color or pal.color(qt.QPalette.WindowText).name()
    ic = qt.QIcon()
    ic.addPixmap(pixmap(name, 24, normal), qt.QIcon.Normal, qt.QIcon.Off)
    ic.addPixmap(pixmap(name, 24, active or normal), qt.QIcon.Normal, qt.QIcon.On)
    faded = pal.color(qt.QPalette.Disabled, qt.QPalette.WindowText).name()
    ic.addPixmap(pixmap(name, 24, faded), qt.QIcon.Disabled, qt.QIcon.Off)
    ic.addPixmap(pixmap(name, 24, faded), qt.QIcon.Disabled, qt.QIcon.On)
    return ic


def names() -> list[str]:
    """Every icon available."""
    return sorted(_bodies())
