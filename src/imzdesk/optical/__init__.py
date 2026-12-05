"""Optical images: ordinary pictures and whole-slide images behind one interface.

:func:`open_optical` picks the backend: :class:`SlideImage` for anything
OpenSlide recognises, :class:`PillowImage` for everything else.
"""

from __future__ import annotations

import os
from pathlib import Path

import openslide

from imzdesk.optical.base import OpticalImage
from imzdesk.optical.pillow import PillowImage
from imzdesk.optical.slide import SlideImage

__all__ = ["OpticalImage", "PillowImage", "SlideImage", "open_optical"]


def open_optical(path: str | os.PathLike) -> OpticalImage:
    """Open an optical image with the most suitable backend.

    Parameters
    ----------
    path : path-like
        Image file.

    Returns
    -------
    OpticalImage
        A :class:`SlideImage` if OpenSlide can read the file, otherwise a
        :class:`PillowImage`.

    Raises
    ------
    FileNotFoundError
        If ``path`` is not a file.
    PIL.UnidentifiedImageError
        If neither backend can read the file.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if openslide.OpenSlide.detect_format(os.fspath(path)) is not None:
        return SlideImage(path)
    return PillowImage(path)
