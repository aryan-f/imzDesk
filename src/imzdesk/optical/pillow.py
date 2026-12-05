"""Ordinary pictures read with Pillow."""

from __future__ import annotations

import os

import numpy as np
from PIL import Image as PILImage

from imzdesk.optical.base import OpticalImage, resize

__all__ = ["PillowImage"]

MIN_LEVEL_SIDE = 512


class PillowImage(OpticalImage):
    """Optical image read with Pillow (PNG, JPEG, BMP, plain TIFF, …).

    The image is decoded once and kept in memory; lower-resolution levels are
    derived by repeated halving until the longer side is at most 512 pixels.

    Parameters
    ----------
    path : path-like
        Image file.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        super().__init__(path)
        previous = PILImage.MAX_IMAGE_PIXELS
        PILImage.MAX_IMAGE_PIXELS = None
        try:
            with PILImage.open(self.path) as img:
                self._levels = [np.asarray(img.convert("RGB"))]
        finally:
            PILImage.MAX_IMAGE_PIXELS = previous
        while max(self._levels[-1].shape[:2]) > MIN_LEVEL_SIDE:
            h, w = self._levels[-1].shape[:2]
            self._levels.append(resize(self._levels[-1], max(1, h // 2), max(1, w // 2)))

    @property
    def level_shapes(self) -> list[tuple[int, int]]:
        """Shape of every derived level, largest first."""
        return [(a.shape[0], a.shape[1]) for a in self._levels]

    @property
    def mpp(self) -> None:
        """Always ``None``: DPI tags in ordinary images are rarely trustworthy."""
        return None

    def _read(self, level: int, y: int, x: int, h: int, w: int) -> np.ndarray:
        return self._levels[level][y : y + h, x : x + w]
