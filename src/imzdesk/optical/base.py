"""The :class:`OpticalImage` interface shared by all optical backends."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

__all__ = ["OpticalImage"]

WHITE = 255


class OpticalImage(ABC):
    """An RGB optical image, possibly a multi-resolution whole-slide image.

    Subclasses provide the pyramid levels and a region reader; everything else
    is built on top here. Coordinates follow the package convention: points
    are ``(y, x)`` and shapes are ``(height, width)``, in level-0 pixels
    unless stated otherwise. Instances are context managers.

    Parameters
    ----------
    path : path-like
        Image file.

    Attributes
    ----------
    path : Path
        Image file.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)

    # -- format-specific -------------------------------------------------------------------
    @property
    @abstractmethod
    def level_shapes(self) -> list[tuple[int, int]]:
        """Shape ``(height, width)`` of every pyramid level, largest first."""

    @property
    @abstractmethod
    def mpp(self) -> tuple[float, float] | None:
        """Level-0 resolution ``(y_mpp, x_mpp)`` in microns per pixel, if known."""

    @abstractmethod
    def _read(self, level: int, y: int, x: int, h: int, w: int) -> np.ndarray:
        """Read an in-bounds region of ``level`` (level pixels) as uint8 RGB."""

    # -- levels and regions ----------------------------------------------------------------
    @property
    def shape(self) -> tuple[int, int]:
        """Level-0 shape ``(height, width)``."""
        return self.level_shapes[0]

    @property
    def n_levels(self) -> int:
        """Number of pyramid levels."""
        return len(self.level_shapes)

    @property
    def level_downsamples(self) -> list[float]:
        """Downsample factor of each level relative to level 0."""
        h0, w0 = self.shape
        return [((h0 / h) + (w0 / w)) / 2 for h, w in self.level_shapes]

    def best_level(self, downsample: float) -> int:
        """Return the coarsest level that is at least as detailed as ``downsample``.

        Parameters
        ----------
        downsample : float
            Desired downsample factor relative to level 0.

        Returns
        -------
        int
            Level index.
        """
        best = 0
        for i, d in enumerate(self.level_downsamples):
            if d <= downsample * 1.001:
                best = i
        return best

    def read_region(self, y: int, x: int, h: int, w: int, *, level: int = 0) -> np.ndarray:
        """Read a rectangular region, padding out-of-bounds areas with white.

        Parameters
        ----------
        y, x : int
            Top-left corner in ``level`` pixels.
        h, w : int
            Region size in ``level`` pixels.
        level : int, default=0
            Pyramid level.

        Returns
        -------
        ndarray of uint8, shape (h, w, 3)
        """
        out = np.full((h, w, 3), WHITE, dtype=np.uint8)
        lh, lw = self.level_shapes[level]
        y0, x0 = max(y, 0), max(x, 0)
        y1, x1 = min(y + h, lh), min(x + w, lw)
        if y1 > y0 and x1 > x0:
            out[y0 - y : y1 - y, x0 - x : x1 - x] = self._read(level, y0, x0, y1 - y0, x1 - x0)
        return out

    def read_level(self, level: int) -> np.ndarray:
        """Read a whole pyramid level.

        Parameters
        ----------
        level : int
            Pyramid level. Beware that level 0 of a whole-slide image can be
            tens of gigabytes.

        Returns
        -------
        ndarray of uint8, shape (h, w, 3)
        """
        h, w = self.level_shapes[level]
        return self.read_region(0, 0, h, w, level=level)

    def thumbnail(self, max_side: int = 512) -> np.ndarray:
        """Return the whole image downscaled so its longer side is ``max_side``.

        Parameters
        ----------
        max_side : int, default=512
            Length of the longer side of the result.

        Returns
        -------
        ndarray of uint8, shape (h, w, 3)
        """
        h0, w0 = self.shape
        scale = max_side / max(h0, w0)
        level = self.best_level(1 / scale) if scale < 1 else 0
        region = self.read_level(level)
        th, tw = max(1, round(h0 * scale)), max(1, round(w0 * scale))
        return resize(region, th, tw)

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release file handles. Safe to call more than once."""

    def __enter__(self) -> OpticalImage:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.path.name!r}, shape={self.shape}, mpp={self.mpp})"


def resize(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    """Resize an RGB array, with Lanczos when shrinking and bilinear otherwise."""
    if arr.shape[:2] == (h, w):
        return arr
    img = PILImage.fromarray(arr)
    method = PILImage.Resampling.LANCZOS if h < arr.shape[0] else PILImage.Resampling.BILINEAR
    return np.asarray(img.resize((w, h), method))
