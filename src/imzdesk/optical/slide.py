"""Whole-slide images read through OpenSlide."""

from __future__ import annotations

import os
from functools import cached_property

import numpy as np
import openslide
from PIL import Image as PILImage

from imzdesk.optical.base import WHITE, OpticalImage

__all__ = ["SlideImage"]


class SlideImage(OpticalImage):
    """Whole-slide image read through OpenSlide.

    Supports every format OpenSlide does, e.g. Hamamatsu ``.ndpi``, Aperio
    ``.svs``, MIRAX ``.mrxs`` and tiled pyramidal TIFF. Transparent areas are
    composited onto white.

    Parameters
    ----------
    path : path-like
        Slide file.
    """

    def __init__(self, path: str | os.PathLike) -> None:
        super().__init__(path)
        self._slide: openslide.OpenSlide | None = openslide.OpenSlide(os.fspath(self.path))

    @property
    def slide(self) -> openslide.OpenSlide:
        """The underlying OpenSlide handle."""
        if self._slide is None:
            raise ValueError(f"{self.path.name} is closed")
        return self._slide

    @cached_property
    def level_shapes(self) -> list[tuple[int, int]]:
        """Shape of every level stored in the slide."""
        return [(h, w) for w, h in self.slide.level_dimensions]

    @cached_property
    def mpp(self) -> tuple[float, float] | None:
        """Resolution from the slide's ``openslide.mpp-*`` properties."""
        props = self.slide.properties
        try:
            return float(props["openslide.mpp-y"]), float(props["openslide.mpp-x"])
        except (KeyError, ValueError):
            return None

    def _read(self, level: int, y: int, x: int, h: int, w: int) -> np.ndarray:
        d = self.slide.level_downsamples[level]
        region = self.slide.read_region((int(x * d), int(y * d)), level, (w, h))
        bg = PILImage.new("RGB", region.size, (WHITE,) * 3)
        bg.paste(region, mask=region.getchannel("A"))
        return np.asarray(bg)

    def close(self) -> None:
        """Close the slide."""
        if self._slide is not None:
            self._slide.close()
            self._slide = None
