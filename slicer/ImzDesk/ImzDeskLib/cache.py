"""Disposable per-image cache in ``.imzDesk/<stem>.cache/``.

Entries are named by what they hold and the parameters that made them, and
nothing else: images are written once and then only read, so the cache does
not check them for changes (delete the folder after replacing an image). When
the way an entry is computed changes, its name changes too.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from imzdesk import Image
from imzdesk.imzml import ImzMLIndex, parse_imzml
from imzdesk.sidecar import SidecarPaths, atomic_write

log = logging.getLogger(__name__)


class ImageCache:
    """Cache of expensive results for one image.

    Parameters
    ----------
    imzml : Path
        The image's imzML file; the cache sits in its ``.imzDesk`` folder.
    """

    def __init__(self, imzml: Path) -> None:
        self.directory = SidecarPaths(imzml).file("cache")

    def path(self, name: str, suffix: str) -> Path:
        """File for entry ``name``."""
        return self.directory / f"{name}.{suffix}"

    def index(self, imzml: Path) -> ImzMLIndex:
        """The parsed imzML index, from cache when possible."""
        path = self.path("index", "npz")
        if path.exists():
            try:
                return ImzMLIndex.load(path)
            except Exception:  # corrupt or written by an incompatible version
                log.warning("ignoring unreadable cache entry %s", path)
        index = parse_imzml(imzml)
        try:
            atomic_write(path, index.save)
        except OSError as exc:
            log.warning("could not cache the index of %s: %s", imzml.name, exc)
        return index

    def array(self, name: str, compute) -> np.ndarray:
        """Load entry ``name`` or compute and store it."""
        path = self.path(name, "npy")
        if path.exists():
            try:
                return np.load(path, allow_pickle=False)
            except Exception:
                log.warning("ignoring unreadable cache entry %s", path)
        value = np.asarray(compute())
        try:
            atomic_write(path, lambda tmp: np.save(tmp, value, allow_pickle=False))
        except OSError as exc:
            log.warning("could not cache %s: %s", path.name, exc)
        return value


def open_image(imzml: Path, ibd: Path) -> tuple[Image, ImageCache]:
    """Open an image, reusing its cached index."""
    cache = ImageCache(imzml)
    return Image(imzml, ibd, index=cache.index(imzml)), cache


def tic_values(image: Image, cache: ImageCache, progress=None) -> np.ndarray:
    """Per-spectrum TIC, cached when it has to be computed from the spectra."""
    if image.index.tic is not None:
        return image.tic_values()
    return cache.array("tic", lambda: image.tic_values(progress=progress))
