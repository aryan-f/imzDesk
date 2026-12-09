"""The :class:`Image` class: one mass spectrometry image and everything attached to it."""

from __future__ import annotations

import logging
import math
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import numpy as np

from imzdesk.imzml import IbdReader, ImzMLIndex, SpectrumChunk, parse_imzml
from imzdesk.optical import OpticalImage, open_optical
from imzdesk.sidecar import (
    UNLABELED,
    Crop,
    ImageMetadata,
    LabelClass,
    LabelSet,
    OpticalLink,
    OpticalLinks,
    SidecarPaths,
    load_yaml,
    save_array,
    save_yaml,
)
from imzdesk.spatial import AffineTransform

__all__ = ["Image", "LinkedOptical", "PixelSelection", "find_ibd"]

log = logging.getLogger(__name__)

Progress = Callable[[float], None]
"""Callback receiving the completed fraction of a pass over the spectra."""

MAX_MEAN_POINTS = 200_000


def find_ibd(imzml: str | os.PathLike) -> Path:
    """Locate the ``.ibd`` file that belongs to an imzML file.

    Parameters
    ----------
    imzml : path-like
        Path to the ``.imzML`` file.

    Returns
    -------
    Path
        Sibling file with the same stem and an ``.ibd`` suffix (any case).

    Raises
    ------
    FileNotFoundError
        If no such file exists.
    """
    imzml = Path(imzml)
    for suffix in (".ibd", ".IBD", ".Ibd"):
        candidate = imzml.with_suffix(suffix)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"no .ibd file next to {imzml.name}")


@dataclass(frozen=True, eq=False)
class PixelSelection:
    """A subset of the pixels of one image.

    Attributes
    ----------
    image : Image
        The image the pixels belong to.
    indices : ndarray of int64, shape (k,)
        Spectrum indices (rows of :meth:`Image.binned`).
    """

    image: Image
    indices: np.ndarray

    def __len__(self) -> int:
        return int(self.indices.size)

    @property
    def coords(self) -> np.ndarray:
        """``(y, x)`` positions of the selected pixels, shape ``(k, 2)``."""
        return self.image.coords[self.indices]

    def binned(
        self,
        width: float = 1.0,
        mz_range: tuple[float, float] | None = None,
        *,
        out: np.ndarray | None = None,
        progress: Progress | None = None,
    ) -> np.ndarray:
        """Binned spectra of the selected pixels; see :meth:`Image.binned`.

        Parameters
        ----------
        width, mz_range, out, progress
            As for :meth:`Image.binned`.

        Returns
        -------
        ndarray of float32, shape (k, n_bins)
            Row ``j`` belongs to ``indices[j]``.
        """
        return self.image.binned(width, mz_range, indices=self.indices, out=out, progress=progress)


def _new_link_id(path: Path, links: list[OpticalLink]) -> str:
    """Return a short id for a new link, unique among ``links``: the file stem, slugged."""
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", path.stem).strip("-")[:40] or "optical"
    taken = {link.id for link in links}
    candidate, n = base, 2
    while candidate in taken:
        candidate, n = f"{base}-{n}", n + 1
    return candidate


class LinkedOptical:
    """An optical image associated with an :class:`Image`, with its registration.

    Obtained from :attr:`Image.opticals`; not created directly.

    Attributes
    ----------
    link : OpticalLink
        The stored association.
    path : Path
        Absolute path of the optical image.
    """

    def __init__(self, image: Image, link: OpticalLink) -> None:
        self._image = image
        self.link = link
        self.path = image._absolute(link)

    def __repr__(self) -> str:
        return f"LinkedOptical({self.path.name!r}, registered={self.transform is not None})"

    @property
    def id(self) -> str | None:
        """Identifier naming the link's sidecar files."""
        return self.link.id

    def open(self) -> OpticalImage:
        """Return the optical image, opened on first use and closed with the :class:`Image`."""
        return self._image._open_optical(self.path)

    @property
    def mpp(self) -> tuple[float, float] | None:
        """Level-0 resolution ``(y_mpp, x_mpp)``: the stored override, else the file's own."""
        if self.link.mpp is not None:
            return self.link.mpp
        return self.open().mpp

    @property
    def transform(self) -> AffineTransform | None:
        """Registration, optical level-0 pixels → MSI pixels, or ``None``."""
        path = self._image.sidecar.registration(self.link)
        return AffineTransform.load(path) if path.exists() else None


type LinkRef = LinkedOptical | OpticalLink | str | os.PathLike
"""An optical link, given as itself, its id or the optical image's path."""


class Image:
    """A mass spectrometry image stored as imzML + ibd, with its sidecar files.

    Construction only parses the imzML metadata; the binary data is
    memory-mapped and read on demand, so images far larger than memory can be
    opened. Nothing is cached on disk: expensive results such as
    :meth:`binned` are recomputed on every call unless you keep them.

    Sidecar files in ``.imzDesk/`` next to the imzML hold metadata, labels,
    the crop, the associated optical image and its registration. Properties
    re-read them on every access, so they always reflect the files.

    Parameters
    ----------
    imzml : path-like
        Path to the ``.imzML`` file.
    ibd : path-like, optional
        Path to the binary file. Defaults to the sibling with the same stem.
    index : ImzMLIndex, optional
        A previously parsed index of ``imzml``, to skip parsing.

    Attributes
    ----------
    path : Path
        Absolute path of the imzML file (symlinks are not resolved).
    ibd_path : Path
        Absolute path of the ibd file.
    index : ImzMLIndex
        Parsed imzML metadata.
    sidecar : SidecarPaths
        Locations of the sidecar files.

    Examples
    --------
    >>> img = Image("slide.imzML")  # doctest: +SKIP
    >>> img.shape, img.mpp  # doctest: +SKIP
    ((204, 230), (100.0, 100.0))
    >>> pixels, y = img.labeled_pixels()  # doctest: +SKIP
    >>> X = pixels.binned(width=1.0)  # (k, n_bins) features of the labeled pixels  # doctest: +SKIP
    """

    def __init__(
        self,
        imzml: str | os.PathLike,
        ibd: str | os.PathLike | None = None,
        *,
        index: ImzMLIndex | None = None,
    ) -> None:
        self.path = Path(os.path.abspath(imzml))
        self.ibd_path = Path(os.path.abspath(ibd)) if ibd is not None else find_ibd(self.path)
        self.sidecar = SidecarPaths(self.path)
        self.index = index if index is not None else parse_imzml(self.path)
        self._reader: IbdReader | None = None
        self._opticals: dict[Path, OpticalImage] = {}

    def __repr__(self) -> str:
        return f"Image({self.name!r}, shape={self.shape}, mode={self.mode!r})"

    def __enter__(self) -> Image:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- basic properties ------------------------------------------------------------------
    @property
    def name(self) -> str:
        """File stem, e.g. ``"slide"`` for ``slide.imzML``."""
        return self.path.stem

    @property
    def reader(self) -> IbdReader:
        """Memory-mapped reader of the binary data, opened on first use."""
        if self._reader is None:
            self._reader = IbdReader(self.ibd_path, self.index)
        return self._reader

    @property
    def shape(self) -> tuple[int, int]:
        """Raster shape ``(height, width)``."""
        return self.index.shape

    @property
    def mpp(self) -> tuple[float, float] | None:
        """Pixel size ``(y_mpp, x_mpp)`` in microns, if the file declares it."""
        return self.index.mpp

    @property
    def mode(self) -> Literal["continuous", "processed"]:
        """Storage mode: ``"continuous"`` (one shared m/z axis) or ``"processed"``."""
        return self.index.mode

    @property
    def spectrum_type(self) -> Literal["profile", "centroid", "unknown"]:
        """Whether the spectra are profile or centroided, as declared."""
        return self.index.spectrum_type

    @property
    def n_spectra(self) -> int:
        """Number of spectra (pixels with data)."""
        return self.index.n_spectra

    @property
    def coords(self) -> np.ndarray:
        """Zero-based ``(y, x)`` of each spectrum, shape ``(n_spectra, 2)``."""
        return self.index.coords

    @cached_property
    def pixel_index(self) -> np.ndarray:
        """Spectrum index at each pixel, ``-1`` where there is none; ``(h, w)`` int64."""
        out = np.full(self.shape, -1, dtype=np.int64)
        out[self.coords[:, 0], self.coords[:, 1]] = np.arange(self.n_spectra)
        return out

    @property
    def mask(self) -> np.ndarray:
        """Boolean ``(h, w)`` raster, ``True`` where a spectrum exists."""
        return self.pixel_index >= 0

    @cached_property
    def mz_range(self) -> tuple[float, float]:
        """Overall ``(min, max)`` m/z across all spectra.

        Taken from the imzML when every spectrum declares its range; otherwise
        the first and last value of every m/z array are read.
        """
        ix = self.index
        if ix.mz_min is not None and ix.mz_max is not None:
            return float(ix.mz_min.min()), float(ix.mz_max.max())
        shared = self.reader.shared_mz
        if shared is not None:
            return float(shared.min()), float(shared.max())
        # imzML requires ascending m/z arrays: only the ends are read
        lo, hi = math.inf, -math.inf
        for i in range(self.n_spectra):
            mz = self.reader.mz(i)
            if mz.size:
                lo, hi = min(lo, float(mz[0])), max(hi, float(mz[-1]))
        if lo > hi:
            raise ValueError(f"{self.name}: every spectrum is empty")
        return lo, hi

    # -- pixels ----------------------------------------------------------------------------
    def raster(self, values: np.typing.ArrayLike, fill: float = np.nan) -> np.ndarray:
        """Scatter per-spectrum values onto the image grid.

        Parameters
        ----------
        values : array-like of shape (n_spectra, ...)
            One value (or vector) per spectrum, in spectrum order.
        fill : float, default=nan
            Value for pixels without a spectrum. For integer and boolean
            inputs ``nan`` is replaced by ``0``.

        Returns
        -------
        ndarray of shape (h, w, ...)
        """
        values = np.asarray(values)
        if values.shape[0] != self.n_spectra:
            raise ValueError(f"expected {self.n_spectra} values, got {values.shape[0]}")
        if values.dtype.kind in "iub" and np.isnan(fill):
            fill = 0
        out = np.full(self.shape + values.shape[1:], fill, dtype=values.dtype)
        out[self.coords[:, 0], self.coords[:, 1]] = values
        return out

    def select(self, mask: np.typing.ArrayLike) -> PixelSelection:
        """Select the pixels where ``mask`` is true.

        Parameters
        ----------
        mask : array-like of bool, shape (h, w)
            Pixels to select. Pixels without a spectrum are ignored.

        Returns
        -------
        PixelSelection
            Indices in ascending spectrum order.
        """
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != self.shape:
            raise ValueError(f"mask shape {mask.shape} != image shape {self.shape}")
        idx = self.pixel_index[mask]
        return PixelSelection(self, np.sort(idx[idx >= 0]))

    def select_indices(self, indices: np.typing.ArrayLike) -> PixelSelection:
        """Select pixels by spectrum index.

        Parameters
        ----------
        indices : array-like of int
            Spectrum indices, in any order.

        Returns
        -------
        PixelSelection
        """
        idx = np.asarray(indices, dtype=np.int64).reshape(-1)
        if idx.size and (idx.min() < 0 or idx.max() >= self.n_spectra):
            raise IndexError(f"spectrum indices must lie in 0..{self.n_spectra - 1}")
        return PixelSelection(self, idx)

    def labeled_pixels(self, *, crop: bool = True) -> tuple[PixelSelection, np.ndarray]:
        """Return the annotated pixels and their class ids.

        This is the usual starting point for training a pixel classifier.

        Parameters
        ----------
        crop : bool, default=True
            Only return pixels inside :attr:`crop`.

        Returns
        -------
        selection : PixelSelection
            Pixels with a class (*Background* included) and a spectrum.
        y : ndarray of uint8, shape (k,)
            Class id of each selected pixel, aligned with ``selection``. See
            :attr:`label_classes` for the names; ``0`` is *Background*.

        Examples
        --------
        >>> pixels, y = img.labeled_pixels()  # doctest: +SKIP
        >>> X = pixels.binned()  # doctest: +SKIP
        """
        labels = self.labels
        keep = labels != UNLABELED
        if crop:
            keep &= self.crop_mask
        sel = self.select(keep)
        yx = self.coords[sel.indices]
        return sel, labels[yx[:, 0], yx[:, 1]]

    # -- spectra ----------------------------------------------------------------------------
    def spectrum(self, y: int, x: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the spectrum at pixel ``(y, x)``.

        Parameters
        ----------
        y, x : int
            Pixel position.

        Returns
        -------
        mz, intensity : ndarray
            Copies of the m/z and intensity arrays.

        Raises
        ------
        KeyError
            If the pixel is outside the image or has no spectrum.
        """
        if not (0 <= y < self.shape[0] and 0 <= x < self.shape[1]):
            raise KeyError((y, x))
        i = int(self.pixel_index[y, x])
        if i < 0:
            raise KeyError((y, x))
        return np.array(self.reader.mz(i)), np.array(self.reader.intensities(i))

    def _scan(
        self,
        update: Callable[[SpectrumChunk], None],
        indices: np.ndarray | None = None,
        progress: Progress | None = None,
    ) -> None:
        total = max(self.n_spectra if indices is None else indices.size, 1)
        done = 0
        for chunk in self.reader.iter_chunks(indices):
            update(chunk)
            done += chunk.indices.size
            if progress is not None:
                progress(done / total)

    def tic(self, *, progress: Progress | None = None) -> np.ndarray:
        """Total ion current image.

        Uses the per-spectrum TIC declared in the imzML when every spectrum has
        one (no binary data is read); otherwise sums the intensities.

        Parameters
        ----------
        progress : callable, optional
            Called with the completed fraction while scanning.

        Returns
        -------
        ndarray of float32, shape (h, w)
            ``nan`` where there is no spectrum.
        """
        return self.raster(self.tic_values(progress=progress))

    def tic_values(self, *, progress: Progress | None = None) -> np.ndarray:
        """Per-spectrum total ion current.

        Parameters
        ----------
        progress : callable, optional
            Called with the completed fraction while scanning.

        Returns
        -------
        ndarray of float32, shape (n_spectra,)
        """
        if self.index.tic is not None:
            return self.index.tic.astype(np.float32)
        out = np.zeros(self.n_spectra, dtype=np.float32)

        def update(chunk: SpectrumChunk) -> None:
            lengths = np.diff(np.append(chunk.starts, chunk.intensity.size))
            sums = np.zeros(chunk.indices.size)
            nonempty = lengths > 0
            if nonempty.any():
                sums[nonempty] = np.add.reduceat(
                    chunk.intensity.astype(np.float64), chunk.starts[nonempty]
                )
            out[chunk.indices] = sums

        self._scan(update, progress=progress)
        return out

    def bin_edges(
        self, width: float = 1.0, mz_range: tuple[float, float] | None = None
    ) -> np.ndarray:
        """Edges of the m/z bins used by :meth:`binned`.

        Parameters
        ----------
        width : float, default=1.0
            Bin width in Da.
        mz_range : tuple of float, optional
            ``(lo, hi)``. Defaults to the image's m/z range, widened to
            multiples of ``width`` (past the highest m/z, so it falls in the
            last bin), so that images binned with the same width share a grid.

        Returns
        -------
        ndarray of float64, shape (n_bins + 1,)
        """
        if width <= 0:
            raise ValueError("bin width must be positive")
        if mz_range is None:
            lo, hi = self.mz_range
            # bins are half-open, so the top edge must lie above the highest m/z
            lo, hi = math.floor(lo / width) * width, (math.floor(hi / width) + 1) * width
        else:
            lo, hi = mz_range
        if hi <= lo:
            raise ValueError("empty m/z range")
        n = max(1, round((hi - lo) / width))
        return lo + width * np.arange(n + 1)

    def binned(
        self,
        width: float = 1.0,
        mz_range: tuple[float, float] | None = None,
        *,
        indices: np.typing.ArrayLike | None = None,
        out: np.ndarray | None = None,
        progress: Progress | None = None,
    ) -> np.ndarray:
        """Spectra summed into fixed-width m/z bins.

        This is the feature matrix most analyses start from. It is computed in
        one sequential pass over the binary file. Peaks outside the bin range
        are dropped.

        Parameters
        ----------
        width : float, default=1.0
            Bin width in Da.
        mz_range : tuple of float, optional
            ``(lo, hi)`` m/z range; see :meth:`bin_edges`.
        indices : array-like of int, optional
            Only bin these spectra, in this order. Defaults to all spectra.
        out : ndarray of shape (k, n_bins), optional
            Array to write into instead of allocating one, e.g. a
            :class:`numpy.memmap` to keep the result on disk.
        progress : callable, optional
            Called with the completed fraction while scanning.

        Returns
        -------
        ndarray of float32, shape (k, n_bins)
            ``out`` if given. Row ``j`` belongs to spectrum ``indices[j]``
            (or ``j`` when all spectra are binned).
        """
        edges = self.bin_edges(width, mz_range)
        lo, step, n_bins = float(edges[0]), float(edges[1] - edges[0]), edges.size - 1
        idx = None if indices is None else np.asarray(indices, dtype=np.int64).reshape(-1)
        k = self.n_spectra if idx is None else idx.size
        if out is None:
            out = np.zeros((k, n_bins), dtype=np.float32)
        else:
            if out.shape != (k, n_bins):
                raise ValueError(f"out has shape {out.shape}, expected {(k, n_bins)}")
            out[:] = 0
        if idx is not None:
            if idx.size and (idx.min() < 0 or idx.max() >= self.n_spectra):
                raise IndexError(f"spectrum indices must lie in 0..{self.n_spectra - 1}")
            if np.unique(idx).size != idx.size:
                raise ValueError("indices must not repeat")
            row_of = np.full(self.n_spectra, -1, dtype=np.int64)
            row_of[idx] = np.arange(idx.size)

        def update(chunk: SpectrumChunk) -> None:
            b = np.floor((chunk.mz - lo) / step).astype(np.int64)
            ok = (b >= 0) & (b < n_bins)
            m = chunk.indices.size
            flat = chunk.rows[ok] * n_bins + b[ok]
            block = np.bincount(flat, weights=chunk.intensity[ok], minlength=m * n_bins)
            rows = chunk.indices if idx is None else row_of[chunk.indices]
            out[rows] = block.reshape(m, n_bins)

        self._scan(update, idx, progress)
        return out

    def mean_spectrum(
        self,
        *,
        indices: np.typing.ArrayLike | None = None,
        progress: Progress | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Mean spectrum over all pixels, or over some of them.

        In continuous mode this is exact. In processed mode, spectra are
        accumulated on a regular grid whose spacing matches the median spacing
        of the longest spectrum of the image (capped at 200,000 points), so
        the mean spectra of different regions share a grid.

        Parameters
        ----------
        indices : array-like of int, optional
            Only average these spectra (e.g. ``image.pixel_index[mask]``,
            leaving out the ``-1`` of pixels without one). Defaults to all
            spectra; repeated indices count once.
        progress : callable, optional
            Called with the completed fraction while scanning.

        Returns
        -------
        mz, intensity : ndarray of float32
        """
        idx = None if indices is None else np.unique(np.asarray(indices, dtype=np.int64))
        if idx is not None:
            if idx.size == 0:
                raise ValueError("no spectra to average")
            if idx[0] < 0 or idx[-1] >= self.n_spectra:
                raise IndexError(f"spectrum indices must lie in 0..{self.n_spectra - 1}")
        shared = self.reader.shared_mz
        total = np.zeros(1 if shared is None else shared.size, dtype=np.float64)
        if shared is not None:
            grid = shared.astype(np.float64)

            def update(chunk: SpectrumChunk) -> None:
                total[:] += chunk.intensity.reshape(chunk.indices.size, -1).sum(0, np.float64)

        else:
            longest = self.reader.mz(int(np.argmax(self.index.mz_length)))
            lo, hi = self.mz_range
            span = max(hi - lo, 1e-9)
            spacing = float(np.median(np.diff(longest))) if longest.size > 1 else span / 1000
            spacing = max(spacing, span / MAX_MEAN_POINTS)
            grid = lo + spacing * np.arange(int(span / spacing) + 1)
            total = np.zeros(grid.size, dtype=np.float64)

            def update(chunk: SpectrumChunk) -> None:
                b = np.rint((chunk.mz - lo) / spacing).astype(np.int64)
                ok = (b >= 0) & (b < grid.size)
                total[:] += np.bincount(b[ok], weights=chunk.intensity[ok], minlength=grid.size)

        self._scan(update, idx, progress)
        count = self.n_spectra if idx is None else idx.size
        return grid.astype(np.float32), (total / max(count, 1)).astype(np.float32)

    # -- metadata ---------------------------------------------------------------------------
    @property
    def metadata(self) -> ImageMetadata:
        """User metadata: Subject ID and custom fields."""
        return load_yaml(ImageMetadata, self.sidecar.metadata)

    def save_metadata(self, metadata: ImageMetadata) -> None:
        """Persist user metadata.

        Parameters
        ----------
        metadata : ImageMetadata
            New metadata.
        """
        save_yaml(metadata, self.sidecar.metadata)

    # -- crop -------------------------------------------------------------------------------
    @property
    def crop(self) -> Crop | None:
        """The region of interest, or ``None`` for the whole image.

        Cropping never changes the file: it marks the part of the image that
        is shown and modelled. Coordinates (labels, registration) stay in the
        full image frame. A stored crop is clipped to the image.
        """
        if not self.sidecar.crop.exists():
            return None
        c = load_yaml(Crop, self.sidecar.crop)
        h, w = self.shape
        y0, x0, y1, x1 = min(c.y0, h - 1), min(c.x0, w - 1), min(c.y1, h), min(c.x1, w)
        if (y0, x0, y1, x1) == (0, 0, h, w):
            return None
        return Crop(y0=y0, x0=x0, y1=max(y1, y0 + 1), x1=max(x1, x0 + 1))

    def save_crop(self, crop: Crop | tuple[int, int, int, int] | None) -> None:
        """Set or clear the crop.

        Parameters
        ----------
        crop : Crop or tuple of int or None
            ``(y0, x0, y1, x1)`` with half-open bounds, or ``None`` for the
            whole image. A crop covering the whole image is stored as ``None``.
        """
        if crop is not None and not isinstance(crop, Crop):
            y0, x0, y1, x1 = crop
            crop = Crop(y0=y0, x0=x0, y1=y1, x1=x1)
        h, w = self.shape
        if crop is not None and (crop.y1 > h or crop.x1 > w):
            raise ValueError(f"crop {crop.y0, crop.x0, crop.y1, crop.x1} exceeds image {h, w}")
        if crop is None or (crop.y0, crop.x0, crop.y1, crop.x1) == (0, 0, h, w):
            self.sidecar.crop.unlink(missing_ok=True)
        else:
            save_yaml(crop, self.sidecar.crop)

    @property
    def crop_mask(self) -> np.ndarray:
        """Boolean ``(h, w)`` raster, ``True`` inside :attr:`crop` (everywhere without one)."""
        c = self.crop
        if c is None:
            return np.ones(self.shape, bool)
        out = np.zeros(self.shape, bool)
        out[c.slices] = True
        return out

    # -- labels -----------------------------------------------------------------------------
    @property
    def labels(self) -> np.ndarray:
        """Label raster, ``(h, w)`` uint8 of class ids.

        ``0`` (:data:`~imzdesk.BACKGROUND`) is the *Background* class and
        ``255`` (:data:`~imzdesk.UNLABELED`) marks pixels without a class. A
        stored raster whose shape does not match the image is ignored, as if
        nothing were labeled.
        """
        path = self.sidecar.labels
        if path.exists():
            arr = np.load(path, allow_pickle=False)
            if arr.shape == self.shape:
                return arr.astype(np.uint8, copy=False)
            log.warning("ignoring %s: shape %s != %s", path.name, arr.shape, self.shape)
        return np.full(self.shape, UNLABELED, dtype=np.uint8)

    @property
    def label_classes(self) -> list[LabelClass]:
        """The classes the label ids stand for; *Background* (id ``0``) is always one."""
        return load_yaml(LabelSet, self.sidecar.label_classes).classes

    def save_labels(
        self,
        labels: np.typing.ArrayLike,
        classes: list[LabelClass] | None = None,
    ) -> None:
        """Persist the label raster and, optionally, its classes.

        Parameters
        ----------
        labels : array-like of int, shape (h, w)
            Class ids: ``0`` for *Background*, ``255`` for unlabeled.
        classes : list of LabelClass, optional
            Replace the stored classes (*Background* is added when missing).
            When omitted the stored classes are kept.

        Raises
        ------
        ValueError
            If the shape is wrong, an id is out of range, or a used id has no
            class (when classes are given or already stored).
        """
        arr = np.asarray(labels)
        if arr.shape != self.shape:
            raise ValueError(f"labels shape {arr.shape} != image shape {self.shape}")
        if arr.size and (arr.min() < 0 or arr.max() > 255):
            raise ValueError("label ids must lie in 0..255")
        label_set = LabelSet(classes=classes) if classes is not None else None
        if label_set is not None:
            known = label_set.classes
        elif self.sidecar.label_classes.exists():
            known = self.label_classes
        else:
            known = None
        if known is not None:
            missing = set(np.unique(arr).tolist()) - {UNLABELED} - {c.id for c in known}
            if missing:
                raise ValueError(f"label ids without a class: {sorted(missing)}")
        save_array(arr.astype(np.uint8), self.sidecar.labels)
        if label_set is not None:
            save_yaml(label_set, self.sidecar.label_classes)

    def save_label_classes(self, classes: list[LabelClass]) -> None:
        """Persist the classes without touching the raster (e.g. to rename one).

        Parameters
        ----------
        classes : list of LabelClass
            New classes.
        """
        save_yaml(LabelSet(classes=classes), self.sidecar.label_classes)

    # -- optical images ---------------------------------------------------------------------
    def _load_links(self) -> list[OpticalLink]:
        path = self.sidecar.optical
        return load_yaml(OpticalLinks, path).links if path.exists() else []

    def _save_links(self, links: list[OpticalLink]) -> None:
        if links:
            save_yaml(OpticalLinks(links=links), self.sidecar.optical)
        else:
            self.sidecar.optical.unlink(missing_ok=True)

    def _absolute(self, link: OpticalLink) -> Path:
        return Path(os.path.normpath(self.path.parent / link.path))

    def _find(self, links: list[OpticalLink], which: LinkRef) -> int:
        """Index of the link ``which`` refers to; raises :class:`KeyError`."""
        if isinstance(which, LinkedOptical):
            which = which.link
        if isinstance(which, OpticalLink):
            which = which.id if which.id is not None else self._absolute(which)
        if isinstance(which, str):
            for i, link in enumerate(links):
                if link.id == which:
                    return i
        target = Path(os.path.normpath(self.path.parent / which))
        for i, link in enumerate(links):
            if self._absolute(link) == target:
                return i
        raise KeyError(f"{os.fspath(which)!r} is not linked to {self.name}")

    @property
    def optical_links(self) -> list[OpticalLink]:
        """The associated optical images as stored, most recently selected first."""
        return self._load_links()

    @property
    def opticals(self) -> list[LinkedOptical]:
        """Every associated optical image, most recently selected first.

        ``opticals[0]`` is the one last picked in the workbench, the one
        :attr:`optical`, :attr:`optical_mpp` and :attr:`transform` refer to.
        Each comes with its own registration.

        Examples
        --------
        >>> for linked in img.opticals:  # doctest: +SKIP
        ...     print(linked.path.name, linked.transform is not None)
        """
        return [LinkedOptical(self, link) for link in self._load_links()]

    @property
    def optical_link(self) -> OpticalLink | None:
        """The current optical image's link, as stored, or ``None``."""
        links = self._load_links()
        return links[0] if links else None

    @property
    def optical_path(self) -> Path | None:
        """Absolute path of the current optical image, or ``None``."""
        link = self.optical_link
        return self._absolute(link) if link is not None else None

    def _open_optical(self, path: Path) -> OpticalImage:
        image = self._opticals.get(path)
        if image is None:
            image = self._opticals[path] = open_optical(path)
        return image

    @property
    def optical(self) -> OpticalImage | None:
        """The current optical image, opened on first access, or ``None``."""
        path = self.optical_path
        return self._open_optical(path) if path is not None else None

    @property
    def optical_mpp(self) -> tuple[float, float] | None:
        """Current optical image's level-0 resolution: the stored override, else the file's own."""
        link = self.optical_link
        return LinkedOptical(self, link).mpp if link is not None else None

    def link_optical(
        self, path: str | os.PathLike, mpp: tuple[float, float] | None = None
    ) -> LinkedOptical:
        """Associate an optical image and make it the current one.

        An image already linked is moved to the front, keeping its
        registration; ``mpp`` replaces its resolution override. Other links
        and their registrations are kept.

        Parameters
        ----------
        path : path-like
            Optical image file.
        mpp : tuple of float, optional
            Resolution override ``(y_mpp, x_mpp)``.

        Returns
        -------
        LinkedOptical

        Raises
        ------
        FileNotFoundError
            If ``path`` is not a file.
        """
        target = Path(os.path.abspath(path))
        if not target.is_file():
            raise FileNotFoundError(target)
        links = self._load_links()
        try:
            link = links.pop(self._find(links, target))
            link = link.model_copy(update={"mpp": mpp})
        except KeyError:
            rel = Path(os.path.relpath(target, self.path.parent)).as_posix()
            link = OpticalLink(path=rel, mpp=mpp, id=_new_link_id(target, links))
        self._save_links([link, *links])
        return LinkedOptical(self, link)

    def select_optical(self, which: LinkRef) -> LinkedOptical:
        """Make an already linked optical image the current one.

        Parameters
        ----------
        which : LinkedOptical, OpticalLink, str or path-like
            The link, its id or the optical image's path.

        Returns
        -------
        LinkedOptical

        Raises
        ------
        KeyError
            If it is not linked.
        """
        links = self._load_links()
        link = links.pop(self._find(links, which))
        self._save_links([link, *links])
        return LinkedOptical(self, link)

    def unlink_optical(self, which: LinkRef | None = None) -> None:
        """Remove an optical image (default: the current one) and its registration.

        The next most recently selected one becomes current.

        Parameters
        ----------
        which : LinkedOptical, OpticalLink, str or path-like, optional
            The link, its id or the optical image's path.

        Raises
        ------
        KeyError
            If it is not linked.
        """
        links = self._load_links()
        if not links:
            if which is None:
                return
            raise KeyError(f"{which!r} is not linked to {self.name}")
        link = links.pop(0 if which is None else self._find(links, which))
        self.sidecar.registration(link).unlink(missing_ok=True)
        image = self._opticals.pop(self._absolute(link), None)
        if image is not None:
            image.close()
        self._save_links(links)

    # -- registration ----------------------------------------------------------------------
    @property
    def transform(self) -> AffineTransform | None:
        """Registration of the current optical image (level-0 pixels → MSI pixels), or ``None``."""
        link = self.optical_link
        return LinkedOptical(self, link).transform if link is not None else None

    def save_transform(
        self, transform: AffineTransform | None, which: LinkRef | None = None
    ) -> None:
        """Persist (or with ``None``, delete) the registration of an optical image.

        Parameters
        ----------
        transform : AffineTransform or None
            Optical level-0 pixels → MSI pixels.
        which : LinkedOptical, OpticalLink, str or path-like, optional
            The optical image registered; defaults to the current one.

        Raises
        ------
        KeyError
            If no optical image is linked, or ``which`` is not.
        """
        links = self._load_links()
        if not links:
            raise KeyError(f"no optical image is linked to {self.name}")
        link = links[0 if which is None else self._find(links, which)]
        path = self.sidecar.registration(link)
        if transform is None:
            path.unlink(missing_ok=True)
        else:
            transform.save(path)

    # -- resources -------------------------------------------------------------------------
    def close(self) -> None:
        """Release the memory map and the optical image. Safe to call more than once."""
        if self._reader is not None:
            self._reader.close()
            self._reader = None
        for image in self._opticals.values():
            image.close()
        self._opticals.clear()
