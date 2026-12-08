"""Probes: the spectra of picked regions, and the comparison of two regions.

A probe is a set of pixels painted with the probe brush; its spectrum is the
mean of their spectra. Two regions are compared bin by bin (a *volcano*):
the log2 ratio of their mean intensities against the significance of the
difference, from a Mann–Whitney U test with Benjamini–Hochberg correction.

Neighbouring pixels are not independent samples, so the p-values are
exploratory: they rank peaks, they do not prove a difference between tissues.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from imzdesk import Image

from .processing import Normalization, normalize

Progress = Callable[[float], None]

MAX_PIXELS = 5000
"""Pixels of a region used in a comparison; larger regions are sampled."""


def paint(
    mask: np.ndarray,
    start: tuple[float, float],
    end: tuple[float, float],
    diameter: float,
    pixel_size: tuple[float, float] = (1.0, 1.0),
) -> None:
    """Add to ``mask`` the pixels a round brush covers moving from ``start`` to ``end``.

    Parameters
    ----------
    mask : ndarray of bool, shape (h, w)
        Modified in place.
    start, end : (y, x)
        Brush centre in (fractional) pixel coordinates; pixel centres are integers.
    diameter : float
        In pixels along the finer axis. The brush covers the pixels whose
        centres it reaches, and always the pixels right under its centre, so a
        diameter of 1 paints single pixels.
    pixel_size : (y, x)
        Pixel size (any unit), so the brush stays round on anisotropic pixels.
    """
    h, w = mask.shape
    sy, sx = pixel_size
    unit = min(sy, sx)
    sy, sx = sy / unit, sx / unit
    a = np.asarray(start, np.float64)
    b = np.asarray(end, np.float64)
    r = diameter / 2
    y0 = max(int(np.floor(min(a[0], b[0]) - r / sy)), 0)
    y1 = min(int(np.ceil(max(a[0], b[0]) + r / sy)) + 1, h)
    x0 = max(int(np.floor(min(a[1], b[1]) - r / sx)), 0)
    x1 = min(int(np.ceil(max(a[1], b[1]) + r / sx)) + 1, w)
    if y0 < y1 and x0 < x1:
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
        d = (b - a) * (sy, sx)
        py, px = (yy - a[0]) * sy, (xx - a[1]) * sx
        length2 = float(d @ d)
        t = np.clip((py * d[0] + px * d[1]) / length2, 0, 1) if length2 > 0 else 0.0
        near = (py - t * d[0]) ** 2 + (px - t * d[1]) ** 2 <= r * r
        mask[y0:y1, x0:x1] |= near
    # the pixels under the centre's path, so thin strokes stay connected
    steps = int(np.ceil(np.abs(b - a).max() * 2)) + 1
    path = np.rint(a + np.linspace(0, 1, steps)[:, None] * (b - a)).astype(np.int64)
    inside = (path[:, 0] >= 0) & (path[:, 0] < h) & (path[:, 1] >= 0) & (path[:, 1] < w)
    mask[path[inside, 0], path[inside, 1]] = True


def region_indices(image: Image, pixels: np.ndarray) -> np.ndarray:
    """Spectrum indices of the pixels of ``pixels`` (``(h, w)`` bool) that have one."""
    idx = image.pixel_index[np.asarray(pixels, bool)]
    return np.sort(idx[idx >= 0])


def sample(indices: np.ndarray, max_pixels: int = MAX_PIXELS, seed: int = 0) -> np.ndarray:
    """At most ``max_pixels`` of ``indices``, drawn at random (reproducibly), sorted."""
    indices = np.asarray(indices, np.int64)
    if indices.size <= max_pixels:
        return indices
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(indices, max_pixels, replace=False))


def binned_rows(
    image: Image,
    indices: np.ndarray,
    width: float,
    cached: np.ndarray | None = None,
    progress: Progress | None = None,
) -> np.ndarray:
    """The spectra ``indices`` binned with bins ``width`` Da wide, ``(n, n_bins)`` float32.

    Rows of ``cached`` (every spectrum binned with the same width, e.g.
    memory-mapped from the image cache) are used when given; otherwise only
    these spectra are read.
    """
    indices = np.asarray(indices, np.int64)
    if cached is not None:
        return np.asarray(cached[indices], np.float32)
    return image.binned(width, indices=indices, progress=progress)


@dataclass
class Volcano:
    """Bin-by-bin comparison of region A with region B.

    Only bins with signal in either region are kept.

    Attributes
    ----------
    mz : ndarray
        Bin centres.
    log2_fc : ndarray
        log2 of mean intensity in A over that in B (positive: higher in A).
    p, q : ndarray
        Mann–Whitney U p-values, and Benjamini–Hochberg adjusted ones.
    mean_a, mean_b : ndarray
        Mean (normalised) intensities.
    n_a, n_b : int
        Pixels compared.
    """

    mz: np.ndarray
    log2_fc: np.ndarray
    p: np.ndarray
    q: np.ndarray
    mean_a: np.ndarray
    mean_b: np.ndarray
    n_a: int
    n_b: int

    def significant(self, alpha: float = 0.05, min_log2_fc: float = 1.0) -> np.ndarray:
        """Bins with ``q < alpha`` and ``|log2 FC| >= min_log2_fc``."""
        return (self.q < alpha) & (np.abs(self.log2_fc) >= min_log2_fc)

    def ranking(self) -> np.ndarray:
        """Bin order: most significant first, larger changes first among ties."""
        return np.lexsort((-np.abs(self.log2_fc), self.q))


def compare(
    a: np.ndarray, b: np.ndarray, mz: np.ndarray, normalization: Normalization = "tic"
) -> Volcano:
    """Compare the binned spectra of two regions.

    Parameters
    ----------
    a, b : ndarray of shape (n_a, n_bins), (n_b, n_bins)
        Binned spectra of the pixels of each region (see :func:`sample` to
        keep large regions manageable).
    mz : ndarray of shape (n_bins,)
        Bin centres.
    normalization : {"tic", "rms", "max", "none"}
        Applied to each spectrum first, so the comparison is of composition
        rather than of overall signal.

    Returns
    -------
    Volcano
    """
    from scipy.stats import false_discovery_control, mannwhitneyu

    if len(a) < 2 or len(b) < 2:
        raise ValueError("each region needs at least two pixels with spectra")
    a = normalize(a, normalization).astype(np.float64)
    b = normalize(b, normalization).astype(np.float64)
    keep = (a > 0).any(0) | (b > 0).any(0)
    a, b, mz = a[:, keep], b[:, keep], np.asarray(mz, np.float64)[keep]
    mean_a, mean_b = a.mean(0), b.mean(0)
    means = np.concatenate([mean_a, mean_b])
    positive = means[means > 0]
    # a pseudo-count keeps bins found in one region only on the chart, at a finite fold change
    eps = 1e-3 * float(np.median(positive)) if positive.size else 1.0
    log2_fc = np.log2((mean_a + eps) / (mean_b + eps))
    if mz.size:
        p = mannwhitneyu(a, b, axis=0, method="asymptotic").pvalue
        p = np.where(np.isfinite(p), p, 1.0)
        q = false_discovery_control(p, method="bh")
    else:
        p = q = np.zeros(0)
    return Volcano(mz, log2_fc, p, q, mean_a, mean_b, len(a), len(b))
