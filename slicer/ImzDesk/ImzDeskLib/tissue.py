"""Tissue detection: which MSI pixels show bare glass in the registered optical image.

Stained tissue is coloured and bare glass is not, so the colour saturation of
the optical image separates them. The threshold is found with Otsu's method on
an overview of the whole slide, which always shows plenty of both, then
applied to the optical image sampled on a fine grid inside every MSI pixel
(through the registration). A pixel is tissue as soon as
:data:`TISSUE_COVERAGE` of its samples are: a pixel only partly on tissue
still holds its ions, so mixed pixels lean towards tissue.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from imzdesk.optical import OpticalImage
from imzdesk.spatial import AffineTransform

SAMPLES = 4
"""Samples per side of an MSI pixel (16 per pixel)."""

TISSUE_COVERAGE = 0.25
"""Fraction of a pixel's samples on tissue that makes it tissue rather than background."""

OVERVIEW_SIDE = 2048
"""Longest side of the slide overview the threshold is computed on."""

CHUNK_ROWS = 64


def saturation(rgb: np.ndarray) -> np.ndarray:
    """HSV saturation, ``(max − min) / max`` of the channels, in ``[0, 1]`` (0 for black)."""
    rgb = np.asarray(rgb, dtype=np.float32)
    hi = rgb.max(axis=-1)
    lo = rgb.min(axis=-1)
    out = np.zeros(hi.shape, np.float32)
    np.divide(hi - lo, hi, out=out, where=hi > 0)
    return out


def otsu_threshold(values: np.ndarray, bins: int = 256) -> float:
    """Otsu's threshold of values in ``[0, 1]``: the split maximising between-class variance."""
    hist, edges = np.histogram(np.asarray(values).ravel(), bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centers)
    total = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean0 = m0 / w0
        mean1 = (total - m0) / w1
        between = w0 * w1 * (mean0 - mean1) ** 2
    between = np.nan_to_num(between[:-1])
    if not between.any():  # a single colour: nothing to split
        return float(edges[-1])
    # the variance is flat across empty bins between the modes: split in the middle
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    return float((edges[best[0] + 1] + edges[best[-1] + 1]) / 2)


def slide_threshold(optical: OpticalImage) -> float:
    """Saturation threshold between glass and tissue, from an overview of the slide."""
    level = next(
        (i for i, s in enumerate(optical.level_shapes) if max(s) <= OVERVIEW_SIDE),
        optical.n_levels - 1,
    )
    h, w = optical.level_shapes[level]
    return otsu_threshold(saturation(optical.read_region(0, 0, h, w, level=level)))


def sample_on_msi(
    optical: OpticalImage,
    transform: AffineTransform,
    shape: tuple[int, int],
    samples: int = SAMPLES,
    progress: Callable[[float], None] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The optical image sampled at ``samples × samples`` points inside every MSI pixel.

    The pyramid level read is the coarsest one whose pixels are no larger than
    the spacing of the samples; colours are interpolated bilinearly.

    Parameters
    ----------
    optical : OpticalImage
        The optical image.
    transform : AffineTransform
        Registration, optical level-0 ``(y, x)`` → MSI ``(y, x)``.
    shape : tuple of int
        MSI raster shape ``(height, width)``.
    samples : int
        Samples per side of a pixel.
    progress : callable, optional
        Called with the fraction done.

    Returns
    -------
    colours : ndarray of uint8, shape (height, width, samples², 3)
    inside : ndarray of bool, shape (height, width, samples²)
        Whether each sample falls on the optical image.
    """
    from scipy.ndimage import map_coordinates

    h, w = shape
    inv = transform.inverse().matrix
    # optical level-0 pixels covered by one MSI pixel along each MSI axis
    step = min(np.hypot(*inv[:2, 0]), np.hypot(*inv[:2, 1])) / samples
    level = optical.best_level(max(step, 1.0))
    h0, w0 = optical.shape
    lh, lw = optical.level_shapes[level]
    down = np.array([h0 / lh, w0 / lw])

    n = samples * samples
    colours = np.zeros((h, w, n, 3), np.uint8)
    inside = np.zeros((h, w, n), bool)
    offsets = (np.arange(samples) + 0.5) / samples - 0.5
    for r0 in range(0, h, CHUNK_ROWS):
        r1 = min(r0 + CHUNK_ROWS, h)
        ys = np.arange(r0, r1, dtype=np.float64)[:, None, None, None] + offsets[:, None]
        xs = np.arange(w, dtype=np.float64)[None, :, None, None] + offsets[None, :]
        ys, xs = np.broadcast_arrays(ys, xs)  # (rows, w, samples, samples)
        msi = np.stack([ys.ravel(), xs.ravel()], axis=1)
        p0 = msi @ inv[:2, :2].T + inv[:2, 2]
        p = (p0 + 0.5) / down - 0.5  # level pixel coordinates
        ok = (p[:, 0] >= -0.5) & (p[:, 0] <= lh - 0.5) & (p[:, 1] >= -0.5) & (p[:, 1] <= lw - 0.5)
        rows = slice(r0, r1)
        inside[rows] = ok.reshape(r1 - r0, w, n)
        if ok.any():
            y0, x0 = np.floor(p[ok].min(axis=0)).astype(int) - 1
            y1, x1 = np.ceil(p[ok].max(axis=0)).astype(int) + 2
            y0, x0 = max(y0, 0), max(x0, 0)
            y1, x1 = min(y1, lh), min(x1, lw)
            region = optical.read_region(int(y0), int(x0), int(y1 - y0), int(x1 - x0), level=level)
            coords = (p - [y0, x0]).T
            chunk = np.empty((p.shape[0], 3), np.uint8)
            for c in range(3):
                chunk[:, c] = np.clip(
                    np.round(map_coordinates(region[..., c], coords, order=1, mode="nearest")),
                    0,
                    255,
                )
            chunk[~ok] = 0
            colours[rows] = chunk.reshape(r1 - r0, w, n, 3)
        if progress is not None:
            progress(r1 / h)
    return colours, inside


def background_mask(
    optical: OpticalImage,
    transform: AffineTransform,
    shape: tuple[int, int],
    progress: Callable[[float], None] | None = None,
) -> np.ndarray:
    """MSI pixels that show bare glass in the optical image.

    A pixel is background when less than :data:`TISSUE_COVERAGE` of its
    samples on the optical image are tissue, wherever it lies (glass enclosed
    by tissue included). Pixels mostly off the optical image are never
    background: nothing is known about them.

    Returns
    -------
    ndarray of bool, shape (height, width)
    """

    def report(f: float) -> None:
        if progress is not None:
            progress(f)

    threshold = slide_threshold(optical)
    report(0.2)
    colours, inside = sample_on_msi(
        optical, transform, shape, progress=lambda f: report(0.2 + 0.8 * f)
    )
    known = inside.sum(axis=-1)
    tissue = ((saturation(colours) > threshold) & inside).sum(axis=-1)
    return (known >= inside.shape[-1] / 2) & (tissue < TISSUE_COVERAGE * known)
