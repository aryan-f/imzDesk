"""Magic wand selection, like Photoshop's, on spectra or on displayed values."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def cosine_similarity_map(
    X: np.ndarray, pixel_index: np.ndarray, seed: tuple[int, int], chunk: int = 50_000
) -> np.ndarray:
    """Cosine similarity of every pixel's spectrum to the spectrum at ``seed``.

    Parameters
    ----------
    X : ndarray of shape (n_spectra, n_features)
        One feature vector per spectrum (e.g. 1-Da bins); may be memory-mapped.
    pixel_index : ndarray of int, shape (h, w)
        Spectrum index per pixel, ``-1`` where there is none.
    seed : tuple of int
        ``(y, x)`` of the reference pixel.

    Returns
    -------
    ndarray of float32, shape (h, w)
        Similarity in ``[-1, 1]``; ``nan`` where there is no spectrum.

    Raises
    ------
    ValueError
        If the seed pixel has no spectrum.
    """
    i = int(pixel_index[seed])
    if i < 0:
        raise ValueError(f"no spectrum at {seed}")
    ref = np.asarray(X[i], dtype=np.float32)
    ref = ref / (np.linalg.norm(ref) or 1.0)
    sim = np.empty(X.shape[0], np.float32)
    for s in range(0, X.shape[0], chunk):
        block = np.asarray(X[s : s + chunk], dtype=np.float32)
        norms = np.linalg.norm(block, axis=1)
        sim[s : s + chunk] = (block @ ref) / np.where(norms == 0, 1.0, norms)
    out = np.full(pixel_index.shape, np.nan, np.float32)
    valid = pixel_index >= 0
    out[valid] = sim[pixel_index[valid]]
    return out


def region(
    mask: np.ndarray,
    seed: tuple[int, int],
    *,
    contiguous: bool = True,
    connectivity: int = 1,
    allowed: np.ndarray | None = None,
) -> np.ndarray:
    """Restrict a candidate mask to ``allowed`` and, optionally, to the seed's region.

    The seed itself is always selected (if allowed).
    """
    mask = np.array(mask, dtype=bool, copy=True)
    mask[seed] = True
    if allowed is not None:
        mask &= allowed
        if not mask[seed]:
            return mask
    if not contiguous:
        return mask
    structure = ndimage.generate_binary_structure(2, connectivity)
    labels, _ = ndimage.label(mask, structure=structure)
    return labels == labels[seed]


def spectral_wand(
    X: np.ndarray,
    pixel_index: np.ndarray,
    seed: tuple[int, int],
    threshold: float = 0.9,
    **kwargs,
) -> np.ndarray:
    """Pixels whose spectra have a cosine similarity of at least ``threshold`` to the seed's.

    Keyword arguments go to :func:`region`.
    """
    sim = cosine_similarity_map(X, pixel_index, seed)
    return region(np.nan_to_num(sim, nan=-2.0) >= threshold, seed, **kwargs)


def intensity_wand(
    values: np.ndarray, seed: tuple[int, int], tolerance: float = 0.1, **kwargs
) -> np.ndarray:
    """Pixels whose displayed value is within ``tolerance`` of the seed's.

    Parameters
    ----------
    values : ndarray of shape (h, w) or (h, w, c)
        Displayed scalars or colours; ``nan`` never matches.
    tolerance : float
        Fraction of the value range (of the 1–99th percentiles), in ``[0, 1]``.
        With colours, the largest channel difference counts.

    Keyword arguments go to :func:`region`.
    """
    v = np.asarray(values, dtype=np.float32)
    if v.ndim == 2:
        v = v[..., None]
    finite = v[np.isfinite(v).all(axis=-1)]
    if finite.size:
        lo, hi = np.percentile(finite, [1, 99])
        span = float(hi - lo) or 1.0
    else:
        span = 1.0
    diff = np.abs(v - v[seed]).max(axis=-1) / span
    return region(np.nan_to_num(diff, nan=np.inf) <= tolerance, seed, **kwargs)
