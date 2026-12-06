"""Cached per-image features: binned spectra, ion images and false RGB."""

from __future__ import annotations

import hashlib
import json
import logging

import numpy as np

from imzdesk import Image
from imzdesk.sidecar import atomic_write

from .cache import ImageCache
from .processing import RgbParams, normalize_rows, reduce_to_rgb

log = logging.getLogger(__name__)


def _digest(obj: object) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:10]


def _crop_key(image: Image) -> list[int] | None:
    c = image.crop
    return None if c is None else [c.y0, c.x0, c.y1, c.x1]


def binned(
    image: Image,
    cache: ImageCache,
    width: float = 1.0,
    mz_range: tuple[float, float] | None = None,
    progress=None,
) -> np.ndarray:
    """All spectra binned, memory-mapped from the cache (computed on first use).

    Returns
    -------
    numpy.memmap of float32, shape (n_spectra, n_bins)
        Read-only.
    """
    edges = image.bin_edges(width, mz_range)
    name = f"binned-{_digest([float(edges[0]), float(edges[-1]), int(edges.size)])}"
    path = cache.path(name, "npy")
    if path.exists():
        try:
            return np.load(path, mmap_mode="r")
        except Exception:
            log.warning("ignoring unreadable cache entry %s", path)
    shape = (image.n_spectra, edges.size - 1)

    def write(tmp) -> None:
        out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=shape)
        image.binned(width, mz_range, out=out, progress=progress)
        out.flush()
        del out

    try:
        atomic_write(path, write)
    except OSError as exc:  # read-only workspace: keep the result in memory
        log.warning("could not cache binned spectra of %s: %s", image.name, exc)
        return image.binned(width, mz_range, progress=progress)
    return np.load(path, mmap_mode="r")


def ion_image(image: Image, mz: float, tolerance: float) -> np.ndarray:
    """Summed intensity within ``mz ± tolerance`` as an ``(h, w)`` raster (``nan`` off-sample)."""
    if tolerance <= 0:
        raise ValueError("tolerance must be positive")
    values = image.binned(2 * tolerance, (mz - tolerance, mz + tolerance))[:, 0]
    return image.raster(values)


def false_rgb(
    image: Image,
    cache: ImageCache,
    params: RgbParams,
    progress=None,
    *,
    encoder=None,
    token: str | None = None,
    status=None,
) -> np.ndarray:
    """False-RGB rendering of an image, cached per parameter set and crop.

    Only pixels inside the crop are embedded (and set the colour scaling);
    everything else is black. With ``params.features`` naming a foundation
    model, its embeddings (computed and cached on first use, see
    :func:`ImzDeskLib.foundation.embeddings`) are reduced instead of binned
    spectra; ``encoder``, ``token`` and ``status`` (a callable taking a message
    for each stage) are passed on to it.

    Returns
    -------
    ndarray of uint8, shape (h, w, 3)
    """

    def report(f: float) -> None:
        if progress is not None:
            progress(min(1.0, f))

    dump = params.model_dump(mode="json")
    if params.features == "bins":
        del dump["features"]  # keeps keys of renderings made before embeddings existed
    else:
        from .foundation import MODELS, cache_name

        for k in ("bin_width", "mz_range", "normalization", "log"):
            del dump[k]
        dump["features"] = cache_name(MODELS[params.features])
    key = _digest({"params": dump, "crop": _crop_key(image)})

    def compute() -> np.ndarray:
        idx = image.select(image.crop_mask).indices
        if params.features == "bins":
            X = binned(image, cache, params.bin_width, params.mz_range, lambda f: report(0.5 * f))
            rows = normalize_rows(X[idx], params.normalization, log=params.log)
        else:
            from .foundation import embeddings

            X = embeddings(
                image, cache, params.features, encoder, lambda f: report(0.5 * f), token, status
            )
            rows = np.asarray(X[idx], dtype=np.float32)
        report(0.55)
        emb = reduce_to_rgb(
            rows,
            params.method,
            progress=lambda f: report(0.55 + 0.45 * f),
            **params.estimator_kwargs(),
        )
        values = np.zeros((image.n_spectra, 3), np.float32)
        values[idx] = emb
        out = np.zeros((*image.shape, 3), np.uint8)
        yx = image.coords
        out[yx[:, 0], yx[:, 1]] = np.round(values * 255).astype(np.uint8)
        return out

    return cache.array(f"rgb-{key}", compute)
