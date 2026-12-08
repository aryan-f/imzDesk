"""Cached per-image features: binned spectra, ion images and false RGB."""

from __future__ import annotations

import hashlib
import json
import logging

import numpy as np

from imzdesk import Image
from imzdesk.sidecar import atomic_write

from .cache import ImageCache
from .processing import RgbParams, colorize, normalize_rows, reduce, sample_rows

log = logging.getLogger(__name__)


def _digest(obj: object) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:10]


def _crop_key(image: Image) -> list[int] | None:
    """The cropped box, ``None`` when it is the whole image."""
    c = image.crop
    if c is None:
        return None
    h, w = image.shape
    box = [c.y0, c.x0, min(c.y1, h), min(c.x1, w)]
    return None if box == [0, 0, h, w] else box


def _edges_key(edges: np.ndarray) -> list:
    return [float(edges[0]), float(edges[-1]), int(edges.size)]


def _binned_path(cache: ImageCache, edges: np.ndarray):
    return cache.path(f"binned-{_digest(_edges_key(edges))}", "npy")


def cached_binned(
    image: Image,
    cache: ImageCache,
    width: float = 1.0,
    mz_range: tuple[float, float] | None = None,
) -> np.ndarray | None:
    """The binned spectra of :func:`binned` if they are cached already, else ``None``."""
    path = _binned_path(cache, image.bin_edges(width, mz_range))
    if path.exists():
        try:
            return np.load(path, mmap_mode="r")
        except Exception:
            log.warning("ignoring unreadable cache entry %s", path)
    return None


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
    found = cached_binned(image, cache, width, mz_range)
    if found is not None:
        return found
    edges = image.bin_edges(width, mz_range)
    path = _binned_path(cache, edges)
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

    The reduction (the slow part with t-SNE and UMAP) is cached on its own, so
    changing only the colouring (clustering, clip) reuses it. Keys hold only
    what changes a result: the features (bin edges, normalisation, or the
    model), the settings of the chosen method and clustering, and the crop.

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

    if params.features == "bins":
        features = {
            "bins": _edges_key(image.bin_edges(params.bin_width, params.mz_range)),
            "normalization": params.normalization,
            "log": params.log,
        }
    else:
        from .foundation import MODELS, cache_name

        features = {"model": cache_name(MODELS[params.features])}
    idx = image.select(image.crop_mask).indices
    reduced_key = _digest(
        {
            "features": features,
            "reduction": params.reduction_dump(len(idx)),
            "crop": _crop_key(image),
        }
    )
    key = _digest({"reduced": reduced_key, "colour": params.colour_dump()})

    def compute() -> np.ndarray:
        def reduced() -> np.ndarray:
            if params.features == "bins":
                X = binned(
                    image, cache, params.bin_width, params.mz_range, lambda f: report(0.5 * f)
                )
                rows = normalize_rows(X[idx], params.normalization, log=params.log)
            else:
                from .foundation import embeddings

                X = embeddings(
                    image, cache, params.features, encoder, lambda f: report(0.5 * f), token, status
                )
                rows = np.asarray(X[idx], dtype=np.float32)
            report(0.55)
            emb, _sample = reduce(
                rows,
                params.method,
                params.n_components,
                progress=lambda f: report(0.55 + 0.4 * f),
                **params.reduce_kwargs(),
            )
            return emb

        emb = cache.array(f"reduced-{reduced_key}", reduced)
        sample = sample_rows(emb.shape[0], params.n_sample, params.seed)
        colours = colorize(emb, sample=sample, **params.colorize_kwargs())
        report(1.0)
        values = np.zeros((image.n_spectra, 3), np.float32)
        values[idx] = colours
        out = np.zeros((*image.shape, 3), np.uint8)
        yx = image.coords
        out[yx[:, 0], yx[:, 1]] = np.round(values * 255).astype(np.uint8)
        return out

    return cache.array(f"rgb-{key}", compute)
