"""Cached per-image features: binned spectra, ion images, false RGB and thumbnails."""

from __future__ import annotations

import hashlib
import io
import json
import logging

import numpy as np
from PIL import Image as PILImage
from pydantic import BaseModel, ConfigDict, Field

from imzdesk import Image
from imzdesk.sidecar import atomic_write

from .cache import ImageCache, tic_values
from .processing import RgbParams, apply_lut, normalize_rows, reduce_to_rgb

log = logging.getLogger(__name__)

THUMB_SIDE = 96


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


def false_rgb(image: Image, cache: ImageCache, params: RgbParams, progress=None) -> np.ndarray:
    """False-RGB rendering of an image, cached per parameter set and crop.

    Only pixels inside the crop are embedded (and set the colour scaling);
    everything else is black.

    Returns
    -------
    ndarray of uint8, shape (h, w, 3)
    """

    def report(f: float) -> None:
        if progress is not None:
            progress(min(1.0, f))

    key = _digest({"params": params.model_dump(mode="json"), "crop": _crop_key(image)})

    def compute() -> np.ndarray:
        X = binned(image, cache, params.bin_width, params.mz_range, lambda f: report(0.5 * f))
        idx = image.select(image.crop_mask).indices
        rows = normalize_rows(X[idx], params.normalization, log=params.log)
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


class ThumbnailSpec(BaseModel):
    """How workspace thumbnails are rendered (stored in the workspace settings).

    Attributes
    ----------
    mode : {"tic", "rgb"}
        TIC heatmap or false RGB.
    cmap : str
        Colormap of TIC thumbnails.
    rgb : RgbParams or None
        A copy of the false-RGB preset (presets themselves are per user).
    name : str
        Display name, e.g. the preset's.
    """

    model_config = ConfigDict(extra="ignore")

    mode: str = Field(default="tic", pattern="^(tic|rgb)$")
    cmap: str = "Inferno"
    rgb: RgbParams | None = None
    name: str = "TIC"


def thumbnail(
    image: Image,
    cache: ImageCache,
    spec: ThumbnailSpec,
    lut: np.ndarray | None = None,
    side: int = THUMB_SIDE,
) -> bytes:
    """PNG thumbnail of an image (cropped, with square physical pixels), cached.

    Parameters
    ----------
    lut : ndarray of shape (n, 3), optional
        Colours of the TIC colormap; greys when omitted.
    """
    rgb_mode = spec.mode == "rgb" and spec.rgb is not None
    key = _digest(
        {
            "spec": spec.model_dump(mode="json") if rgb_mode else ["tic", spec.cmap],
            "crop": _crop_key(image),
            "side": side,
        }
    )
    path = cache.path(f"thumb-{key}", "png")
    if path.exists():
        return path.read_bytes()
    if rgb_mode:
        rgb = false_rgb(image, cache, spec.rgb)
    else:
        tic = image.raster(tic_values(image, cache))
        tic[~image.crop_mask] = np.nan
        rgb = apply_lut(tic, lut if lut is not None else np.linspace([0, 0, 0], [1, 1, 1], 256))
    crop = image.crop
    if crop is not None:
        rgb = rgb[crop.slices]
    h, w = rgb.shape[:2]
    ym, xm = image.mpp or (1.0, 1.0)
    scale = side / max(h * ym, w * xm)
    size = (max(1, round(w * xm * scale)), max(1, round(h * ym * scale)))
    pil = PILImage.fromarray(np.ascontiguousarray(rgb), "RGB").resize(
        size, PILImage.Resampling.NEAREST
    )
    buf = io.BytesIO()
    pil.save(buf, "PNG", optimize=True)
    data = buf.getvalue()
    try:
        atomic_write(path, lambda tmp: tmp.write_bytes(data))
    except OSError as exc:
        log.warning("could not cache thumbnail of %s: %s", image.name, exc)
    return data
