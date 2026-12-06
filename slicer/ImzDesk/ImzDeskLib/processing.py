"""Spectrum preprocessing and false-RGB rendering.

Everything here works on plain arrays; :mod:`ImzDeskLib.features` connects it
to images and their cache.
"""

from __future__ import annotations

import inspect
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Normalization = Literal["tic", "rms", "max", "none"]
NORMALIZATIONS: tuple[str, ...] = ("tic", "rms", "max", "none")
METHODS: tuple[str, ...] = ("pca", "tsne", "umap")
CHUNK = 20_000


def normalize(X: np.ndarray, method: Normalization = "tic", *, log: bool = False) -> np.ndarray:
    """Normalise each row (spectrum), optionally followed by ``log1p``.

    Parameters
    ----------
    X : ndarray of shape (n, n_features)
        Spectra; not modified.
    method : {"tic", "rms", "max", "none"}
        Divide each row by its total, root mean square or maximum.
    log : bool
        Apply ``log1p`` afterwards. TIC-normalised rows are first multiplied
        by 1e4 so the logarithm is not a no-op on their tiny values.

    Returns
    -------
    ndarray of float32, same shape
    """
    if method not in NORMALIZATIONS:
        raise ValueError(f"unknown normalization {method!r}")
    X = np.array(X, dtype=np.float32, copy=True)
    if method != "none":
        if method == "tic":
            norm = np.abs(X).sum(axis=1, keepdims=True)
        elif method == "rms":
            norm = np.sqrt((X**2).mean(axis=1, keepdims=True))
        else:
            norm = np.abs(X).max(axis=1, keepdims=True)
        norm[norm == 0] = 1
        X /= norm
    if log:
        scale = 1e4 if method == "tic" else 1.0
        X = np.log1p(np.maximum(X * scale, 0))
    return X


def normalize_rows(
    X: np.ndarray, method: Normalization = "tic", *, log: bool = False
) -> np.ndarray:
    """:func:`normalize` in chunks, so a memory-mapped ``X`` is read piecewise."""
    out = np.empty(X.shape, np.float32)
    for s in range(0, X.shape[0], CHUNK):
        out[s : s + CHUNK] = normalize(np.asarray(X[s : s + CHUNK]), method, log=log)
    return out


def percentile_scale(values: np.ndarray, clip: tuple[float, float] = (1.0, 99.0)) -> np.ndarray:
    """Scale values to ``[0, 1]`` between two percentiles; ``nan`` stays ``nan``."""
    v = np.asarray(values, dtype=np.float32)
    finite = v[np.isfinite(v)]
    if finite.size == 0:
        return np.full(v.shape, np.nan, np.float32)
    lo, hi = np.percentile(finite, clip)
    span = hi - lo if hi > lo else 1.0
    return np.clip((v - lo) / span, 0, 1).astype(np.float32)


def apply_lut(
    values: np.ndarray, lut: np.ndarray, clip: tuple[float, float] = (1.0, 99.0)
) -> np.ndarray:
    """Colour a scalar raster with a lookup table.

    Parameters
    ----------
    values : ndarray of shape (h, w)
        Scalars; ``nan`` marks pixels without data.
    lut : ndarray of shape (n, 3)
        Colours in ``[0, 1]`` or ``0..255``, low to high.
    clip : tuple of float
        Percentiles mapped to the ends of the table.

    Returns
    -------
    ndarray of uint8, shape (h, w, 3)
        Black where ``values`` is ``nan``.
    """
    lut = np.asarray(lut, dtype=np.float32)
    if lut.max(initial=0) <= 1:
        lut = lut * 255
    scaled = percentile_scale(values, clip)
    valid = np.isfinite(scaled)
    idx = np.zeros(scaled.shape, np.int64)
    idx[valid] = np.round(scaled[valid] * (len(lut) - 1)).astype(np.int64)
    out = lut[idx].round().astype(np.uint8)
    out[~valid] = 0
    return out


class RgbParams(BaseModel):
    """Parameters of a false-RGB rendering; saved as presets.

    Attributes
    ----------
    method : {"pca", "tsne", "umap"}
        Dimension reduction to three channels.
    features : {"bins", "ostanes", "dreams"}
        What is reduced: binned spectra, or the embeddings of a foundation
        model (:data:`ImzDeskLib.foundation.MODELS`), which ignore the binning
        and normalisation settings.
    bin_width : float
        m/z bin width in Da.
    mz_range : tuple of float or None
        Bin range; ``None`` uses the image's own range.
    normalization : {"tic", "rms", "max", "none"}
        Spectrum normalisation before embedding.
    log : bool
        ``log1p`` after normalisation.
    n_sample : int
        At most this many pixels are used to fit the embedding.
    perplexity : float
        t-SNE perplexity.
    n_neighbors : int
        UMAP neighbourhood size.
    min_dist : float
        UMAP minimum distance.
    clip : tuple of float
        Percentiles of every channel mapped to 0 and 255.
    seed : int
        Random seed.
    """

    model_config = ConfigDict(extra="ignore")

    method: Literal["pca", "tsne", "umap"] = "pca"
    features: Literal["bins", "ostanes", "dreams"] = "bins"
    bin_width: float = Field(default=1.0, gt=0)
    mz_range: tuple[float, float] | None = None
    normalization: Normalization = "tic"
    log: bool = False
    n_sample: int = Field(default=20_000, ge=100)
    perplexity: float = Field(default=30.0, gt=0)
    n_neighbors: int = Field(default=15, ge=2)
    min_dist: float = Field(default=0.1, ge=0)
    clip: tuple[float, float] = (1.0, 99.0)
    seed: int = 0

    @model_validator(mode="after")
    def _check(self) -> RgbParams:
        if self.mz_range is not None and self.mz_range[1] <= self.mz_range[0]:
            raise ValueError("m/z range must be increasing")
        if not 0 <= self.clip[0] < self.clip[1] <= 100:
            raise ValueError("clip percentiles must satisfy 0 <= low < high <= 100")
        return self

    def estimator_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :func:`reduce_to_rgb`."""
        return {
            "n_sample": self.n_sample,
            "clip": self.clip,
            "random_state": self.seed,
            "perplexity": self.perplexity,
            "n_neighbors": self.n_neighbors,
            "min_dist": self.min_dist,
        }


def _accepted(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    names = set(inspect.signature(cls.__init__).parameters) - {
        "self",
        "n_components",
        "random_state",
    }
    return {k: v for k, v in kwargs.items() if k in names}


def umap_available() -> bool:
    """Whether ``umap-learn`` can be imported."""
    try:
        import umap  # noqa: F401
    except ImportError:
        return False
    return True


def reduce_to_rgb(
    X: np.ndarray,
    method: str = "pca",
    *,
    n_sample: int = 20_000,
    n_pre_pca: int = 50,
    clip: tuple[float, float] = (1.0, 99.0),
    random_state: int = 0,
    progress=None,
    **kwargs: Any,
) -> np.ndarray:
    """Embed rows of ``X`` into three dimensions scaled to ``[0, 1]``.

    For more than ``n_sample`` rows a random subsample is fitted and the rest
    mapped with the fitted model (PCA, UMAP) or by distance-weighted
    5-nearest-neighbour regression in the pre-reduced space (t-SNE, which has
    no transform). t-SNE and UMAP first reduce the features to ``n_pre_pca``
    principal components. Arguments an estimator does not accept are ignored,
    so one parameter set serves every method.

    Returns
    -------
    ndarray of float32, shape (n, 3)
    """
    from sklearn.decomposition import PCA

    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    if n < 4:
        raise ValueError("need at least 4 pixels")

    def report(f: float) -> None:
        if progress is not None:
            progress(f)

    rng = np.random.default_rng(random_state)
    sample = np.sort(rng.choice(n, size=n_sample, replace=False)) if n > n_sample else None
    fit_rows = X if sample is None else X[sample]

    if method == "pca":
        pca = PCA(n_components=min(3, *X.shape), random_state=random_state)
        pca.fit(fit_rows)
        emb = pca.transform(X)
    else:
        k = min(n_pre_pca, X.shape[1], fit_rows.shape[0])
        pre = PCA(n_components=k, random_state=random_state).fit(fit_rows)
        Z = pre.transform(X).astype(np.float32)
        Zfit = Z if sample is None else Z[sample]
        report(0.2)
        if method == "tsne":
            from sklearn.manifold import TSNE
            from sklearn.neighbors import KNeighborsRegressor

            kw = _accepted(TSNE, kwargs)
            perplexity = min(kw.pop("perplexity", 30.0), (Zfit.shape[0] - 1) / 3)
            tsne = TSNE(
                n_components=3,
                perplexity=perplexity,
                init="pca",
                method="barnes_hut",
                random_state=random_state,
                **kw,
            )
            fitted = tsne.fit_transform(Zfit)
            if sample is None:
                emb = fitted
            else:
                knn = KNeighborsRegressor(n_neighbors=5, weights="distance").fit(Zfit, fitted)
                emb = knn.predict(Z)
                emb[sample] = fitted
        else:
            import umap

            reducer = umap.UMAP(
                n_components=3, random_state=random_state, **_accepted(umap.UMAP, kwargs)
            )
            fitted = reducer.fit_transform(Zfit)
            emb = fitted if sample is None else reducer.transform(Z)
            if sample is not None:
                emb[sample] = fitted
    if emb.shape[1] < 3:
        emb = np.hstack([emb, np.zeros((n, 3 - emb.shape[1]))])
    report(1.0)
    return np.stack([percentile_scale(emb[:, c], clip) for c in range(3)], axis=1)
