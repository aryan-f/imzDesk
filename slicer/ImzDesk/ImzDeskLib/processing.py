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
CLUSTERINGS: tuple[str, ...] = ("none", "kmeans", "gmm", "hdbscan")
TSNE_MAX_COMPONENTS = 3  # Barnes-Hut t-SNE; the exact method is quadratic in the pixels
CHUNK = 20_000

CLUSTER_COLORS = (
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B", "#E377C2",
    "#BCBD22", "#17BECF", "#AEC7E8", "#FFBB78", "#98DF8A", "#FF9896", "#C5B0D5",
    "#C49C94", "#F7B6D2", "#DBDB8D", "#9EDAE5",
)  # fmt: skip
"""Colours of clusters, largest cluster first; further ones are spread around the hue circle."""
NOISE_COLOR = (0.3, 0.3, 0.3)
"""Colour of pixels HDBSCAN leaves out of every cluster."""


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

    A rendering has three stages: the features of every pixel (binned spectra
    or foundation-model embeddings), a dimension reduction, and optionally a
    clustering of the reduced pixels. Without clustering the first three
    reduced dimensions are shown as red, green and blue; with it, every
    cluster gets its own colour.

    Attributes
    ----------
    method : {"pca", "tsne", "umap"}
        Dimension reduction.
    n_components : int
        Dimensions the features are reduced to (at most 3 for t-SNE).
    clustering : {"none", "kmeans", "gmm", "hdbscan"}
        Clustering of the reduced pixels: k-means, a Gaussian mixture or
        HDBSCAN (which finds the number of clusters itself and may leave
        pixels out as noise).
    n_clusters : int
        Clusters for k-means and the Gaussian mixture.
    min_cluster_size : int
        Smallest cluster HDBSCAN keeps, in fitted pixels.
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
        Percentiles of every channel mapped to 0 and 255 (without clustering).
    seed : int
        Random seed.
    """

    model_config = ConfigDict(extra="ignore")

    method: Literal["pca", "tsne", "umap"] = "pca"
    n_components: int = Field(default=3, ge=2, le=50)
    clustering: Literal["none", "kmeans", "gmm", "hdbscan"] = "none"
    n_clusters: int = Field(default=8, ge=2, le=100)
    min_cluster_size: int = Field(default=50, ge=2)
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
        if self.method == "tsne" and self.n_components > TSNE_MAX_COMPONENTS:
            raise ValueError(f"t-SNE reduces to at most {TSNE_MAX_COMPONENTS} dimensions")
        return self

    def reduction_dump(self, n_rows: int | None = None) -> dict[str, Any]:
        """The parameters that change the reduction of ``n_rows`` pixels (not the
        features or the colouring), for cache keys.

        Settings of the other methods are left out, and so is ``n_sample`` when
        every pixel is fitted anyway.
        """
        sampled = n_rows is None or n_rows > self.n_sample
        dump: dict[str, Any] = {
            "method": self.method,
            "n_components": self.n_components,
            "n_sample": self.n_sample if sampled else None,
            "seed": self.seed,
        }
        if self.method == "tsne":
            dump["perplexity"] = self.perplexity
        elif self.method == "umap":
            dump.update(n_neighbors=self.n_neighbors, min_dist=self.min_dist)
        return dump

    def colour_dump(self) -> dict[str, Any]:
        """The parameters that change how reduced pixels are coloured, for cache keys."""
        if self.clustering == "none":
            return {"clustering": "none", "clip": list(self.clip)}
        if self.clustering == "hdbscan":  # deterministic
            return {"clustering": "hdbscan", "min_cluster_size": self.min_cluster_size}
        return {"clustering": self.clustering, "n_clusters": self.n_clusters, "seed": self.seed}

    def reduce_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :func:`reduce` (besides the method and dimensions)."""
        return {
            "n_sample": self.n_sample,
            "random_state": self.seed,
            "perplexity": self.perplexity,
            "n_neighbors": self.n_neighbors,
            "min_dist": self.min_dist,
        }

    def colorize_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :func:`colorize`."""
        return {
            "clip": self.clip,
            "random_state": self.seed,
            "clustering": self.clustering,
            "n_clusters": self.n_clusters,
            "min_cluster_size": self.min_cluster_size,
        }

    def estimator_kwargs(self) -> dict[str, Any]:
        """Keyword arguments for :func:`reduce_to_rgb`."""
        return {
            "n_sample": self.n_sample,
            "clip": self.clip,
            "random_state": self.seed,
            "perplexity": self.perplexity,
            "n_neighbors": self.n_neighbors,
            "min_dist": self.min_dist,
            "n_components": self.n_components,
            "clustering": self.clustering,
            "n_clusters": self.n_clusters,
            "min_cluster_size": self.min_cluster_size,
        }


def _accepted(cls: type, kwargs: dict[str, Any]) -> dict[str, Any]:
    names = set(inspect.signature(cls.__init__).parameters) - {
        "self",
        "n_components",
        "random_state",
    }
    return {k: v for k, v in kwargs.items() if k in names}


def _umap_pins(cls: type) -> dict[str, Any]:
    """Settings that keep UMAP's results the same across umap-learn releases (and
    so the cached reductions valid): the layout of 0.5, which later releases stop
    using by default, and one thread, which a seed implies anyway."""
    names = inspect.signature(cls.__init__).parameters
    pins = {"compatibility_layout": True, "n_jobs": 1}
    return {k: v for k, v in pins.items() if k in names}


def umap_available() -> bool:
    """Whether ``umap-learn`` can be imported."""
    try:
        import umap  # noqa: F401
    except ImportError:
        return False
    return True


def sample_rows(n: int, n_sample: int, random_state: int = 0) -> np.ndarray | None:
    """The rows :func:`reduce` fits when there are more than ``n_sample``, sorted
    (``None``: all of them)."""
    if n <= n_sample:
        return None
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n, size=n_sample, replace=False))


def reduce(
    X: np.ndarray,
    method: str = "pca",
    n_components: int = 3,
    *,
    n_sample: int = 20_000,
    n_pre_pca: int = 50,
    random_state: int = 0,
    progress=None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Reduce the rows of ``X`` to ``n_components`` dimensions.

    For more than ``n_sample`` rows a random subsample is fitted and the rest
    mapped with the fitted model (PCA, UMAP) or by distance-weighted
    5-nearest-neighbour regression in the pre-reduced space (t-SNE, which has
    no transform). t-SNE and UMAP first reduce the features to ``n_pre_pca``
    principal components. Arguments an estimator does not accept are ignored,
    so one parameter set serves every method.

    Returns
    -------
    embedding : ndarray of float32, shape (n, k)
        ``k`` is ``n_components``, or fewer when PCA has fewer features or rows.
    sample : ndarray of int or None
        Rows that were fitted, or ``None`` for all of them.
    """
    from sklearn.decomposition import PCA

    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}")
    if method == "tsne" and n_components > TSNE_MAX_COMPONENTS:
        raise ValueError(f"t-SNE reduces to at most {TSNE_MAX_COMPONENTS} dimensions")
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    if n < 4:
        raise ValueError("need at least 4 pixels")

    def report(f: float) -> None:
        if progress is not None:
            progress(f)

    sample = sample_rows(n, n_sample, random_state)
    fit_rows = X if sample is None else X[sample]

    if method == "pca":
        pca = PCA(n_components=min(n_components, *fit_rows.shape), random_state=random_state)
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
                n_components=n_components,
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
                n_components=n_components,
                random_state=random_state,
                **_accepted(umap.UMAP, kwargs),
                **_umap_pins(umap.UMAP),
            )
            fitted = reducer.fit_transform(Zfit)
            emb = fitted if sample is None else reducer.transform(Z)
            if sample is not None:
                emb[sample] = fitted
    report(1.0)
    return np.asarray(emb, dtype=np.float32), sample


def cluster(
    emb: np.ndarray,
    method: str = "kmeans",
    *,
    n_clusters: int = 8,
    min_cluster_size: int = 50,
    sample: np.ndarray | None = None,
    random_state: int = 0,
) -> np.ndarray:
    """Cluster the rows of ``emb``, fitting on the rows ``sample`` (default: all).

    k-means and the Gaussian mixture assign the other rows with their own
    ``predict``; HDBSCAN, which has none, by their 5 nearest fitted neighbours.

    Returns
    -------
    ndarray of int, shape (n,)
        Cluster of every row, numbered from 0 by decreasing size; ``-1`` is
        HDBSCAN's noise.
    """
    if method not in CLUSTERINGS or method == "none":
        raise ValueError(f"unknown clustering {method!r}")
    emb = np.asarray(emb, dtype=np.float32)
    fit_rows = emb if sample is None else emb[sample]
    k = min(n_clusters, fit_rows.shape[0])
    if method == "kmeans":
        from sklearn.cluster import KMeans

        labels = KMeans(n_clusters=k, n_init=4, random_state=random_state).fit(fit_rows)
        labels = labels.predict(emb)
    elif method == "gmm":
        from sklearn.mixture import GaussianMixture

        gmm = GaussianMixture(n_components=k, random_state=random_state).fit(fit_rows)
        labels = gmm.predict(emb)
    else:
        from sklearn.cluster import HDBSCAN

        size = max(2, min(min_cluster_size, fit_rows.shape[0]))
        kw = {"copy": True} if "copy" in inspect.signature(HDBSCAN).parameters else {}
        fitted = HDBSCAN(min_cluster_size=size, **kw).fit(fit_rows).labels_
        if sample is None:
            labels = fitted
        else:
            from sklearn.neighbors import KNeighborsClassifier

            knn = KNeighborsClassifier(n_neighbors=5).fit(fit_rows, fitted)
            labels = knn.predict(emb)
            labels[sample] = fitted
    labels = np.asarray(labels, dtype=np.int64)
    # number the clusters by decreasing size, so colours do not depend on the algorithm's order
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = ids[np.argsort(-counts, kind="stable")]
    remap = np.full(int(labels.max(initial=-1)) + 2, -1, np.int64)
    remap[order + 1] = np.arange(order.size)
    return remap[labels + 1]


def cluster_colors(n: int) -> np.ndarray:
    """``n`` distinct colours in ``[0, 1]``, shape ``(n, 3)``."""
    import colorsys

    out = [tuple(int(c[i : i + 2], 16) / 255 for i in (1, 3, 5)) for c in CLUSTER_COLORS[:n]]
    golden = 0.618033988749895
    for i in range(len(out), n):
        out.append(colorsys.hsv_to_rgb((i * golden) % 1.0, 0.65, 0.9))
    return np.asarray(out, dtype=np.float32).reshape(n, 3)


def reduce_to_rgb(
    X: np.ndarray,
    method: str = "pca",
    *,
    n_components: int = 3,
    clustering: str = "none",
    n_clusters: int = 8,
    min_cluster_size: int = 50,
    n_sample: int = 20_000,
    n_pre_pca: int = 50,
    clip: tuple[float, float] = (1.0, 99.0),
    random_state: int = 0,
    progress=None,
    **kwargs: Any,
) -> np.ndarray:
    """Colour the rows of ``X``: reduce them (:func:`reduce`), then either show
    the first three dimensions as RGB or colour each cluster (:func:`cluster`).

    Without clustering, every channel is scaled to ``[0, 1]`` between the
    ``clip`` percentiles, and fewer than three dimensions leave the remaining
    channels black.

    Returns
    -------
    ndarray of float32, shape (n, 3)
        Colours in ``[0, 1]``.
    """

    def report(f: float) -> None:
        if progress is not None:
            progress(f)

    share = 0.8 if clustering != "none" else 1.0
    emb, sample = reduce(
        X,
        method,
        n_components,
        n_sample=n_sample,
        n_pre_pca=n_pre_pca,
        random_state=random_state,
        progress=lambda f: report(share * f),
        **kwargs,
    )
    out = colorize(
        emb,
        sample=sample,
        clustering=clustering,
        n_clusters=n_clusters,
        min_cluster_size=min_cluster_size,
        clip=clip,
        random_state=random_state,
    )
    report(1.0)
    return out


def colorize(
    emb: np.ndarray,
    *,
    sample: np.ndarray | None = None,
    clustering: str = "none",
    n_clusters: int = 8,
    min_cluster_size: int = 50,
    clip: tuple[float, float] = (1.0, 99.0),
    random_state: int = 0,
) -> np.ndarray:
    """Colour reduced rows (from :func:`reduce`): the first three dimensions as
    RGB, or one colour per cluster. ``sample`` is the rows the reduction fitted.

    Returns
    -------
    ndarray of float32, shape (n, 3)
        Colours in ``[0, 1]``.
    """
    n = emb.shape[0]
    if clustering != "none":
        labels = cluster(
            emb,
            clustering,
            n_clusters=n_clusters,
            min_cluster_size=min_cluster_size,
            sample=sample,
            random_state=random_state,
        )
        colours = np.empty((n, 3), np.float32)
        colours[:] = NOISE_COLOR
        found = labels >= 0
        colours[found] = cluster_colors(int(labels.max(initial=-1)) + 1)[labels[found]]
        return colours
    if emb.shape[1] < 3:
        emb = np.hstack([emb, np.zeros((n, 3 - emb.shape[1]), np.float32)])
    return np.stack([percentile_scale(emb[:, c], clip) for c in range(3)], axis=1)
