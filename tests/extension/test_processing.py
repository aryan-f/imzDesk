import numpy as np
import pytest
from ImzDeskLib.jobs import Cancelled, JobRunner
from ImzDeskLib.metrics import SegmentationReport, segmentation_report, spread, unseen_auroc
from ImzDeskLib.processing import (
    RgbParams,
    apply_lut,
    cluster,
    cluster_colors,
    normalize,
    normalize_rows,
    percentile_scale,
    reduce,
    reduce_to_rgb,
    umap_available,
)
from ImzDeskLib.wand import cosine_similarity_map, intensity_wand, region, spectral_wand
from pydantic import ValidationError


def test_normalize_methods():
    X = np.array([[1.0, 3.0], [0.0, 0.0]])
    assert np.allclose(normalize(X, "tic"), [[0.25, 0.75], [0, 0]])
    assert np.allclose(normalize(X, "max"), [[1 / 3, 1], [0, 0]])
    assert np.allclose(normalize(X, "rms")[0], X[0] / np.sqrt(5))
    assert np.allclose(normalize(X, "none"), X)
    assert np.allclose(normalize(X, "tic", log=True)[0], np.log1p([2500, 7500]))
    assert np.allclose(normalize(X, "max", log=True)[0], np.log1p([1 / 3, 1]))
    with pytest.raises(ValueError):
        normalize(X, "bogus")
    big = np.random.default_rng(0).uniform(size=(5, 3))
    assert np.allclose(normalize_rows(big, "tic"), normalize(big, "tic"))


def test_percentile_scale_and_lut():
    v = np.array([[0.0, 1.0], [2.0, np.nan]])
    s = percentile_scale(v, (0, 100))
    assert np.allclose(s[0], [0, 0.5]) and np.isnan(s[1, 1])
    assert np.isnan(percentile_scale(np.full(3, np.nan))).all()
    assert np.allclose(percentile_scale(np.ones(3)), 0)
    rgb = apply_lut(v, np.array([[0, 0, 0], [1, 1, 1]]), (0, 100))
    assert rgb.dtype == np.uint8 and rgb.shape == (2, 2, 3)
    assert rgb[0, 0].tolist() == [0, 0, 0] and rgb[1, 0].tolist() == [255, 255, 255]
    assert rgb[1, 1].tolist() == [0, 0, 0]
    assert apply_lut(v, np.array([[0, 0, 10], [0, 0, 200]]), (0, 100))[1, 0, 2] == 200


def test_rgb_params_validation():
    p = RgbParams(method="tsne", mz_range=(100, 200), unknown=1)
    assert p.estimator_kwargs()["perplexity"] == 30
    with pytest.raises(ValidationError):
        RgbParams(mz_range=(200, 100))
    with pytest.raises(ValidationError):
        RgbParams(clip=(50, 10))


def _clusters(n=60, d=8, seed=0, shift=10):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d)).astype(np.float32)
    X[: n // 2, 0] += shift
    return X


@pytest.mark.parametrize("method", ["pca", "tsne"])
def test_reduce_to_rgb(method):
    X = _clusters(200, shift=20)
    seen = []
    emb = reduce_to_rgb(X, method, n_sample=150, perplexity=10, progress=seen.append)
    assert emb.shape == (200, 3) and emb.min() >= 0 and emb.max() <= 1
    assert seen[-1] == 1.0
    # the two clusters get clearly different colours in at least one channel
    assert np.abs(emb[:100].mean(0) - emb[100:].mean(0)).max() > 0.25


def test_reduce_to_rgb_edge_cases():
    with pytest.raises(ValueError):
        reduce_to_rgb(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        reduce_to_rgb(np.zeros((10, 4)), "bogus")
    emb = reduce_to_rgb(_clusters(d=2), "pca")  # fewer than three components: padded
    assert emb.shape == (60, 3) and np.all(emb[:, 2] == 0)
    full = reduce_to_rgb(_clusters(n=20), "tsne", perplexity=3)
    assert full.shape == (20, 3)


def test_reduce_dimensions():
    X = _clusters(200)
    emb, sample = reduce(X, "pca", 5, n_sample=150)
    assert emb.shape == (200, 5) and sample.shape == (150,)
    emb, sample = reduce(X, "pca", 2)
    assert emb.shape == (200, 2) and sample is None
    assert reduce(_clusters(d=4), "pca", 10)[0].shape == (60, 4)  # at most the features
    with pytest.raises(ValueError):
        reduce(X, "tsne", 4)
    # more than three dimensions: the first three are shown
    assert reduce_to_rgb(X, "pca", n_components=6).shape == (200, 3)


@pytest.mark.parametrize("method", ["kmeans", "gmm", "hdbscan"])
def test_cluster(method):
    X = _clusters(300, d=3, shift=20)
    X[:100, 1] += 20  # three groups of 100, 50 and 150
    X[100:150, 2] += 20
    labels = cluster(X, method, n_clusters=3, min_cluster_size=20, sample=np.arange(0, 300, 2))
    assert labels.shape == (300,)
    groups = [labels[:100], labels[100:150], labels[150:]]
    tops = [np.bincount(g[g >= 0]).argmax() for g in groups]
    assert len(set(tops)) == 3  # each group its own cluster
    assert tops[2] == 0 and tops[1] == 2  # numbered by decreasing size
    assert all((g == t).mean() > 0.9 for g, t in zip(groups, tops, strict=True))


def test_cluster_without_sample_and_errors():
    X = _clusters(80, d=2, shift=30)
    labels = cluster(X, "hdbscan", min_cluster_size=10)
    assert set(np.unique(labels[labels >= 0])) == {0, 1}
    with pytest.raises(ValueError):
        cluster(X, "none")


def test_cluster_colors():
    c = cluster_colors(25)
    assert c.shape == (25, 3) and c.min() >= 0 and c.max() <= 1
    assert len({tuple(np.round(r, 3)) for r in c}) == 25
    assert cluster_colors(0).shape == (0, 3)


def test_reduce_to_rgb_clusters():
    X = _clusters(200, shift=20)
    X[100:130, 1] += 20  # groups of 100, 30 and 70
    seen = []
    rgb = reduce_to_rgb(X, "pca", clustering="kmeans", n_clusters=3, progress=seen.append)
    colours = {tuple(r) for r in np.round(rgb, 4)}
    assert len(colours) == 3 and seen[-1] == 1.0
    palette = cluster_colors(3)
    np.testing.assert_allclose(rgb[:100], np.tile(palette[0], (100, 1)))  # largest first
    np.testing.assert_allclose(rgb[100:130], np.tile(palette[2], (30, 1)))


def test_rgb_params_stages():
    # cache keys hold only what changes the result
    pca = RgbParams().reduction_dump(50_000)
    assert pca == {"method": "pca", "n_components": 3, "n_sample": 20_000, "seed": 0}
    assert RgbParams().reduction_dump(500)["n_sample"] is None  # every pixel is fitted
    assert RgbParams(perplexity=5, n_neighbors=4, clip=(2, 98)).reduction_dump(50_000) == pca
    assert RgbParams(method="tsne", perplexity=5).reduction_dump()["perplexity"] == 5
    umap = RgbParams(method="umap", perplexity=5).reduction_dump()
    assert "perplexity" not in umap and umap["n_neighbors"] == 15
    assert RgbParams().colour_dump() == {"clustering": "none", "clip": [1.0, 99.0]}
    q = RgbParams(clustering="hdbscan", n_clusters=3, seed=4).colour_dump()
    assert q == {"clustering": "hdbscan", "min_cluster_size": 50}
    k = RgbParams(clustering="kmeans", clip=(5, 95), min_cluster_size=9).colour_dump()
    assert k == {"clustering": "kmeans", "n_clusters": 8, "seed": 0}
    with pytest.raises(ValidationError):
        RgbParams(method="tsne", n_components=4)
    kw = RgbParams(clustering="gmm").estimator_kwargs()
    assert kw["clustering"] == "gmm" and kw["n_components"] == 3


@pytest.mark.skipif(not umap_available(), reason="umap-learn not installed")
def test_reduce_to_rgb_umap():  # pragma: no cover - optional dependency
    assert reduce_to_rgb(_clusters(), "umap", n_sample=40).shape == (60, 3)


def test_umap_available_is_boolean():
    assert isinstance(umap_available(), bool)


def test_cosine_wand():
    X = np.array([[1, 0], [1, 0.1], [0, 1], [1, 0], [0, 0]], np.float32)
    index = np.array([[0, 1, 2], [3, 4, -1]])
    sim = cosine_similarity_map(X, index, (0, 0), chunk=2)
    assert sim[0, 0] == pytest.approx(1) and sim[0, 2] == pytest.approx(0)
    assert np.isnan(sim[1, 2]) and sim[1, 1] == 0
    with pytest.raises(ValueError):
        cosine_similarity_map(X, index, (1, 2))
    m = spectral_wand(X, index, (0, 0), 0.9)
    assert m.tolist() == [[True, True, False], [True, False, False]]
    m = spectral_wand(X, index, (0, 0), 0.9, connectivity=2)
    assert m[1, 0]
    allowed = np.ones((2, 3), bool)
    allowed[1, 0] = False
    assert not spectral_wand(X, index, (0, 0), 0.9, allowed=allowed)[1, 0]


def test_region_contiguity_and_allowed():
    mask = np.array([[1, 0, 1]], bool)
    assert region(mask, (0, 0)).tolist() == [[True, False, False]]
    assert region(mask, (0, 0), contiguous=False).tolist() == [[True, False, True]]
    assert not region(mask, (0, 0), allowed=np.zeros((1, 3), bool)).any()


def test_intensity_wand():
    v = np.array([[0.0, 0.05, 1.0, 0.0], [np.nan, 0.0, 1.0, 0.02]])
    m = intensity_wand(v, (0, 0), 0.1)
    assert m.tolist() == [[True, True, False, False], [False, True, False, False]]
    assert intensity_wand(v, (0, 0), 0.1, contiguous=False)[1, 3]
    rgb = np.zeros((2, 2, 3))
    rgb[0, 1] = [0, 0, 1]
    assert intensity_wand(rgb, (0, 0), 0.5).tolist() == [[True, False], [True, True]]
    assert intensity_wand(np.full((2, 2), np.nan), (0, 0), 0.5)[0, 0]


def test_segmentation_report():
    r = segmentation_report([1, 1, 2, 2, 3], [1, 2, 2, 2, 1], [1, 2])
    assert r.confusion.tolist() == [[1, 1], [0, 2]]
    assert r.pixel_accuracy == pytest.approx(0.75)
    assert r.balanced_accuracy == pytest.approx(0.75)
    assert r.iou.tolist() == pytest.approx([0.5, 2 / 3])
    d = r.to_dict()
    assert SegmentationReport.from_dict(d).confusion.tolist() == d["confusion"]
    pooled = r + r
    assert pooled.confusion.tolist() == [[2, 2], [0, 4]]
    with pytest.raises(ValueError):
        r + segmentation_report([1], [1], [1, 3])
    empty = segmentation_report([], [], [1, 2])
    assert np.isnan(empty.pixel_accuracy) and empty.to_dict()["kappa"] is None
    perfect = segmentation_report([1, 1], [1, 1], [1, 2])
    assert np.isnan(perfect.kappa) and np.isnan(perfect.iou[1])
    assert perfect.precision.tolist()[0] == 1 and np.isnan(perfect.recall[1])


def test_restricted_report_drops_other_classes():
    r = segmentation_report([1, 2, 3, 3], [1, 1, 1, 2], [1, 2, 3])
    assert r.precision.tolist()[:2] == [1 / 3, 0] and r.recall.tolist() == [1, 0, 0]
    seen = r.restricted([1, 2])
    assert seen.classes == [1, 2] and seen.confusion.tolist() == [[1, 0], [1, 0]]
    assert seen.pixel_accuracy == 0.5


def test_spread_over_reports():
    a = segmentation_report([1, 1, 2, 2], [1, 1, 2, 2], [1, 2])
    b = segmentation_report([1, 1, 2, 2], [1, 2, 2, 2], [1, 2])
    c = segmentation_report([1, 1], [1, 1], [1, 2])  # class 2 undefined
    s = spread([a, b, c])
    assert s.n == 3
    accs = [1, 0.75, 1]
    assert s.mean["pixel_accuracy"] == pytest.approx(np.mean(accs))
    assert s.sd["pixel_accuracy"] == pytest.approx(np.std(accs, ddof=1))
    # per class, undefined values are left out
    assert s.class_mean["iou"][1] == pytest.approx(np.mean([1, 2 / 3]))
    assert s.class_sd["iou"][1] == pytest.approx(np.std([1, 2 / 3], ddof=1))
    one = spread([a])
    assert one.mean["mean_iou"] == 1 and np.isnan(one.sd["mean_iou"])
    with pytest.raises(ValueError):
        spread([])
    with pytest.raises(ValueError):
        spread([a, segmentation_report([1], [1], [1, 3])])


def test_unseen_auroc():
    assert unseen_auroc([0, 0, 1, 1], [0.1, 0.2, 0.3, 0.9]) == 1
    assert unseen_auroc([0, 1], [1, 0]) == 0
    assert np.isnan(unseen_auroc([1, 1], [0, 1])) and np.isnan(unseen_auroc([], []))


def test_jobs_run_report_and_cancel():
    runner = JobRunner(1)
    job = runner.submit("add", lambda j: (j.report(0.5, "half"), 1 + 1)[1])
    assert job.result() == 2 and job.done and job.fraction == 0.5 and job.message == "half"

    def fail(j):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        runner.submit("fail", fail).result()

    def loop(j):
        while True:
            j.report(2.0)

    job = runner.submit("loop", loop)
    job.cancel()
    assert job.cancelled
    with pytest.raises(Cancelled):
        job.result()
    runner.shutdown()


def test_umap_is_pinned(monkeypatch):
    import sys
    import types

    seen = {}

    class FakeUMAP:
        def __init__(self, n_components=2, random_state=None, n_neighbors=15, min_dist=0.1,
                     compatibility_layout=None, n_jobs=-1):  # fmt: skip
            seen.update(locals())

        def fit_transform(self, X):
            return np.asarray(X)[:, : seen["n_components"]]

        def transform(self, X):
            return self.fit_transform(X)

    class OldUMAP(FakeUMAP):
        def __init__(self, n_components=2, random_state=None, n_neighbors=15):
            seen.clear()
            seen.update(locals())

    monkeypatch.setitem(sys.modules, "umap", types.SimpleNamespace(UMAP=FakeUMAP))
    reduce(_clusters(), "umap", 3, n_neighbors=5, perplexity=9)
    assert seen["compatibility_layout"] is True and seen["n_jobs"] == 1
    assert seen["n_neighbors"] == 5
    monkeypatch.setitem(sys.modules, "umap", types.SimpleNamespace(UMAP=OldUMAP))
    reduce(_clusters(), "umap", 3)  # releases without these settings
    assert "compatibility_layout" not in seen
