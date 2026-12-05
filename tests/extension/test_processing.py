import numpy as np
import pytest
from ImzDeskLib.jobs import Cancelled, JobRunner
from ImzDeskLib.metrics import SegmentationReport, segmentation_report
from ImzDeskLib.processing import (
    RgbParams,
    apply_lut,
    normalize,
    normalize_rows,
    percentile_scale,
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
