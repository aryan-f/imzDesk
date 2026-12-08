import numpy as np
import pytest
from ImzDeskLib.cache import open_image
from ImzDeskLib.features import binned, cached_binned
from ImzDeskLib.probing import Volcano, binned_rows, compare, paint, region_indices, sample

from imzdesk import Image

from ..conftest import write_two_class


@pytest.fixture
def two(tmp_path):
    path = write_two_class(tmp_path / "two.imzML")
    img, cache = open_image(path, path.with_suffix(".ibd"))
    yield img, cache
    img.close()


def test_paint_single_pixels():
    mask = np.zeros((5, 6), bool)
    paint(mask, (2.2, 3.4), (2.2, 3.4), 1)
    assert np.argwhere(mask).tolist() == [[2, 3]]
    # a thin diagonal stroke stays connected, and clips at the edges
    mask[:] = False
    paint(mask, (-3, -3), (4.4, 4.4), 1)
    assert np.argwhere(mask).tolist() == [[i, i] for i in range(5)]


def test_paint_round_brush():
    mask = np.zeros((11, 11), bool)
    paint(mask, (5, 5), (5, 5), 5)
    assert mask.sum() == 21  # pixel centres within 2.5 px
    assert mask[5, 3] and mask[3, 5] and not mask[3, 3] and not mask[5, 2]
    # a stroke covers the capsule between its ends
    mask[:] = False
    paint(mask, (5, 2), (5, 8), 3)
    assert mask[4:7, 1:10].all() and mask.sum() == 3 * 9
    # on pixels twice as tall as wide, the brush spans half as many rows
    mask[:] = False
    paint(mask, (5, 5), (5, 5), 5, pixel_size=(2.0, 1.0))
    rows, cols = np.nonzero(mask)
    assert (rows.min(), rows.max(), cols.min(), cols.max()) == (4, 6, 3, 7)


def test_region_indices_skip_pixels_without_spectra(processed):
    img = Image(processed.path)
    mask = np.zeros(img.shape, bool)
    mask[0, :3] = True  # (0, 0) has no spectrum
    idx = region_indices(img, mask)
    assert idx.tolist() == sorted(img.pixel_index[0, 1:3].tolist())
    assert region_indices(img, np.zeros(img.shape, bool)).size == 0


def test_sample():
    idx = np.arange(10, 30)
    assert sample(idx, 50).tolist() == idx.tolist()
    s = sample(idx, 5, seed=1)
    assert s.size == 5 and np.all(np.diff(s) > 0) and set(s) <= set(idx)
    np.testing.assert_array_equal(s, sample(idx, 5, seed=1))


def test_binned_rows_read_or_cached(two):
    img, cache = two
    idx = np.array([1, 7, 30])
    read = binned_rows(img, idx, 1.0)
    np.testing.assert_allclose(read, img.binned(1.0)[idx])
    assert cached_binned(img, cache, 1.0) is None
    cached = binned(img, cache, 1.0)
    assert cached_binned(img, cache, 1.0).filename == cached.filename
    np.testing.assert_allclose(binned_rows(img, idx, 1.0, cached), read)


def test_compare_finds_the_peaks_of_each_half(two):
    img, _ = two
    left = np.zeros(img.shape, bool)
    left[:, :5] = True
    a = binned_rows(img, region_indices(img, left), 1.0)
    b = binned_rows(img, region_indices(img, ~left), 1.0)
    edges = img.bin_edges(1.0)
    v = compare(a, b, (edges[:-1] + edges[1:]) / 2)
    assert isinstance(v, Volcano) and (v.n_a, v.n_b) == (40, 40)
    hits = v.significant()
    up, down = v.mz[hits & (v.log2_fc > 0)], v.mz[hits & (v.log2_fc < 0)]
    assert up.size and np.all(np.abs(up - 150) < 3)  # higher in A
    assert down.size and np.all(np.abs(down - 300) < 3)  # higher in B
    top = v.ranking()[:4]
    assert np.all(hits[top])
    assert np.all((v.q >= v.p) & (v.q <= 1))
    # the noise elsewhere is not significant
    assert not hits[np.abs(v.mz - 220) < 20].any()


def test_compare_edge_cases():
    rng = np.random.default_rng(0)
    mz = np.arange(4.0)
    with pytest.raises(ValueError, match="two pixels"):
        compare(np.ones((1, 4)), np.ones((3, 4)), mz)
    # only one region has signal in the last bin; empty bins are dropped
    a = np.column_stack([rng.uniform(1, 2, 6), np.zeros(6), rng.uniform(1, 2, 6), np.ones(6)])
    b = np.column_stack([rng.uniform(1, 2, 5), np.zeros(5), rng.uniform(1, 2, 5), np.zeros(5)])
    v = compare(a, b, mz, normalization="none")
    assert v.mz.tolist() == [0.0, 2.0, 3.0]
    assert np.isfinite(v.log2_fc).all() and v.log2_fc[-1] > 5
    # identical constant regions: the test is undefined, so p is 1
    v = compare(np.ones((3, 2)), np.ones((3, 2)), mz[:2], normalization="none")
    assert v.p.tolist() == [1.0, 1.0] and not v.significant().any()
    v = compare(np.zeros((3, 2)), np.zeros((2, 2)), mz[:2])
    assert v.mz.size == v.p.size == v.q.size == 0
