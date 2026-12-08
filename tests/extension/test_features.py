import numpy as np
import pytest
from ImzDeskLib.cache import open_image
from ImzDeskLib.features import binned, false_rgb, ion_image
from ImzDeskLib.processing import RgbParams
from ImzDeskLib.registration import (
    LandmarkSet,
    default_transform,
    fit,
    landmarks_path,
    load_landmarks,
    save_landmarks,
)
from ImzDeskLib.workspace import Workspace

from imzdesk import AffineTransform, Image

from ..conftest import write_imzml, write_two_class


@pytest.fixture
def two(tmp_path):
    path = write_two_class(tmp_path / "two.imzML")
    img, cache = open_image(path, path.with_suffix(".ibd"))
    yield img, cache
    img.close()


def test_binned_is_cached_memmap(two):
    img, cache = two
    X = binned(img, cache, 1.0)
    assert isinstance(X, np.memmap) and X.shape == (img.n_spectra, 300)
    assert np.allclose(X, img.binned(1.0))
    again = binned(img, cache, 1.0)
    assert again.filename == X.filename
    path = again.filename
    del X, again
    with open(path, "wb") as f:
        f.write(b"junk")
    assert binned(img, cache, 1.0).shape == (img.n_spectra, 300)  # recomputed


def test_binned_read_only_cache(two, monkeypatch):
    img, cache = two

    def deny(*a, **k):
        raise OSError("read-only")

    monkeypatch.setattr("ImzDeskLib.features.atomic_write", deny)
    X = binned(img, cache, 2.0)
    assert not isinstance(X, np.memmap) and X.shape == (img.n_spectra, 150)


def test_ion_image(two):
    img, _ = two
    ion = ion_image(img, 150, 2)
    assert ion.shape == img.shape
    assert ion[:, :5].mean() > 10 * ion[:, 5:].mean()
    with pytest.raises(ValueError):
        ion_image(img, 150, 0)


def test_false_rgb_respects_crop(two):
    img, cache = two
    rgb = false_rgb(img, cache, RgbParams())
    assert rgb.shape == (*img.shape, 3) and rgb.dtype == np.uint8
    assert not np.array_equal(rgb[0, 0], rgb[0, -1])  # the two halves differ
    img.save_crop((0, 0, 4, 10))
    cropped = false_rgb(img, cache, RgbParams())
    assert (cropped[4:] == 0).all() and cropped[:4].any()
    assert len(list(cache.directory.glob("rgb-*"))) == 2


def test_false_rgb_reuses_the_reduction(two, monkeypatch):
    import ImzDeskLib.features as features

    img, cache = two
    calls = []
    real = features.reduce
    monkeypatch.setattr(features, "reduce", lambda *a, **k: calls.append(1) or real(*a, **k))
    base = RgbParams(method="tsne", perplexity=5)
    rgb = false_rgb(img, cache, base)
    assert len(calls) == 1
    # only the colouring changes: the reduction comes from the cache
    clusters = false_rgb(
        img, cache, base.model_copy(update={"clustering": "kmeans", "n_clusters": 2})
    )
    clipped = false_rgb(img, cache, base.model_copy(update={"clip": (5.0, 95.0)}))
    umap_only = false_rgb(img, cache, base.model_copy(update={"n_neighbors": 5}))  # not t-SNE's
    assert len(calls) == 1
    assert not np.array_equal(clusters, rgb) and not np.array_equal(clipped, rgb)
    np.testing.assert_array_equal(umap_only, rgb)
    assert len(list(cache.directory.glob("reduced-*"))) == 1
    # a new reduction: its own entry
    false_rgb(img, cache, base.model_copy(update={"perplexity": 3}))
    false_rgb(img, cache, base.model_copy(update={"normalization": "max"}))
    assert len(calls) == 3 and len(list(cache.directory.glob("reduced-*"))) == 3
    # settings that cannot change the result share the entries
    rgbs = len(list(cache.directory.glob("rgb-*")))
    edges = img.bin_edges(1.0)
    same = [
        base.model_copy(update={"n_sample": 10**6}),  # fewer pixels than either: all fitted
        base.model_copy(update={"min_cluster_size": 7}),  # HDBSCAN's setting, unused
        base.model_copy(update={"mz_range": (float(edges[0]), float(edges[-1]))}),  # same bins
    ]
    for p in same:
        np.testing.assert_array_equal(false_rgb(img, cache, p), rgb)
    img.save_crop((0, 0, *img.shape))  # the whole image
    np.testing.assert_array_equal(false_rgb(img, cache, base), rgb)
    assert len(calls) == 3 and len(list(cache.directory.glob("rgb-*"))) == rgbs


def test_landmark_fits():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 100, (6, 2))
    true = AffineTransform.from_params(rotation=0.3, scale=(2.0, 2.0), translation=(5, -3))
    res = fit(src, true.apply(src), "similarity")
    assert res.rmse_um < 1e-9 and np.allclose(res.transform.matrix, true.matrix)
    rigid = fit(src, AffineTransform.from_params(rotation=-0.2).apply(src), "rigid")
    assert rigid.rmse_um < 1e-9
    shear = AffineTransform(np.array([[1.5, 0.2, 3], [0.1, 0.8, 1], [0, 0, 1]]))
    aff = fit(src, shear.apply(src), "affine", src_mpp=(2, 2), dst_mpp=(2, 2))
    assert np.allclose(aff.transform.matrix, shear.matrix)
    assert aff.residuals_um.shape == (6,)
    # anisotropic pixels: rigid in microns, not in pixels
    phys = fit([[0, 0], [10, 0]], [[0, 0], [0, 20]], "rigid", dst_mpp=(1.0, 0.5))
    assert phys.rmse_um < 1e-9
    for bad in (
        lambda: fit(src, src, "bogus"),
        lambda: fit(src, src[:3]),
        lambda: fit(src[:2], src[:2], "affine"),
        lambda: fit([[0, 0], [1, 1], [2, 2]], [[0, 0], [1, 1], [2, 2]], "affine"),
        lambda: fit([[1, 1], [1, 1]], [[0, 0], [1, 1]], "rigid"),
    ):
        with pytest.raises(ValueError):
            bad()


def test_reflection_is_excluded():
    src = np.array([[0, 0], [0, 10], [10, 0]], float)
    mirrored = src[:, ::-1]
    res = fit(src, mirrored, "rigid")
    assert np.linalg.det(res.transform.matrix[:2, :2]) > 0 and res.rmse_um > 1


def test_default_transform():
    t = default_transform((100, 200), (1.0, 1.0), (10, 20), (10.0, 10.0))
    assert np.allclose(t.matrix, np.diag([0.1, 0.1, 1]))
    t = default_transform((100, 200), None, (10, 40), (10.0, 10.0))
    assert np.allclose(t.matrix, np.diag([0.1, 0.2, 1]))


def test_landmarks_roundtrip(tmp_path):
    path = write_imzml(tmp_path / "a.imzML").path
    img = Image(path)
    assert load_landmarks(img).landmarks == []
    lm = LandmarkSet.model_validate(
        {"kind": "rigid", "landmarks": [{"msi": [1, 2], "optical": [10, 20]}, {"msi": [3, 4]}]}
    )
    save_landmarks(img, lm)
    assert landmarks_path(path).exists()
    back = load_landmarks(img)
    assert back.kind == "rigid"
    opt, msi = back.pairs()
    assert opt.tolist() == [[10, 20]] and msi.tolist() == [[1, 2]]
    save_landmarks(img, LandmarkSet())
    assert not landmarks_path(path).exists()


def test_landmarks_per_optical_image(tmp_path):
    from PIL import Image as PILImage

    path = write_imzml(tmp_path / "a.imzML").path
    img = Image(path)
    for name in ("he", "ihc"):
        PILImage.new("RGB", (4, 3)).save(tmp_path / f"{name}.png")
    he = img.link_optical(tmp_path / "he.png").link
    save_landmarks(img, LandmarkSet(kind="rigid", landmarks=[{"msi": [1, 2], "optical": [3, 4]}]))
    assert landmarks_path(path, he).name == "a.he.landmarks.yaml"
    img.link_optical(tmp_path / "ihc.png")
    assert load_landmarks(img).landmarks == []  # the new image has none yet
    assert load_landmarks(img, he).kind == "rigid"
    img.select_optical("he")
    assert load_landmarks(img).kind == "rigid"


def test_optical_candidates(tmp_path):
    path = write_imzml(tmp_path / "s1.imzML").path
    for name in ("b.png", "s1_he.tif", ".hidden.png", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    (tmp_path / "dir.png").mkdir()
    entry = Workspace(tmp_path).scan()[0]
    assert [p.name for p in entry.optical_candidates()] == ["s1_he.tif", "b.png"]
    path.parent.joinpath("s1.ibd")  # still there
    gone = type(entry)("x.imzML", tmp_path / "missing" / "x.imzML", tmp_path / "x.ibd")
    assert gone.optical_candidates() == []


def test_geometry():
    from ImzDeskLib.geometry import (
        embed,
        level_geometry,
        pick_level,
        ras_to_yx,
        registration_ras,
        spacing_mm,
        yx_to_ras,
    )

    assert spacing_mm((25.0, 50.0)) == (0.05, 0.025) and spacing_mm(None) == (0.1, 0.1)
    s = (0.05, 0.025)
    ras = yx_to_ras(s) @ [4, 3, 1]
    assert np.allclose(ras, [-0.15, -0.1, 1])
    assert np.allclose(ras_to_yx(s, [[-0.15, -0.1, 0]]), [[4, 3]])
    assert np.allclose(embed(np.eye(3)), np.eye(4))
    # level 1 at downsample 2: voxel 0 centre is level-0 coordinate 0.5
    spacing, origin = level_geometry((0.001, 0.001), (2.0, 2.0))
    assert np.allclose(spacing, (0.002, 0.002)) and np.allclose(origin, (-0.0005, -0.0005))
    # optical pixel (y, x) = (10, 20) maps to MSI (1, 2): RAS must agree
    t = np.diag([0.1, 0.1, 1.0])
    m = registration_ras(t, (0.001, 0.001), (0.01, 0.01))
    opt_ras = [-0.02, -0.01, 0, 1]
    assert np.allclose(m @ opt_ras, [-0.02, -0.01, 0, 1])
    t = np.array([[0.1, 0, 5], [0, 0.1, 0], [0, 0, 1]])
    assert np.allclose(
        registration_ras(t, (0.001, 0.001), (0.01, 0.01)) @ opt_ras, [-0.02, -0.06, 0, 1]
    )
    shapes = [(8000, 10000), (4000, 5000), (1000, 1250)]
    downs = [1.0, 2.0, 8.0]
    assert pick_level(downs, shapes, (0.5, 0.5), (10.0, 10.0), max_side=6000) == 1  # target 5
    assert pick_level(downs, shapes, (0.5, 0.5), (10.0, 10.0), max_side=2000) == 2
    assert pick_level(downs, shapes, None, None) == 2  # level 1 is still too large
    assert pick_level([1.0], [(100, 100)], None, None) == 0


def test_crop_ras_roundtrip():
    from ImzDeskLib.geometry import crop_to_ras, ras_to_crop

    s = (0.05, 0.025)
    (cr, ca), (rr, ra) = crop_to_ras((2, 3, 5, 7), s)
    bounds = (cr - rr, cr + rr, ca - ra, ca + ra)
    assert ras_to_crop(bounds, s, (10, 10)) == (2, 3, 5, 7)
    assert ras_to_crop((1, 2, 1, 2), s, (10, 10)) == (0, 0, 1, 1)  # outside: clipped
    assert ras_to_crop((-100, 100, -100, 100), s, (10, 10)) == (0, 0, 10, 10)
