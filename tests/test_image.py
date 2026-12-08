import numpy as np
import pytest
from PIL import Image as PILImage
from pyimzml.ImzMLParser import ImzMLParser

from imzdesk import UNLABELED, AffineTransform, Crop, Image, ImageMetadata, LabelClass
from imzdesk.image import find_ibd
from imzdesk.imzml import parse_imzml

from .conftest import write_imzml, write_sparse, write_two_class


def test_basic_properties(processed):
    img = Image(processed.path)
    assert img.shape == (6, 7) and img.mpp == (25.0, 50.0) and img.mode == "processed"
    assert img.spectrum_type == "profile"
    assert img.n_spectra == len(processed.ints) == 40
    assert img.name == "proc" and "proc" in repr(img)
    assert not img.mask[0, 0] and img.mask[0, 1] and img.mask.sum() == 40
    assert img.pixel_index[0, 0] == -1
    np.testing.assert_array_equal(img.coords, processed.coords)


def test_reuse_parsed_index(processed):
    index = parse_imzml(processed.path)
    img = Image(processed.path, index=index)
    assert img.index is index


def test_context_manager_closes(processed):
    with Image(processed.path) as img:
        img.spectrum(0, 1)
        assert img._reader is not None
    assert img._reader is None


def test_spectrum(processed):
    img = Image(processed.path)
    y, x = processed.coords[5]
    mz, inten = img.spectrum(int(y), int(x))
    np.testing.assert_array_equal(mz, processed.mzs[5])
    np.testing.assert_array_equal(inten, processed.ints[5])
    mz[:] = 0  # a copy, not a view of the memory map
    assert img.spectrum(int(y), int(x))[0][0] != 0
    for bad in [(0, 0), (99, 0), (-1, 2)]:
        with pytest.raises(KeyError):
            img.spectrum(*bad)


@pytest.mark.parametrize("fixture", ["processed", "continuous"])
def test_tic(request, fixture):
    syn = request.getfixturevalue(fixture)
    img = Image(syn.path)
    expected = np.array([i.sum() for i in syn.ints])
    np.testing.assert_allclose(img.tic_values(), expected, rtol=1e-5)
    tic = img.tic()
    assert np.isnan(tic[0, 0]) and tic.dtype == np.float32
    y, x = syn.coords[3]
    assert tic[y, x] == pytest.approx(expected[3], rel=1e-5)


@pytest.mark.parametrize("fixture", ["processed", "continuous"])
def test_tic_computed_when_not_declared(request, fixture):
    syn = request.getfixturevalue(fixture)
    img = Image(syn.path)
    object.__setattr__(img.index, "tic", None)
    calls = []
    vals = img.tic_values(progress=calls.append)
    np.testing.assert_allclose(vals, [i.sum() for i in syn.ints], rtol=1e-5)
    assert calls and calls[-1] == 1.0


def test_tic_with_empty_spectra(tmp_path):
    path = write_sparse(
        tmp_path / "e.imzML", [([100, 200], [1, 2]), ([], []), ([150, 160], [4, 0])]
    )
    img = Image(path)
    object.__setattr__(img.index, "tic", None)
    np.testing.assert_allclose(img.tic_values(), [3.0, 0.0, 4.0])


@pytest.mark.parametrize("fixture", ["processed", "continuous"])
def test_binned_matches_histogram(request, fixture):
    syn = request.getfixturevalue(fixture)
    img = Image(syn.path)
    edges = img.bin_edges(10.0)
    assert edges[0] <= img.mz_range[0] and edges[-1] >= img.mz_range[1]
    assert edges[0] % 10 == 0
    X = img.binned(10.0)
    assert X.shape == (img.n_spectra, edges.size - 1) and X.dtype == np.float32
    for i in (0, 9, 20):
        ref, _ = np.histogram(syn.mzs[i], bins=edges, weights=syn.ints[i])
        np.testing.assert_allclose(X[i], ref, rtol=1e-5, atol=1e-3)


def test_binned_matches_pyimzml_reader(processed):
    img = Image(processed.path)
    ref = ImzMLParser(str(processed.path))
    edges = img.bin_edges(25.0)
    X = img.binned(25.0)
    for i in range(img.n_spectra):
        mz, inten = ref.getspectrum(i)
        np.testing.assert_allclose(
            X[i], np.histogram(mz, edges, weights=inten)[0], rtol=1e-5, atol=1e-4
        )


def test_binned_explicit_range_drops_outside(processed):
    img = Image(processed.path)
    X = img.binned(50.0, (200.0, 300.0))
    assert X.shape[1] == 2
    peak = img.binned(50.0, (240.0, 260.0))  # contains the position-encoding peak at 250
    y, x = processed.coords[7]
    assert peak[7, 0] >= y * 10 + x


def test_binned_subset_and_out(processed, tmp_path):
    img = Image(processed.path)
    full = img.binned(10.0)
    idx = np.array([30, 2, 17])
    sub = img.binned(10.0, indices=idx, progress=lambda f: None)
    np.testing.assert_array_equal(sub, full[idx])
    sel = img.select_indices(idx)
    np.testing.assert_array_equal(sel.binned(10.0), full[idx])
    mm = np.lib.format.open_memmap(tmp_path / "x.npy", "w+", np.float32, full.shape)
    mm[:] = 99
    assert img.binned(10.0, out=mm) is mm
    np.testing.assert_array_equal(mm, full)
    with pytest.raises(ValueError, match="shape"):
        img.binned(10.0, out=np.zeros((2, 2), np.float32))
    with pytest.raises(IndexError):
        img.binned(10.0, indices=[999])
    with pytest.raises(ValueError, match="repeat"):
        img.binned(10.0, indices=[1, 1])
    assert img.binned(10.0, indices=[]).shape == (0, full.shape[1])


def test_binned_keeps_the_highest_mz(tmp_path):
    from pyimzml.ImzMLWriter import ImzMLWriter

    path = tmp_path / "top.imzML"
    with ImzMLWriter(str(path), mode="continuous") as wr:
        # the highest m/z is a multiple of the bin width
        wr.addSpectrum(np.array([100.0, 200.0, 300.0]), np.array([1.0, 2.0, 4.0]), (1, 1))
    img = Image(path)
    edges = img.bin_edges(1.0)
    assert edges[0] == 100.0 and edges[-1] == 301.0
    assert img.binned(1.0).sum() == pytest.approx(7.0)


def test_bin_edges_errors(processed):
    img = Image(processed.path)
    with pytest.raises(ValueError, match="empty"):
        img.bin_edges(1.0, (5.0, 5.0))
    with pytest.raises(ValueError, match="positive"):
        img.bin_edges(0.0)


def test_bin_edges_single_mz(tmp_path):
    from pyimzml.ImzMLWriter import ImzMLWriter

    path = tmp_path / "one.imzML"
    with ImzMLWriter(str(path), mode="processed") as wr:
        wr.addSpectrum(np.array([100.0]), np.array([1.0]), (1, 1))
    img = Image(path)
    object.__setattr__(img.index, "mz_min", None)
    assert img.mz_range == (100.0, 100.0)
    edges = img.bin_edges(1.0)
    assert edges.tolist() == [100.0, 101.0]
    assert img.binned(1.0).tolist() == [[1.0]]


@pytest.mark.parametrize("fixture", ["processed", "continuous"])
def test_mean_spectrum(request, fixture):
    syn = request.getfixturevalue(fixture)
    img = Image(syn.path)
    calls = []
    mz, mean = img.mean_spectrum(progress=calls.append)
    assert mz.shape == mean.shape and calls[-1] == 1.0
    total = sum(i.sum() for i in syn.ints) / len(syn.ints)
    assert mean.sum() == pytest.approx(total, rel=1e-4)
    if syn.mode == "continuous":
        np.testing.assert_allclose(mz, syn.mzs[0])
        np.testing.assert_allclose(mean, np.mean(syn.ints, axis=0), rtol=1e-5)


@pytest.mark.parametrize("fixture", ["processed", "continuous"])
def test_mean_spectrum_of_some_spectra(request, fixture):
    syn = request.getfixturevalue(fixture)
    img = Image(syn.path)
    full_mz, _ = img.mean_spectrum()
    picked = [3, 0, 5, 3]  # repeats count once
    mz, mean = img.mean_spectrum(indices=picked)
    np.testing.assert_array_equal(mz, full_mz)  # the same grid as the whole image
    total = sum(syn.ints[i].sum() for i in (0, 3, 5)) / 3
    assert mean.sum() == pytest.approx(total, rel=1e-4)
    if syn.mode == "continuous":
        np.testing.assert_allclose(mean, np.mean([syn.ints[i] for i in (0, 3, 5)], 0), rtol=1e-5)
    with pytest.raises(ValueError, match="no spectra"):
        img.mean_spectrum(indices=[])
    with pytest.raises(IndexError):
        img.mean_spectrum(indices=[-1])
    with pytest.raises(IndexError):
        img.mean_spectrum(indices=[img.n_spectra])


def test_mean_spectrum_single_peak_spectra(tmp_path):
    from pyimzml.ImzMLWriter import ImzMLWriter

    path = tmp_path / "one.imzML"
    with ImzMLWriter(str(path), mode="processed") as wr:
        wr.addSpectrum(np.array([100.0]), np.array([2.0]), (1, 1))
        wr.addSpectrum(np.array([200.0]), np.array([4.0]), (2, 1))
    mz, mean = Image(path).mean_spectrum()
    assert mean.sum() == pytest.approx(3.0)
    assert mz[0] == 100.0


def test_mz_range_without_declared_values(processed):
    img = Image(processed.path)
    object.__setattr__(img.index, "mz_min", None)
    lo, hi = img.mz_range
    assert lo == pytest.approx(min(m.min() for m in processed.mzs))
    assert hi == pytest.approx(max(m.max() for m in processed.mzs))


def test_mz_range_continuous(continuous):
    img = Image(continuous.path)
    object.__setattr__(img.index, "mz_min", None)
    assert img.mz_range == pytest.approx((continuous.mzs[0].min(), continuous.mzs[0].max()))


def test_mz_range_all_empty(tmp_path):
    img = Image(write_sparse(tmp_path / "empty.imzML", [([], [])]))
    object.__setattr__(img.index, "mz_min", None)
    with pytest.raises(ValueError, match="empty"):
        _ = img.mz_range


def test_raster_and_select(processed):
    img = Image(processed.path)
    vals = np.arange(img.n_spectra)
    r = img.raster(vals)
    assert r.dtype == vals.dtype and r[0, 0] == 0
    y, x = processed.coords[4]
    assert r[y, x] == 4
    assert np.isnan(img.raster(vals.astype(float))[0, 0])
    assert img.raster(np.ones((img.n_spectra, 3))).shape == (6, 7, 3)
    with pytest.raises(ValueError):
        img.raster(vals[:3])
    mask = np.zeros(img.shape, bool)
    mask[0, :3] = True
    sel = img.select(mask)
    assert len(sel) == 2 and sel.coords.tolist() == [[0, 1], [0, 2]]
    with pytest.raises(ValueError):
        img.select(mask[:2])
    assert img.select_indices([5, 1]).indices.tolist() == [5, 1]
    with pytest.raises(IndexError):
        img.select_indices([40])


def test_labels_and_classes(processed):
    img = Image(processed.path)
    # nothing labeled: every pixel is unlabeled, and Background is always a class
    assert (img.labels == UNLABELED).all()
    assert [(c.id, c.name) for c in img.label_classes] == [(0, "Background")]
    lab = np.full(img.shape, UNLABELED, np.uint8)
    lab[1, 1:3] = 2
    lab[0, 0] = 1  # no spectrum there
    lab[2, 2] = 0  # Background is a class like the others
    img.save_labels(lab)  # without classes: allowed while none are stored
    np.testing.assert_array_equal(img.labels, lab)
    sel, y = img.labeled_pixels()
    assert len(sel) == 3 and sorted(y.tolist()) == [0, 2, 2]
    classes = [LabelClass(id=1, name="Tumour", color="#ff0000"), LabelClass(id=2, name="Stroma")]
    img.save_labels(lab, classes)
    assert [c.name for c in img.label_classes] == ["Background", "Tumour", "Stroma"]
    assert "Tumour" in img.sidecar.label_classes.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="without a class"):
        img.save_labels(np.full(img.shape, 3, np.uint8))  # checked against stored classes
    with pytest.raises(ValueError, match="without a class"):
        img.save_labels(lab, [LabelClass(id=1, name="only")])
    img.save_label_classes([LabelClass(id=1, name="T"), LabelClass(id=2, name="S")])
    assert img.label_classes[1].name == "T"
    np.testing.assert_array_equal(img.labels, lab)
    with pytest.raises(ValueError, match="shape"):
        img.save_labels(lab[:2])
    with pytest.raises(ValueError, match=r"0\.\.255"):
        img.save_labels(np.full(img.shape, 300))
    np.save(img.sidecar.labels, np.zeros((2, 2), np.uint8))
    assert img.labels.shape == img.shape and (img.labels == UNLABELED).all()


def test_metadata(processed):
    img = Image(processed.path)
    assert img.metadata == ImageMetadata()
    img.save_metadata(ImageMetadata(subject_id="P01", fields={"Organ": "Colon"}))
    assert img.metadata.subject_id == "P01" and img.metadata.fields == {"Organ": "Colon"}
    assert img.sidecar.metadata.exists()


def _png(path, size=(40, 30)):
    path.parent.mkdir(parents=True, exist_ok=True)
    PILImage.new("RGB", size, "white").save(path)
    return path


def test_optical_and_registration(tmp_path, processed):
    img = Image(processed.path)
    assert img.optical is None and img.optical_link is None and img.optical_mpp is None
    assert img.optical_path is None and img.transform is None and img.opticals == []
    opt = _png(tmp_path / "he.png")
    linked = img.link_optical(opt, mpp=(2.0, 2.0))
    assert linked.id == "he" and linked.path == opt and "he.png" in repr(linked)
    assert img.optical_link.path == "he.png" and img.optical_path == opt
    assert img.optical.shape == (30, 40) and img.optical_mpp == (2.0, 2.0)
    first = img.optical
    assert img.optical is first and linked.open() is first  # opened once
    img.link_optical(opt)
    assert img.optical_mpp is None  # Pillow images declare none
    t = AffineTransform.from_params(scale=0.1)
    img.save_transform(t)
    assert img.transform == t and img.sidecar.file("he.registration.npy").exists()
    img.link_optical(opt)  # same image: registration kept
    assert img.transform == t
    with pytest.raises(FileNotFoundError):
        img.link_optical(tmp_path / "missing.png")
    img.save_transform(None)
    assert img.transform is None
    img.save_transform(t)
    img.unlink_optical()
    assert img.optical is None and img.transform is None and not img.sidecar.optical.exists()
    assert not img.sidecar.file("he.registration.npy").exists()
    img.unlink_optical()  # nothing linked: no-op
    with pytest.raises(KeyError):
        img.save_transform(t)
    with pytest.raises(KeyError):
        img.unlink_optical("he")
    img.close()
    img.close()


def test_several_opticals_keep_their_registrations(tmp_path, processed):
    img = Image(processed.path)
    a = _png(tmp_path / "he.png")
    b = _png(tmp_path / "sub" / "he.png", (8, 6))  # same stem: a distinct id
    ta, tb = AffineTransform.from_params(scale=0.1), AffineTransform.from_params(scale=0.2)
    img.link_optical(a)
    img.save_transform(ta)
    img.link_optical(b)
    assert [o.id for o in img.opticals] == ["he-2", "he"]
    assert img.optical_link.path == "sub/he.png" and img.optical.shape == (6, 8)
    assert img.transform is None  # the new image is not registered yet
    img.save_transform(tb)
    assert [o.transform for o in img.opticals] == [tb, ta]
    # switching back keeps both registrations
    img.select_optical(a)
    assert img.optical_path == a and img.transform == ta
    img.select_optical("he-2")
    assert img.transform == tb
    img.select_optical(img.opticals[1])
    assert img.transform == ta
    img.save_transform(None, img.opticals[1].link)
    assert img.opticals[1].transform is None and img.transform == ta
    with pytest.raises(KeyError):
        img.select_optical(tmp_path / "other.png")
    # a fresh instance sees the same order: [0] is the last selected
    assert Image(processed.path).optical_path == a
    img.unlink_optical(b)
    assert [o.id for o in img.opticals] == ["he"]
    assert not img.sidecar.file("he-2.registration.npy").exists()
    img.close()


def test_single_link_sidecar_from_earlier_versions(tmp_path, processed):
    img = Image(processed.path)
    _png(tmp_path / "he.png")
    img.sidecar.directory.mkdir(exist_ok=True)
    img.sidecar.optical.write_text("path: he.png\nmpp: [2.0, 2.0]\n")
    t = AffineTransform.from_params(scale=0.5)
    t.save(img.sidecar.file("registration.npy"))
    assert img.optical_link.id is None and img.optical_mpp == (2.0, 2.0)
    assert img.transform == t  # the plain registration file belongs to the old link
    b = _png(tmp_path / "b.png")
    img.link_optical(b)
    assert img.transform is None
    img.select_optical(img.optical_links[1])  # the old link, which has no id
    assert img.transform == t and img.optical_link.id is None
    img.unlink_optical()
    assert not img.sidecar.file("registration.npy").exists()
    assert [o.id for o in img.opticals] == ["b"]


def test_optical_changed_on_disk_is_reopened(tmp_path, processed):
    img = Image(processed.path)
    a, b = _png(tmp_path / "a.png", (4, 3)), _png(tmp_path / "b.png", (8, 6))
    img.link_optical(a)
    assert img.optical.shape == (3, 4)
    Image(processed.path).link_optical(b)  # another instance changes the sidecar
    assert img.optical.shape == (6, 8)


def test_slide_optical_mpp(tmp_path, processed):
    from .tiff import write_pyramid

    p = tmp_path / "wsi.tif"
    write_pyramid(p, [np.zeros((70, 70, 3), np.uint8)], mpp=0.25)
    img = Image(processed.path)
    img.link_optical(p)
    assert img.optical_mpp == pytest.approx((0.25, 0.25))


def test_find_ibd(tmp_path):
    syn = write_imzml(tmp_path / "x.imzML")
    assert find_ibd(syn.path).name == "x.ibd"
    syn.path.with_suffix(".ibd").rename(tmp_path / "x.IBD")
    found = find_ibd(syn.path)  # x.ibd and x.IBD are one file on macOS and Windows
    assert found.exists() and found.samefile(tmp_path / "x.IBD")
    (tmp_path / "x.IBD").unlink()
    with pytest.raises(FileNotFoundError):
        Image(syn.path)


def test_explicit_ibd(tmp_path):
    syn = write_imzml(tmp_path / "x.imzML")
    ibd = syn.path.with_suffix(".ibd").rename(tmp_path / "other.ibd")
    img = Image(syn.path, ibd)
    assert img.ibd_path == ibd and img.tic().shape == img.shape


def test_crop(tmp_path):
    img = Image(write_two_class(tmp_path / "c.imzML"))
    assert img.crop is None and img.crop_mask.all()
    n_all = len(img.labeled_pixels()[0])
    img.save_crop((2, 0, 6, 4))
    c = img.crop
    assert (c.y0, c.x0, c.y1, c.x1) == (2, 0, 6, 4) and c.shape == (4, 4)
    assert img.crop_mask.sum() == 16 and img.crop_mask[c.slices].all()
    sel, y = img.labeled_pixels()
    assert len(sel) == 12 < n_all and set(y.tolist()) == {1}
    assert (sel.coords[:, 0] >= 2).all() and (sel.coords[:, 0] < 6).all()
    assert len(img.labeled_pixels(crop=False)[0]) == n_all
    assert img.labels.shape == (8, 10)
    img.save_crop(Crop(y0=0, x0=0, y1=8, x1=10))  # whole image: same as none
    assert img.crop is None and not img.sidecar.crop.exists()
    with pytest.raises(ValueError):
        img.save_crop((0, 0, 9, 10))
    with pytest.raises(ValueError):
        img.save_crop((3, 0, 3, 4))
    img.sidecar.crop.write_text("y0: 6\nx0: 8\ny1: 50\nx1: 50\n")
    c = img.crop
    assert (c.y0, c.x0, c.y1, c.x1) == (6, 8, 8, 10)
    img.sidecar.crop.write_text("y0: 0\nx0: 0\ny1: 50\nx1: 50\n")
    assert img.crop is None
    img.save_crop(None)
    assert not img.sidecar.crop.exists()


def test_training_data_roundtrip(tmp_path):
    img = Image(write_two_class(tmp_path / "t.imzML"))
    pixels, y = img.labeled_pixels()
    X = pixels.binned(1.0)
    assert X.shape[0] == y.size == len(pixels)
    left = X[y == 1].mean(0)
    right = X[y == 2].mean(0)
    edges = img.bin_edges(1.0)
    col = lambda mz: int(np.searchsorted(edges, mz, "right") - 1)  # noqa: E731
    assert left[col(150)] > right[col(150)] and right[col(300)] > left[col(300)]


def test_close_releases_optical(tmp_path, processed):
    img = Image(processed.path)
    opt = tmp_path / "he.png"
    PILImage.new("RGB", (4, 3)).save(opt)
    img.link_optical(opt)
    assert img.optical is not None
    img.close()
    assert img._opticals == {}


def test_tic_all_empty(tmp_path):
    img = Image(write_sparse(tmp_path / "e.imzML", [([], []), ([], [])]))
    object.__setattr__(img.index, "tic", None)
    assert img.tic_values().tolist() == [0.0, 0.0]
