import numpy as np
import pytest
from PIL import Image as PILImage
from PIL import UnidentifiedImageError

from imzdesk.optical import OpticalImage, PillowImage, SlideImage, open_optical

from .tiff import write_pyramid


@pytest.fixture
def png(tmp_path):
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 255, (1100, 1500, 3), dtype=np.uint8)
    p = tmp_path / "he.png"
    PILImage.fromarray(arr).save(p)
    return p, arr


@pytest.fixture
def wsi(tmp_path):
    rng = np.random.default_rng(1)
    base = rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)
    p = tmp_path / "wsi.tif"
    write_pyramid(p, [base, base[::2, ::2], base[::4, ::4]], mpp=0.5)
    return p, base


def test_pillow_levels_and_regions(png):
    p, arr = png
    img = open_optical(p)
    assert isinstance(img, PillowImage) and isinstance(img, OpticalImage)
    assert img.shape == (1100, 1500) and img.mpp is None and img.n_levels == 3
    assert img.level_shapes[1] == (550, 750)
    assert img.level_downsamples[0] == 1 and img.best_level(2.5) == 1 and img.best_level(1) == 0
    np.testing.assert_array_equal(img.read_region(10, 20, 5, 6), arr[10:15, 20:26])
    region = img.read_region(-2, -3, 4, 5)
    assert (region[:2] == 255).all() and (region[2:, 3:] == arr[:2, :2]).all()
    assert (img.read_region(5000, 5000, 3, 3) == 255).all()
    np.testing.assert_array_equal(img.read_level(0), arr)
    assert img.read_level(2).shape == (275, 375, 3)
    assert max(img.thumbnail(100).shape[:2]) == 100
    assert "PillowImage" in repr(img)
    with img:
        pass


def test_small_image_thumbnail_upscales(tmp_path):
    p = tmp_path / "a.jpg"
    PILImage.new("RGB", (20, 10), (10, 200, 30)).save(p)
    img = open_optical(p)
    assert img.n_levels == 1
    assert img.thumbnail(40).shape == (20, 40, 3)


def test_plain_tiff_goes_to_pillow(tmp_path):
    p = tmp_path / "a.tif"
    PILImage.new("RGB", (20, 10)).save(p)
    assert isinstance(open_optical(p), PillowImage)


def test_pyramidal_tiff_goes_to_openslide(wsi):
    p, base = wsi
    img = open_optical(p)
    assert isinstance(img, SlideImage)
    assert img.shape == (200, 300) and img.n_levels == 3
    assert img.mpp == pytest.approx((0.5, 0.5))
    np.testing.assert_array_equal(img.read_region(10, 20, 5, 6), base[10:15, 20:26])
    np.testing.assert_array_equal(img.read_level(1), base[::2, ::2])
    region = img.read_region(195, 295, 10, 10)
    assert (region[5:, :] == 255).all() and (region[:5, :5] == base[195:, 295:]).all()
    img.close()
    img.close()
    with pytest.raises(ValueError, match="closed"):
        _ = img.slide


def test_slide_without_resolution(tmp_path):
    p = tmp_path / "nores.tif"
    write_pyramid(p, [np.zeros((70, 70, 3), np.uint8)])
    with open_optical(p) as img:
        assert img.mpp is None


def test_missing_and_unreadable(tmp_path):
    with pytest.raises(FileNotFoundError):
        open_optical(tmp_path / "x.png")
    junk = tmp_path / "junk.png"
    junk.write_bytes(b"not an image")
    with pytest.raises(UnidentifiedImageError):
        open_optical(junk)


def test_thumbnail_at_native_size(png):
    p, arr = png
    np.testing.assert_array_equal(open_optical(p).thumbnail(1500), arr)
