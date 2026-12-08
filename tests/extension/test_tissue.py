import numpy as np
import pytest
from ImzDeskLib.tissue import (
    background_mask,
    otsu_threshold,
    sample_on_msi,
    saturation,
    slide_threshold,
)
from PIL import Image as PILImage

from imzdesk.optical import PillowImage
from imzdesk.spatial import AffineTransform

PINK = (200, 80, 150)
GLASS = (245, 245, 242)


@pytest.fixture
def slide(tmp_path):
    """A 600×800 slide: white glass with a pink tissue disc of radius 150 at (300, 400)."""
    yy, xx = np.mgrid[:600, :800]
    rgb = np.empty((600, 800, 3), np.uint8)
    rgb[:] = GLASS
    disc = (yy - 300) ** 2 + (xx - 400) ** 2 <= 150**2
    rgb[disc] = PINK
    rng = np.random.default_rng(0)
    rgb = np.clip(rgb + rng.normal(0, 3, rgb.shape), 0, 255).astype(np.uint8)
    path = tmp_path / "slide.png"
    PILImage.fromarray(rgb).save(path)
    image = PillowImage(path)
    yield image
    image.close()


def test_saturation():
    s = saturation(np.array([[255, 255, 255], [255, 0, 0], [0, 0, 0], [100, 50, 50]]))
    np.testing.assert_allclose(s, [0, 1, 0, 0.5])


def test_otsu_threshold_splits_two_modes():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(0.05, 0.01, 5000), rng.normal(0.6, 0.05, 2000)])
    t = otsu_threshold(np.clip(values, 0, 1))
    assert 0.15 < t < 0.45
    assert otsu_threshold(np.full(10, 0.3)) == 1.0  # one value: nothing to split


def test_slide_threshold(slide):
    t = slide_threshold(slide)
    assert saturation(np.array(GLASS)) < t < saturation(np.array(PINK))


def test_sample_on_msi_follows_the_registration(slide):
    # 10 optical pixels per MSI pixel, MSI (0, 0) at optical (5, 105)
    t = AffineTransform(np.array([[0.1, 0, -0.5], [0, 0.1, -10.5], [0, 0, 1]]))
    colours, inside = sample_on_msi(slide, t, (60, 80), samples=2)
    assert colours.shape == (60, 80, 4, 3) and inside.shape == (60, 80, 4)
    assert inside[:, :70].all() and not inside[:, 70:].any()  # optical x ends at 800
    centre = colours[30, 30].astype(int)  # optical (305, 405): inside the disc
    assert np.abs(centre - PINK).max() < 15
    assert np.abs(colours[2, 2].astype(int) - GLASS).max() < 15


def test_background_mask(slide):
    t = AffineTransform(np.array([[0.1, 0, -0.5], [0, 0.1, -10.5], [0, 0, 1]]))
    seen = []
    bg = background_mask(slide, t, (60, 80), progress=seen.append)
    assert seen[-1] == pytest.approx(1.0)
    yy, xx = np.mgrid[:60, :80]
    # MSI pixel centres in optical coordinates
    oy, ox = yy * 10 + 5, xx * 10 + 105
    r = np.hypot(oy - 300, ox - 400)
    assert bg[(r > 160) & (xx < 69)].all()  # glass well away from the disc
    assert not bg[r < 140].any()  # tissue
    assert not bg[:, 70:].any()  # off the slide: unknown, never background


def test_background_mask_picks_a_coarse_level(slide):
    # 100 optical pixels per MSI pixel: a coarser level is read, same answer
    t = AffineTransform(np.array([[0.01, 0, 0], [0, 0.01, 0], [0, 0, 1]]))
    bg = background_mask(slide, t, (6, 8))
    assert bg[1, 1] and not bg[3, 4]  # (0, 0) is mostly off the slide
    assert not bg[0, 0]


def test_background_mask_includes_enclosed_glass(tmp_path):
    """A tissue ring with glass inside: the hole is background too."""
    yy, xx = np.mgrid[:400, :400]
    r = np.hypot(yy - 200, xx - 200)
    rgb = np.empty((400, 400, 3), np.uint8)
    rgb[:] = GLASS
    rgb[(r > 60) & (r < 120)] = PINK
    path = tmp_path / "ring.png"
    PILImage.fromarray(rgb).save(path)
    image = PillowImage(path)
    t = AffineTransform(np.array([[0.1, 0, -0.45], [0, 0.1, -0.45], [0, 0, 1]]))
    bg = background_mask(image, t, (40, 40))
    image.close()
    assert bg[20, 20]  # the hole in the middle
    assert bg[2, 2] and bg[37, 37]  # outside the ring
    assert not bg[20, 9]  # on the ring


@pytest.mark.parametrize(
    ("rows", "cols", "background"),
    [(4, 12, True), (4, 16, False), (16, 16, False)],
)
def test_background_mask_leans_to_tissue(tmp_path, rows, cols, background):
    """A pixel a quarter or more on tissue is tissue.

    One MSI pixel covers optical pixels 0–15; its 4 × 4 samples sit at 1.5,
    5.5, 9.5 and 13.5 along each axis. Tissue over rows 0–3 and columns 0–11
    covers 3 samples (background), over columns 0–15 a quarter (tissue).
    """
    big = np.empty((64, 64, 3), np.uint8)
    big[:] = GLASS
    big[:rows, :cols] = PINK
    big[32:, 32:] = PINK  # tissue elsewhere, for a meaningful threshold
    path = tmp_path / "mixed.png"
    PILImage.fromarray(big).save(path)
    image = PillowImage(path)
    t = AffineTransform(np.array([[1 / 16, 0, -7.5 / 16], [0, 1 / 16, -7.5 / 16], [0, 0, 1]]))
    bg = background_mask(image, t, (2, 2))
    image.close()
    assert bool(bg[0, 0]) is background
