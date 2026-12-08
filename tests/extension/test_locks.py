import numpy as np
import pytest
from ImzDeskLib.locks import keep_locked

U = 255  # unlabeled


def test_locked_pixels_keep_their_class():
    before = np.array([[0, 0, 1, 1], [2, 2, U, U]], np.uint8)
    # a brush paints class 3 over the whole raster
    after = np.full_like(before, 3)
    out = keep_locked(before, after, {1})
    np.testing.assert_array_equal(out, [[3, 3, 1, 1], [3, 3, 3, 3]])
    # an eraser clears it; Background (0) can be locked too
    out = keep_locked(before, np.full_like(before, U), [0, 2])
    np.testing.assert_array_equal(out, [[0, 0, U, U], [2, 2, U, U]])
    assert out is not before


def test_locked_classes_still_grow():
    before = np.array([[1, U, 2]], np.uint8)
    after = np.array([[1, 1, 1]], np.uint8)  # unlabeled and an unlocked class's pixel join 1
    assert keep_locked(before, after, {1}) is None


def test_nothing_locked_or_nothing_lost():
    before = np.array([[0, 1]], np.uint8)
    assert keep_locked(before, np.array([[U, U]], np.uint8), []) is None
    assert keep_locked(before, before.copy(), {0, 1}) is None
    assert keep_locked(before, np.array([[U, U]], np.uint8), {5}) is None  # not on this image


def test_shapes_must_match():
    with pytest.raises(ValueError, match="shape"):
        keep_locked(np.zeros((2, 2), np.uint8), np.zeros((2, 3), np.uint8), {0})
