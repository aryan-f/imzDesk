import numpy as np
import pytest

from imzdesk import AffineTransform


def test_identity_and_apply():
    t = AffineTransform()
    np.testing.assert_array_equal(t.apply([[1, 2]]), [[1, 2]])
    assert t([3.0, 4.0]).shape == (2,)


def test_from_params_inverse_compose(tmp_path):
    t = AffineTransform.from_params(translation=(5, -3), rotation=0.3, scale=(2, 0.5))
    pts = np.random.default_rng(0).uniform(0, 100, (10, 2))
    np.testing.assert_allclose(t.inverse().apply(t.apply(pts)), pts)
    np.testing.assert_allclose((t @ t.inverse()).matrix, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(t.compose(AffineTransform()).matrix, t.matrix)
    t.save(tmp_path / "sub" / "t.npy")
    assert AffineTransform.load(tmp_path / "sub" / "t.npy") == t
    assert hash(t) == hash(AffineTransform(t.matrix.copy()))
    assert "AffineTransform" in repr(t)
    assert t != "x"


def test_scale_then_rotate_then_translate():
    t = AffineTransform.from_params(translation=(10, 5), rotation=np.pi / 2, scale=2)
    # (1, 0) → scaled (2, 0) → rotated (0, 2)… in (y, x): rotation maps y-axis to x-axis
    np.testing.assert_allclose(t.apply([1.0, 0.0]), [10.0, 7.0], atol=1e-12)


def test_matrix_is_read_only():
    t = AffineTransform()
    with pytest.raises(ValueError):
        t.matrix[0, 0] = 2


def test_invalid_matrices():
    with pytest.raises(ValueError, match="3×3"):
        AffineTransform(np.eye(2))
    with pytest.raises(ValueError, match="singular"):
        AffineTransform(np.diag([0.0, 0.0, 1.0]))
