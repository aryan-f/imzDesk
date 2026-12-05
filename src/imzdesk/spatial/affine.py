"""2D affine transforms in ``(y, x)`` convention."""

from __future__ import annotations

import os

import numpy as np

from imzdesk.sidecar.io import save_array

__all__ = ["AffineTransform"]


class AffineTransform:
    """A 2D affine transform acting on ``(y, x)`` points.

    The transform is stored as a 3×3 homogeneous matrix ``M`` so that
    ``[y', x', 1]ᵀ = M · [y, x, 1]ᵀ``. Instances are immutable.

    Parameters
    ----------
    matrix : array-like of shape (3, 3), optional
        Homogeneous matrix. Defaults to the identity.

    Raises
    ------
    ValueError
        If the matrix is not 3×3 with last row ``[0, 0, 1]`` or is singular.

    Examples
    --------
    >>> t = AffineTransform.from_params(translation=(10, 5), scale=2)
    >>> t.apply([1.0, 1.0])
    array([12.,  7.])
    >>> t.inverse().apply([12.0, 7.0])
    array([1., 1.])
    """

    def __init__(self, matrix: np.typing.ArrayLike | None = None) -> None:
        m = np.eye(3) if matrix is None else np.array(matrix, dtype=np.float64)
        if m.shape != (3, 3) or not np.allclose(m[2], [0, 0, 1]):
            raise ValueError("expected a 3×3 matrix with last row [0, 0, 1]")
        if abs(np.linalg.det(m[:2, :2])) < 1e-12:
            raise ValueError("transform is singular")
        self.matrix = m
        self.matrix.flags.writeable = False

    @classmethod
    def from_params(
        cls,
        *,
        translation: tuple[float, float] = (0.0, 0.0),
        rotation: float = 0.0,
        scale: float | tuple[float, float] = 1.0,
    ) -> AffineTransform:
        """Build a transform from translation, rotation and scale.

        The result scales first, then rotates, then translates.

        Parameters
        ----------
        translation : tuple of float, default=(0, 0)
            ``(ty, tx)``.
        rotation : float, default=0
            Counter-clockwise rotation in radians, as seen with y pointing down.
        scale : float or tuple of float, default=1
            Isotropic scale or ``(sy, sx)``.

        Returns
        -------
        AffineTransform
        """
        sy, sx = (scale, scale) if np.isscalar(scale) else scale  # type: ignore[misc]
        c, s = np.cos(rotation), np.sin(rotation)
        m = np.array(
            [[c * sy, -s * sx, translation[0]], [s * sy, c * sx, translation[1]], [0, 0, 1]]
        )
        return cls(m)

    def apply(self, points: np.typing.ArrayLike) -> np.ndarray:
        """Map points through the transform.

        Parameters
        ----------
        points : array-like of shape (n, 2) or (2,)
            ``(y, x)`` points.

        Returns
        -------
        ndarray of float64
            Mapped points, same shape as the input.
        """
        p = np.asarray(points, dtype=np.float64)
        flat = p.reshape(-1, 2)
        out = flat @ self.matrix[:2, :2].T + self.matrix[:2, 2]
        return out.reshape(p.shape)

    __call__ = apply

    def inverse(self) -> AffineTransform:
        """Return the inverse transform.

        Returns
        -------
        AffineTransform
        """
        return AffineTransform(np.linalg.inv(self.matrix))

    def compose(self, other: AffineTransform) -> AffineTransform:
        """Return the transform that applies ``other`` first, then ``self``.

        ``a.compose(b)`` is also written ``a @ b``.

        Parameters
        ----------
        other : AffineTransform
            Transform applied first.

        Returns
        -------
        AffineTransform
        """
        return AffineTransform(self.matrix @ other.matrix)

    def __matmul__(self, other: AffineTransform) -> AffineTransform:
        return self.compose(other)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, AffineTransform) and np.allclose(self.matrix, other.matrix)

    def __hash__(self) -> int:
        return hash(self.matrix.round(9).tobytes())

    def __repr__(self) -> str:
        return f"AffineTransform({np.array2string(self.matrix, precision=4, separator=', ')})"

    def save(self, path: str | os.PathLike) -> None:
        """Atomically save the matrix as ``.npy``.

        Parameters
        ----------
        path : path-like
            Destination.
        """
        save_array(self.matrix, path)

    @classmethod
    def load(cls, path: str | os.PathLike) -> AffineTransform:
        """Load a matrix saved with :meth:`save`.

        Parameters
        ----------
        path : path-like
            Source ``.npy`` file.

        Returns
        -------
        AffineTransform
        """
        return cls(np.load(path, allow_pickle=False))
