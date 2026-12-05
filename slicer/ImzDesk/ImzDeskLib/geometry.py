"""Pixel ↔ Slicer RAS geometry.

Rasters are shown as one-slice volumes whose voxel ``(i, j) = (x, y)`` has its
centre at RAS ``(-x · sx, -y · sy, 0)`` (directions ``diag(-1, -1, 1)``), so rows
run top to bottom and columns left to right in the axial view. Pixel
coordinates are continuous with integers at pixel centres, as in landmark files.
"""

from __future__ import annotations

import numpy as np

UNKNOWN_MPP = 100.0
"""Resolution (µm per pixel) assumed for images that do not state one."""


def spacing_mm(mpp: tuple[float, float] | None) -> tuple[float, float]:
    """``(sx, sy)`` voxel size in mm for a ``(y_mpp, x_mpp)`` resolution."""
    y_mpp, x_mpp = mpp if mpp else (UNKNOWN_MPP, UNKNOWN_MPP)
    return x_mpp / 1000, y_mpp / 1000


def yx_to_ras(spacing: tuple[float, float]) -> np.ndarray:
    """3×3 matrix mapping homogeneous ``(y, x, 1)`` to ``(R, A, 1)``."""
    sx, sy = spacing
    return np.array([[0.0, -sx, 0.0], [-sy, 0.0, 0.0], [0.0, 0.0, 1.0]])


def ras_to_yx(spacing: tuple[float, float], ras: np.typing.ArrayLike) -> np.ndarray:
    """Pixel ``(y, x)`` of RAS points of shape ``(n, 2+)``."""
    ras = np.atleast_2d(np.asarray(ras, dtype=np.float64))
    sx, sy = spacing
    return np.stack([-ras[:, 1] / sy, -ras[:, 0] / sx], axis=1)


def embed(m3: np.ndarray) -> np.ndarray:
    """Lift a 3×3 ``(R, A, 1)`` transform to a 4×4 RAS transform (S unchanged)."""
    m4 = np.eye(4)
    m4[np.ix_([0, 1, 3], [0, 1, 3])] = m3
    return m4


def level_geometry(
    level0_spacing: tuple[float, float], downsample: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Spacing and origin of a downsampled pyramid level in level-0 RAS.

    Level pixel ``i`` covers level-0 pixels ``[i·d, (i+1)·d)``, so its centre
    lies at level-0 coordinate ``(i + 0.5)·d − 0.5``.

    Returns
    -------
    spacing : tuple of float
        ``(sx, sy)`` in mm.
    origin : tuple of float
        ``(R, A)`` of voxel ``(0, 0)``.
    """
    sx, sy = level0_spacing
    dy, dx = downsample
    return (sx * dx, sy * dy), (-sx * (0.5 * dx - 0.5), -sy * (0.5 * dy - 0.5))


def registration_ras(
    transform: np.ndarray,
    optical_spacing: tuple[float, float],
    msi_spacing: tuple[float, float],
) -> np.ndarray:
    """4×4 RAS→RAS matrix placing the optical image (level-0 RAS frame) onto the MSI.

    Parameters
    ----------
    transform : ndarray of shape (3, 3)
        Optical level-0 ``(y, x)`` → MSI ``(y, x)``.
    optical_spacing, msi_spacing : tuple of float
        Level-0 optical and MSI voxel sizes ``(sx, sy)``, mm.
    """
    t = np.asarray(transform, dtype=np.float64)
    m3 = yx_to_ras(msi_spacing) @ t @ np.linalg.inv(yx_to_ras(optical_spacing))
    return embed(m3)


def pick_level(
    level_downsamples: list[float],
    level_shapes: list[tuple[int, int]],
    optical_mpp: tuple[float, float] | None,
    msi_mpp: tuple[float, float] | None,
    max_side: int = 4096,
    detail: float = 4.0,
) -> int:
    """Pyramid level to display: about ``detail`` optical pixels per MSI pixel.

    The coarsest level that is at least that detailed is chosen, unless its
    longer side would exceed ``max_side``, in which case coarser levels are
    used until it fits (or the last level is reached).
    """
    if optical_mpp is not None and msi_mpp is not None:
        target = min(msi_mpp) / detail / min(optical_mpp)
    else:
        target = max(max(level_shapes[0]) / max_side, 1.0)
    best = 0
    for i, d in enumerate(level_downsamples):
        if d <= max(target, 1.0) * 1.001:
            best = i
    while best < len(level_shapes) - 1 and max(level_shapes[best]) > max_side:
        best += 1
    return best


def crop_to_ras(
    crop: tuple[int, int, int, int], spacing: tuple[float, float]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Centre ``(R, A)`` and radius ``(r_R, r_A)`` of the region ``(y0, x0, y1, x1)`` (half-open)."""
    y0, x0, y1, x1 = crop
    sx, sy = spacing
    centre = (-((x0 + x1) / 2 - 0.5) * sx, -((y0 + y1) / 2 - 0.5) * sy)
    return centre, ((x1 - x0) / 2 * sx, (y1 - y0) / 2 * sy)


def ras_to_crop(
    bounds: tuple[float, float, float, float],
    spacing: tuple[float, float],
    shape: tuple[int, int],
) -> tuple[int, int, int, int]:
    """Pixel region ``(y0, x0, y1, x1)`` covered by RAS bounds ``(R_min, R_max, A_min, A_max)``.

    Edges are rounded to the nearest pixel border and clipped to the image;
    the result always holds at least one pixel.
    """
    r_min, r_max, a_min, a_max = bounds
    sx, sy = spacing
    h, w = shape
    x0, x1 = round(-r_max / sx + 0.5), round(-r_min / sx + 0.5)
    y0 = round(-a_max / sy + 0.5)
    y1 = round(-a_min / sy + 0.5)
    x0, x1 = min(max(x0, 0), w - 1), min(max(x1, 1), w)
    y0, y1 = min(max(y0, 0), h - 1), min(max(y1, 1), h)
    return y0, x0, max(y1, y0 + 1), max(x1, x0 + 1)
