"""Landmark registration of an optical image onto an MSI.

The fitted transform maps optical level-0 pixels to MSI pixels, both ``(y, x)``,
and is stored with :meth:`imzdesk.Image.save_transform`, per optical image.
The landmarks themselves are kept next to it, in
``.imzDesk/<stem>.<link id>.landmarks.yaml``, so a registration can be refined
later.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from imzdesk import AffineTransform, Image
from imzdesk.sidecar import OpticalLink, SidecarPaths, load_yaml, save_yaml

Kind = Literal["rigid", "similarity", "affine"]
KINDS: tuple[str, ...] = ("rigid", "similarity", "affine")
MIN_POINTS = {"rigid": 2, "similarity": 2, "affine": 3}


class Landmark(BaseModel):
    """A pair of corresponding points; either side may still be missing.

    Attributes
    ----------
    msi : tuple of float or None
        ``(y, x)`` in MSI pixels.
    optical : tuple of float or None
        ``(y, x)`` in level-0 optical pixels.
    """

    model_config = ConfigDict(extra="ignore")

    msi: tuple[float, float] | None = None
    optical: tuple[float, float] | None = None


class LandmarkSet(BaseModel):
    """Landmarks of one image pair and the transform kind fitted to them."""

    model_config = ConfigDict(extra="ignore")

    kind: Kind = "affine"
    landmarks: list[Landmark] = Field(default_factory=list)

    def pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Complete pairs as ``(optical, msi)`` arrays of shape ``(n, 2)``."""
        done = [lm for lm in self.landmarks if lm.msi is not None and lm.optical is not None]
        opt = np.array([lm.optical for lm in done], dtype=np.float64).reshape(-1, 2)
        msi = np.array([lm.msi for lm in done], dtype=np.float64).reshape(-1, 2)
        return opt, msi


def landmarks_path(image_path: str | Path, link: OpticalLink | None = None) -> Path:
    """``.imzDesk/<stem>.<link id>.landmarks.yaml`` (``<stem>.landmarks.yaml`` without an id)."""
    prefix = link.sidecar_prefix if link is not None else ""
    return SidecarPaths(image_path).file(f"{prefix}landmarks.yaml")


def load_landmarks(image: Image, link: OpticalLink | None = None) -> LandmarkSet:
    """Stored landmarks of an optical image (default: the current one); empty when none."""
    return load_yaml(LandmarkSet, landmarks_path(image.path, link or image.optical_link))


def save_landmarks(
    image: Image, landmarks: LandmarkSet | None, link: OpticalLink | None = None
) -> None:
    """Persist landmarks of an optical image (default: the current one).

    ``None`` or an empty set deletes the file.
    """
    path = landmarks_path(image.path, link or image.optical_link)
    if landmarks is None or not landmarks.landmarks:
        path.unlink(missing_ok=True)
    else:
        save_yaml(landmarks, path)


@dataclass(frozen=True)
class FitResult:
    """Outcome of :func:`fit`.

    Attributes
    ----------
    transform : AffineTransform
        Source pixels → destination pixels.
    kind : str
        Transform family that was fitted.
    residuals_um : ndarray of shape (n,)
        Distance between each mapped source point and its destination, µm.
    rmse_um : float
        Root mean square of the residuals, µm.
    """

    transform: AffineTransform
    kind: str
    residuals_um: np.ndarray
    rmse_um: float


def fit(
    src: np.typing.ArrayLike,
    dst: np.typing.ArrayLike,
    kind: str = "affine",
    *,
    src_mpp: tuple[float, float] = (1.0, 1.0),
    dst_mpp: tuple[float, float] = (1.0, 1.0),
) -> FitResult:
    """Fit a transform mapping ``src`` points onto ``dst`` points.

    The fit happens in microns, so a rigid transform is rigid in space even
    when the two images have different, anisotropic pixels. The returned
    transform maps ``src`` pixels to ``dst`` pixels. Rigid and similarity fits
    use the closed-form method of Umeyama (1991) without reflections; affine
    fits use linear least squares.

    Raises
    ------
    ValueError
        With too few or degenerate points.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown transform kind {kind!r}")
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if src.shape != dst.shape:
        raise ValueError("src and dst must have the same number of points")
    if len(src) < MIN_POINTS[kind]:
        raise ValueError(f"a {kind} fit needs at least {MIN_POINTS[kind]} landmark pairs")
    s_src, s_dst = np.diag([*src_mpp, 1.0]), np.diag([*dst_mpp, 1.0])
    a = src * np.asarray(src_mpp)
    b = dst * np.asarray(dst_mpp)
    if kind == "affine":
        design = np.hstack([a, np.ones((len(a), 1))])
        if np.linalg.matrix_rank(design) < 3:
            raise ValueError("an affine fit needs landmarks that are not on one line")
        sol, *_ = np.linalg.lstsq(design, b, rcond=None)
        m_um = np.eye(3)
        m_um[:2, :] = sol.T
    else:
        m_um = _umeyama(a, b, with_scale=kind == "similarity")
    residuals = np.linalg.norm(AffineTransform(m_um).apply(a) - b, axis=1)
    return FitResult(
        transform=AffineTransform(np.linalg.inv(s_dst) @ m_um @ s_src),
        kind=kind,
        residuals_um=residuals,
        rmse_um=float(np.sqrt(np.mean(residuals**2))),
    )


def _umeyama(src: np.ndarray, dst: np.ndarray, *, with_scale: bool) -> np.ndarray:
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = (sc**2).sum() / len(src)
    if var_s < 1e-12:
        raise ValueError("landmarks must not all coincide")
    cov = dc.T @ sc / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[1, 1] = -1
    r = u @ sign @ vt
    scale = (d * np.diag(sign)).sum() / var_s if with_scale else 1.0
    m = np.eye(3)
    m[:2, :2] = scale * r
    m[:2, 2] = mu_d - scale * r @ mu_s
    return m


def default_transform(
    optical_shape: tuple[int, int],
    optical_mpp: tuple[float, float] | None,
    msi_shape: tuple[int, int],
    msi_mpp: tuple[float, float] | None,
) -> AffineTransform:
    """A starting transform before any registration: scale only, top-left aligned.

    With both resolutions known the optical image keeps its physical size;
    otherwise it is stretched over the MSI.
    """
    if optical_mpp is not None and msi_mpp is not None:
        sy, sx = optical_mpp[0] / msi_mpp[0], optical_mpp[1] / msi_mpp[1]
    else:
        sy, sx = msi_shape[0] / optical_shape[0], msi_shape[1] / optical_shape[1]
    return AffineTransform(np.diag([sy, sx, 1.0]))
