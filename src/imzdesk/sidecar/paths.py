"""Where the sidecar files of an image live."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from imzdesk.sidecar.models import OpticalLink

__all__ = ["SIDECAR_DIR", "SidecarPaths"]

SIDECAR_DIR = ".imzDesk"
"""Name of the hidden directory that holds sidecar files, next to the images."""


class SidecarPaths:
    """Locations of the sidecar files of one image.

    For an image ``<dir>/<stem>.imzML`` every sidecar is
    ``<dir>/.imzDesk/<stem>.<suffix>``.

    Parameters
    ----------
    image_path : path-like
        Path to the ``.imzML`` file. It is not resolved, so a symlinked image
        keeps its sidecars next to the link.

    Attributes
    ----------
    image : Path
        Absolute path of the image.
    stem : str
        File stem of the image.
    directory : Path
        The ``.imzDesk`` directory.
    """

    def __init__(self, image_path: str | os.PathLike) -> None:
        self.image = Path(os.path.abspath(image_path))
        self.stem = self.image.stem
        self.directory = self.image.parent / SIDECAR_DIR

    def file(self, suffix: str) -> Path:
        """Path of the sidecar ``<stem>.<suffix>``.

        Applications can use this to store their own files alongside the ones
        defined here.

        Parameters
        ----------
        suffix : str
            Everything after the stem, e.g. ``"landmarks.yaml"``.

        Returns
        -------
        Path
        """
        return self.directory / f"{self.stem}.{suffix}"

    @property
    def metadata(self) -> Path:
        """``<stem>.metadata.yaml``: :class:`~imzdesk.sidecar.ImageMetadata`."""
        return self.file("metadata.yaml")

    @property
    def crop(self) -> Path:
        """``<stem>.crop.yaml``: :class:`~imzdesk.sidecar.Crop`."""
        return self.file("crop.yaml")

    @property
    def optical(self) -> Path:
        """``<stem>.optical.yaml``: :class:`~imzdesk.sidecar.OpticalLinks`."""
        return self.file("optical.yaml")

    def registration(self, link: OpticalLink) -> Path:
        """``<stem>.<id>.registration.npy``: 3×3 affine, optical level-0 px → MSI px.

        Parameters
        ----------
        link : OpticalLink
            The optical image registered. A link without an id uses
            ``<stem>.registration.npy``.

        Returns
        -------
        Path
        """
        return self.file(f"{link.sidecar_prefix}registration.npy")

    @property
    def labels(self) -> Path:
        """``<stem>.labels.npy``: ``(h, w)`` uint8 ids, ``0`` = Background, ``255`` = unlabeled."""
        return self.file("labels.npy")

    @property
    def label_classes(self) -> Path:
        """``<stem>.labels.yaml``: :class:`~imzdesk.sidecar.LabelSet`."""
        return self.file("labels.yaml")
