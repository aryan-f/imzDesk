"""Pydantic models of the YAML sidecar files."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = ["Crop", "ImageMetadata", "LabelClass", "LabelSet", "OpticalLink", "OpticalLinks"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)


class ImageMetadata(_Model):
    """User-editable metadata of one image.

    Stored in ``<stem>.metadata.yaml``.

    Attributes
    ----------
    subject_id : str
        Subject (patient, animal, …) the sample came from, used e.g. for
        subject-disjoint train/test splits. Empty when unknown.
    fields : dict of str to str
        Arbitrary additional key/value pairs, in insertion order.
    """

    subject_id: str = ""
    fields: dict[str, str] = Field(default_factory=dict)


class Crop(_Model):
    """Rectangle of an image that is shown and modelled; the imzML is never changed.

    Stored in ``<stem>.crop.yaml``. Bounds are half-open pixel indices: rows
    ``y0 <= y < y1`` and columns ``x0 <= x < x1``.

    Attributes
    ----------
    y0, x0 : int
        First row and column inside the crop.
    y1, x1 : int
        One past the last row and column.
    """

    y0: int = Field(ge=0)
    x0: int = Field(ge=0)
    y1: int = Field(gt=0)
    x1: int = Field(gt=0)

    @model_validator(mode="after")
    def _non_empty(self) -> Crop:
        if self.y1 <= self.y0 or self.x1 <= self.x0:
            raise ValueError("crop must have y0 < y1 and x0 < x1")
        return self

    @property
    def shape(self) -> tuple[int, int]:
        """``(height, width)`` of the crop."""
        return self.y1 - self.y0, self.x1 - self.x0

    @property
    def slices(self) -> tuple[slice, slice]:
        """Index a ``(h, w, ...)`` raster with ``raster[crop.slices]``."""
        return slice(self.y0, self.y1), slice(self.x0, self.x1)


class OpticalLink(_Model):
    """Association of an image with one optical image.

    Attributes
    ----------
    path : str
        Location of the optical image, relative to the imzML's directory when
        possible, POSIX-style.
    mpp : tuple of float or None
        Resolution override ``(y_mpp, x_mpp)`` for optical images that do not
        declare one.
    id : str or None
        Short identifier naming the link's own sidecar files, such as its
        registration ``<stem>.<id>.registration.npy``. Links stored by imzDesk
        before images could have several optical images have none; their files
        keep the plain names (``<stem>.registration.npy``).
    """

    path: str
    mpp: tuple[float, float] | None = None
    id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$")

    @property
    def sidecar_prefix(self) -> str:
        """``"<id>."``, or ``""`` for a link without an id."""
        return f"{self.id}." if self.id else ""


class OpticalLinks(_Model):
    """The optical images associated with one image.

    Stored in ``<stem>.optical.yaml``. A file holding a single
    :class:`OpticalLink` (as written by earlier versions) reads as a list of
    one.

    Attributes
    ----------
    links : list of OpticalLink
        Most recently selected first: ``links[0]`` is the optical image shown
        with the MSI.
    """

    links: list[OpticalLink] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _single_link(cls, data: object) -> object:
        if isinstance(data, dict) and "path" in data and "links" not in data:
            return {"links": [data]}
        return data

    @field_validator("links")
    @classmethod
    def _unique(cls, v: list[OpticalLink]) -> list[OpticalLink]:
        ids = [link.id for link in v]
        if len(ids) != len(set(ids)):
            raise ValueError("optical link ids must be unique")
        return v


class LabelClass(_Model):
    """A segmentation class.

    Attributes
    ----------
    id : int
        Value stored in the label raster, ``1``–``255``.
    name : str
        Display name.
    color : str
        Hex colour, ``#rrggbb``.
    """

    id: int = Field(ge=1, le=255)
    name: str
    color: str = Field(default="#808080", pattern=r"^#[0-9a-fA-F]{6}$")


class LabelSet(_Model):
    """The classes used by one image's label raster.

    Stored in ``<stem>.labels.yaml`` next to ``<stem>.labels.npy``, so an
    annotated image is self-describing.

    Attributes
    ----------
    classes : list of LabelClass
        Classes with unique ids.
    """

    classes: list[LabelClass] = Field(default_factory=list)

    @field_validator("classes")
    @classmethod
    def _unique_ids(cls, v: list[LabelClass]) -> list[LabelClass]:
        ids = [c.id for c in v]
        if len(ids) != len(set(ids)):
            raise ValueError("class ids must be unique")
        return v

    def names(self) -> dict[int, str]:
        """Map class ids to names.

        Returns
        -------
        dict of int to str
        """
        return {c.id: c.name for c in self.classes}
