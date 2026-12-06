"""Human-readable sidecar files stored next to images.

For an image ``<dir>/<stem>.imzML``, everything imzDesk persists lives in
``<dir>/.imzDesk/`` and is named after the stem (see :class:`SidecarPaths`).
YAML files are UTF-8 and validated with pydantic; arrays are ``.npy``. All
writes are atomic, so a crash never leaves a half-written file.
"""

from imzdesk.sidecar.io import atomic_write, load_yaml, save_array, save_yaml
from imzdesk.sidecar.models import (
    Crop,
    ImageMetadata,
    LabelClass,
    LabelSet,
    OpticalLink,
    OpticalLinks,
)
from imzdesk.sidecar.paths import SIDECAR_DIR, SidecarPaths

__all__ = [
    "SIDECAR_DIR",
    "Crop",
    "ImageMetadata",
    "LabelClass",
    "LabelSet",
    "OpticalLink",
    "OpticalLinks",
    "SidecarPaths",
    "atomic_write",
    "load_yaml",
    "save_array",
    "save_yaml",
]
