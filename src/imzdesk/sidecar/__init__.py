"""Human-readable sidecar files stored next to images.

For an image ``<dir>/<stem>.imzML``, everything imzDesk persists lives in
``<dir>/.imzDesk/`` and is named after the stem (see :class:`SidecarPaths`).
YAML files are UTF-8 and validated with pydantic; arrays are ``.npy``. All
writes are atomic, so a crash never leaves a half-written file. Every YAML
file records the :data:`SIDECAR_FORMAT` it was written in.
"""

from imzdesk.sidecar.io import (
    SIDECAR_FORMAT,
    SidecarFormatError,
    atomic_write,
    check_format,
    load_yaml,
    save_array,
    save_yaml,
)
from imzdesk.sidecar.models import (
    BACKGROUND,
    BACKGROUND_NAME,
    UNLABELED,
    Crop,
    ImageMetadata,
    LabelClass,
    LabelSet,
    OpticalLink,
    OpticalLinks,
)
from imzdesk.sidecar.paths import SIDECAR_DIR, SidecarPaths

__all__ = [
    "BACKGROUND",
    "BACKGROUND_NAME",
    "SIDECAR_DIR",
    "SIDECAR_FORMAT",
    "UNLABELED",
    "Crop",
    "ImageMetadata",
    "LabelClass",
    "LabelSet",
    "OpticalLink",
    "OpticalLinks",
    "SidecarFormatError",
    "SidecarPaths",
    "atomic_write",
    "check_format",
    "load_yaml",
    "save_array",
    "save_yaml",
]
