"""imzDesk: read imzML mass spectrometry images with their annotations and registrations.

The central class is :class:`Image`. It reads an imzML/ibd pair quickly and
with little memory, and exposes everything the imzDesk workbench stores next
to the image: metadata, segmentation labels and their classes, the crop, the
associated optical images and their registrations.

Examples
--------
>>> import imzdesk
>>> img = imzdesk.Image("slide.imzML")  # doctest: +SKIP
>>> pixels, y = img.labeled_pixels()  # doctest: +SKIP
>>> X = pixels.binned(width=1.0)  # doctest: +SKIP
"""

from importlib.metadata import PackageNotFoundError, version

from imzdesk.image import Image, LinkedOptical, PixelSelection
from imzdesk.optical import OpticalImage, open_optical
from imzdesk.sidecar import (
    BACKGROUND,
    UNLABELED,
    Crop,
    ImageMetadata,
    LabelClass,
    OpticalLink,
    OpticalLinks,
)
from imzdesk.spatial import AffineTransform

try:
    __version__ = version("imzDesk")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0"

__all__ = [
    "BACKGROUND",
    "UNLABELED",
    "AffineTransform",
    "Crop",
    "Image",
    "ImageMetadata",
    "LabelClass",
    "LinkedOptical",
    "OpticalImage",
    "OpticalLink",
    "OpticalLinks",
    "PixelSelection",
    "__version__",
    "open_optical",
]
