# API Reference

The `imzdesk` package reads [imzML](https://ms-imaging.org/imzml/) mass
spectrometry images together with everything the imzDesk workbench stores
next to them: metadata, segmentation labels, the crop, the associated optical
image and its registration. It is small on purpose: it has no GUI, no cache
and no modelling code, so it fits into any pipeline (scikit-learn, PyTorch, …).

```bash
pip install imzdesk
```

## Quick start

```python
import imzdesk

img = imzdesk.Image("data/slide.imzML")  # parses the XML, memory-maps the .ibd
img.shape, img.mpp  # (height, width), (y_mpp, x_mpp) in µm

tic = img.tic()  # (h, w) float32, NaN where there is no spectrum
mz, intensity = img.spectrum(10, 20)  # one pixel, as (y, x)

# Training data from the annotations made in the workbench
pixels, y = img.labeled_pixels()  # annotated pixels inside the crop, class ids
X = pixels.binned(width=1.0)  # (k, n_bins) float32 features
names = {c.id: c.name for c in img.label_classes}
```

`binned()` reads the whole file once per call. Keep the result if you need it
again, or pass `out=` a [`numpy.memmap`](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html)
to keep it on disk. To bin several images into feature matrices with identical
columns, give the same `width` and `mz_range`. Default ranges align bin edges to
multiples of the width, but different images may have different start and end
points. See the [Python modeling tutorial](/tutorials/python-modeling).

## Optical images

An image can have several associated optical images, each with its own
registration. `Image.opticals` lists them with the one last selected in the
workbench first, so `img.opticals[0]` is the image you last worked on:

```python
for linked in img.opticals:
    print(linked.id, linked.path, linked.transform is not None)

he = img.opticals[0]
slide = he.open()  # OpticalImage (Pillow or OpenSlide)
T = he.transform  # optical level-0 px -> MSI px, or None if not registered
```

`img.optical` and `img.transform` are shortcuts for the first one.

## Conventions

- Points are `(y, x)` (row, column) and arrays are indexed `array[y, x]`.
  Raster shapes are `(height, width)`, with channels last.
- Distances are in microns; resolution is microns per pixel, `(y_mpp, x_mpp)`.
  Pixels may be anisotropic.
- Label rasters are `uint8` class ids: `0` is always *Background* (`imzdesk.BACKGROUND`),
  `255` marks unlabeled pixels (`imzdesk.UNLABELED`), and `1`–`254` are the other classes.
- The registration maps **optical level-0 pixels → MSI pixels**.

## Sidecar files

For an image `<dir>/<stem>.imzML`, imzDesk keeps its data in `<dir>/.imzDesk/`.
The image file itself is never modified.

| File | Content | API |
| --- | --- | --- |
| `<stem>.metadata.yaml` | Subject ID and custom key/value fields | `Image.metadata`, `Image.save_metadata()` |
| `<stem>.labels.npy` | `(h, w)` uint8 label raster | `Image.labels`, `Image.save_labels()` |
| `<stem>.labels.yaml` | Class id → name and colour | `Image.label_classes`, `Image.save_label_classes()` |
| `<stem>.crop.yaml` | Region of interest | `Image.crop`, `Image.save_crop()` |
| `<stem>.optical.yaml` | Associated optical images (id, path, optional µm/px override), last selected first | `Image.opticals`, `Image.link_optical()`, `Image.select_optical()` |
| `<stem>.<id>.registration.npy` | 3×3 affine matrix of optical image `<id>`, optical px → MSI px | `LinkedOptical.transform`, `Image.save_transform()` |

YAML files are UTF-8 and human-readable. All writes are atomic. Applications
may store additional files in the same directory through
`SidecarPaths.file()`; the Slicer extension keeps its landmarks and caches there.
