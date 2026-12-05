# Python API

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

img = imzdesk.Image("data/slide.imzML")       # parses the XML, memory-maps the .ibd
img.shape, img.mpp                             # (height, width), (y_mpp, x_mpp) in µm

tic = img.tic()                                # (h, w) float32, NaN where there is no spectrum
mz, intensity = img.spectrum(10, 20)           # one pixel, as (y, x)

# Training data from the annotations made in the workbench
pixels, y = img.labeled_pixels()               # annotated pixels inside the crop, class ids
X = pixels.binned(width=1.0)                   # (k, n_bins) float32 features
names = {c.id: c.name for c in img.label_classes}
```

`binned()` reads the whole file once per call. Keep the result if you need it
again, or pass `out=` a [`numpy.memmap`](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html)
to keep it on disk. To bin several images onto the same grid, give the same
`mz_range` (or rely on the default, which aligns bin edges to multiples of the
width).

## Conventions

- Points are `(y, x)` (row, column) and arrays are indexed `array[y, x]`.
  Raster shapes are `(height, width)`, with channels last.
- Distances are in microns; resolution is microns per pixel, `(y_mpp, x_mpp)`.
  Pixels may be anisotropic.
- Label rasters are `uint8`; `0` means unlabeled, `1`–`255` are class ids.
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
| `<stem>.optical.yaml` | Path of the optical image, optional µm/px override | `Image.optical_link`, `Image.set_optical()` |
| `<stem>.registration.npy` | 3×3 affine matrix, optical px → MSI px | `Image.transform`, `Image.save_transform()` |

YAML files are UTF-8 and human-readable. All writes are atomic. Applications
may store additional files in the same directory through
`SidecarPaths.file()`; the Slicer extension keeps its landmarks and caches there.
