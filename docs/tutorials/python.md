# 07 — Read MSI data and annotations in Python

The Python library lets you use the same MSI and imzDesk annotations in your
own scripts or notebooks. You don't need Slicer running or installed to
read these files.

This tutorial requires Python 3.12 or newer:

```sh
pip install imzdesk matplotlib
```

Here we assume the dataset is in `MTBLS12868/`, as described in
[Prepare the workspace](./workspace). We'll use the same sample as in the
workbench tutorials.

## Open the image

```python
from pathlib import Path

import imzdesk
import numpy as np
import matplotlib.pyplot as plt

root = Path("MTBLS12868")
sample = "sample-4a053c679e2c"
path = root / sample / f"{sample}.imzML"

img = imzdesk.Image(path)
print(img.shape)       # (height, width)
print(img.mpp)         # (y_mpp, x_mpp) in microns
print(img.n_spectra)
print(img.spectrum_type, img.mode)
```

For the example sample, the output is:

```text
(250, 202)
(100.0, 100.0)
50500
profile processed
```

Constructing `Image` parses the imzML metadata without reading the entire
binary file. Spectra are accessed using a memory map when needed.

Coordinates in the library are **zero-based (y, x)** (row, column), unlike
the one-based (x, y) coordinates in the original dataset's annotation
CSV. An MSI can have empty pixels: `img.mask` identifies pixels that
actually have a spectrum.

## Inspect spectra and TIC

```python
y, x = img.coords[len(img.coords) // 2]
mz, intensity = img.spectrum(int(y), int(x))

plt.figure()
plt.plot(mz, intensity)
plt.xlabel("m/z")
plt.ylabel("Intensity")
plt.show()

tic = img.tic()
region = tic[img.crop.slices] if img.crop is not None else tic
lo, hi = np.nanpercentile(region, [1, 99])

plt.figure()
plt.imshow(tic, cmap="inferno", vmin=lo, vmax=hi)
plt.xlabel("x (column)")
plt.ylabel("y (row)")
plt.colorbar(label="Total ion current")
plt.show()
```

![The measured profile spectrum of the example pixel, plotted with Matplotlib](/screenshots/python-spectrum.png)

![The TIC raster with the 1st and 99th percentiles used as display limits](/screenshots/python-tic.png)

Here we plot one spectrum and the TIC raster. `tic` has the shape of
the full image, with NaN at pixels that have no spectrum. The result
is not automatically restricted to the crop; you can use
`tic[img.crop.slices]` if a crop exists. Using the percentiles in the crop
for display contrast makes the tissue easier to see without changing the
stored TIC values.

## Read the saved annotations

```python
labels = img.labels
classes = {c.id: c.name for c in img.label_classes}

print(classes)
for cid, name in classes.items():
    print(name, np.count_nonzero(labels == cid))

print("Unlabeled:", np.count_nonzero(labels == imzdesk.UNLABELED))
print("Subject ID:", img.metadata.subject_id)
```

The label raster is shaped like the MSI, and its values are class IDs:
Background is 0 and unlabeled is 255. An image without a saved label
raster reads as unlabeled.

Display the label raster using the actual class colors:

```python
from matplotlib.colors import to_rgb

colors = np.zeros((256, 3))
for c in img.label_classes:
    colors[c.id] = to_rgb(c.color)

alpha = (labels != imzdesk.UNLABELED) & img.mask
overlay = np.dstack((colors[labels], alpha * 0.5))

plt.figure()
plt.imshow(tic, cmap="gray", vmin=lo, vmax=hi)
plt.imshow(overlay)
plt.axis("off")
plt.show()
```

![Prepared Normal, Tumour and Background annotations overlaid on the TIC in Python](/screenshots/python-labels.png)

The coordinates of labels remain in the full MSI frame even if the
workbench has a crop.

## Extract features of annotated pixels

```python
pixels, targets = img.labeled_pixels()
X = pixels.binned(width=1.0)

print(X.shape)         # (number of selected pixels, number of bins)
print(targets.shape)   # one class ID per feature vector
print(pixels.coords)   # positions of the same feature vectors
```

`labeled_pixels()` selects pixels with both a spectrum and a class within
the crop. It includes explicitly labeled Background but excludes
unlabeled pixels. With `crop=False`, you can include annotations outside
the crop.

Binning sums intensities into fixed-width m/z intervals. The library
returns the unnormalized features and does not cache them: keep the
matrix if you need it again. For more details, see [Image.binned()](/api/image#image-binned).

## Access registered optical images

```python
for linked in img.opticals:
    print(linked.path.name, linked.mpp, linked.transform is not None)

if img.opticals:
    linked = img.opticals[0]
    slide = linked.open()
    plt.figure()
    plt.imshow(slide.thumbnail(max_side=800))
    plt.axis("off")
    plt.show()

    if linked.transform is not None:
        # Map the centre of the optical image to MSI pixel coordinates.
        optical_yx = (np.array(slide.shape) - 1) / 2
        print("MSI coordinate:", linked.transform.apply(optical_yx))
```

![Thumbnail of the pathologist-annotated optical image, loaded with imzdesk and displayed by Matplotlib](/screenshots/python-optical.png)

The last-selected optical image appears first. Each association has its
own transform, which maps optical **level-0 pixel coordinates into MSI
pixel coordinates**. Use `linked.transform.inverse()` to map the other
way. The transform is not expressed in physical units; it already
accounts for the fitted relationship between the two pixel frames.

Whole-slide images can be very large. Use `thumbnail()` or
`read_region()` rather than reading the entire level-0 image.

When you're finished, release the open files:

```python
img.close()
```

In scripts, you can also use `with imzdesk.Image(path) as img:` to close
the files automatically.

See the [API reference](/api/) for the full list of properties and methods.

Next: [Build a custom classifier](./python-modeling).
