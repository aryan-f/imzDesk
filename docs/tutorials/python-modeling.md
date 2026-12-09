# 08 — Build a custom classifier in Python

This tutorial shows how to integrate MSI data and imzDesk annotations into
a scikit-learn pipeline. We'll assemble a common feature matrix across the
annotated images, evaluate a PCA-LDA classifier, and put its held-out
predictions back into image coordinates.

Use the annotated cohort from [Evaluate a classifier](./modeling), and
install the Python library and analysis dependencies:

```sh
pip install imzdesk scikit-learn matplotlib
```

## Read the annotations

We use the three tutorial classes, treating their IDs consistently across
images. We'll check the ID-to-name mapping instead of assuming that numeric
IDs always mean the same thing.

```python
from pathlib import Path

import imzdesk
import numpy as np

root = Path("MTBLS12868")
paths = sorted(root.glob("sample-*/*.imzML"))
class_ids = np.array([0, 1, 2], dtype=np.uint8)
expected = {0: "Background", 1: "Normal", 2: "Tumour"}

# Use the same 1 Da bins for every image, including the upper endpoint
# of the acquisition's nominal m/z range.
width = 1.0
mz_range = (50.0, 1501.0)
# Keep the example manageable on an ordinary workstation.
rng = np.random.default_rng(0)
max_pixels_per_class = 1000

features, targets, groups, positions, image_ids = [], [], [], [], []

for path in paths:
    with imzdesk.Image(path) as img:
        pixels, y = img.labeled_pixels()
        keep = np.isin(y, class_ids)
        if not keep.any():
            continue

        names = {c.id: c.name for c in img.label_classes}
        for cid in np.unique(y[keep]):
            if names.get(int(cid)) != expected[int(cid)]:
                raise ValueError(f"Inconsistent classes in {path}")

        # Sample up to 1000 labeled pixels per class in this image.
        rows = []
        for cid in class_ids:
            candidates = np.flatnonzero(y == cid)
            n = min(len(candidates), max_pixels_per_class)
            rows.append(rng.choice(candidates, size=n, replace=False))
        rows = np.sort(np.concatenate(rows))
        selection = img.select_indices(pixels.indices[rows])
        X = selection.binned(width=width, mz_range=mz_range)

        image_id = path.relative_to(root).as_posix()
        subject = img.metadata.subject_id.strip()
        group = f"subject:{subject}" if subject else f"image:{image_id}"

        features.append(X)
        targets.append(y[rows])
        groups.append(np.full(len(selection), group, dtype=object))
        positions.append(selection.coords.copy())
        image_ids.append(np.full(len(selection), image_id, dtype=object))

if not features:
    raise ValueError("No annotated spectra found")

X = np.concatenate(features)
y = np.concatenate(targets)
groups = np.concatenate(groups)
coords = np.concatenate(positions)
image_ids = np.concatenate(image_ids)

print(X.shape, y.shape)
print("Groups:", len(np.unique(groups)))
```

Each row of `X` is a spectrum binned on the same m/z grid. The matching
entries of `y`, `groups`, `coords` and `image_ids` identify its class,
subject group and spatial position.

The explicit m/z range gives every sample an identical feature grid.
Binning each image with only a bin width would align default bin edges
to multiples of that width, but their start and end points can differ.
Here 50–1501 is a chosen fixed range for this dataset, not a universal
default.

We sample at most 1,000 labeled pixels per class per image to keep the
matrix and PCA manageable. The seed makes this selection reproducible.
The reported metrics are therefore for the sampled annotations, not the
entire labeled cohort. If you have enough memory and computation time,
increase the cap or use every selected pixel.

## Evaluate on held-out groups

Pixel-wise random train/test splitting can give misleading results because
neighboring pixels are correlated. Use grouped splits so that all pixels
from the same subject stay together. A missing Subject ID falls back to
its own image group, as in the workbench.

::: warning
Only describe the splits as subject-disjoint if the subject information
is complete and verified. Otherwise this is an image/group-disjoint
demonstration, not evidence of independent patient-level performance.
:::

```python
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, jaccard_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

n_groups = len(np.unique(groups))
if n_groups < 2:
    raise ValueError("At least two groups are needed for evaluation")

cv = GroupKFold(n_splits=min(5, n_groups))
predictions = np.full(len(y), imzdesk.UNLABELED, dtype=np.uint8)
ious = []

for fold, (train, test) in enumerate(cv.split(X, y, groups), start=1):
    if not np.array_equal(np.unique(y[train]), class_ids):
        raise ValueError(f"Fold {fold}: a class is missing from training")

    model = make_pipeline(
        Normalizer(norm="l1"),
        PCA(n_components=0.95, svd_solver="full"),
        LinearDiscriminantAnalysis(),
    )
    model.fit(X[train], y[train])
    pred = model.predict(X[test])
    predictions[test] = pred

    iou = jaccard_score(y[test], pred, labels=class_ids, average="macro", zero_division=0)
    ious.append(iou)
    print(f"Fold {fold}: mean IoU = {iou:.1%}")

print(f"Mean IoU: {np.mean(ious):.1%} ± {np.std(ious, ddof=1):.1%}")
print("Pooled confusion matrix:")
print(confusion_matrix(y, predictions, labels=class_ids))
```

Running this exact example on the ten prepared samples produced:

```text
Fold 1: mean IoU = 64.0%
Fold 2: mean IoU = 70.9%
Fold 3: mean IoU = 68.9%
Fold 4: mean IoU = 69.7%
Fold 5: mean IoU = 65.5%
Mean IoU: 67.8% ± 2.9%
Pooled confusion matrix:
[[8802  835  363]
 [ 544 7197 2259]
 [ 487 1240 7712]]
```

Your results may vary with the annotations and grouping. These are illustrative
image-disjoint results, not a patient-level performance benchmark.

The L1 normalization divides each feature vector by the sum of absolute
binned intensities (corresponding to TIC normalization for nonnegative
spectra). PCA and LDA are fitted on the training partition in each fold,
never on the held-out samples.

The confusion matrix has one row and column per class in `class_ids`.
Unlike the workbench, this compact example predicts only the annotated
test pixels; its fixed class averaging can also differ when classes
are absent from a fold. It is intended to demonstrate how to use the
library, not reproduce the modeling workbench exactly.

## Put predictions back into the image

The selected pixels' coordinates and image IDs tell you where every
out-of-fold prediction belongs.

```python
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

image_id = image_ids[0]
keep = image_ids == image_id

with imzdesk.Image(root / image_id) as img:
    raster = np.full(img.shape, imzdesk.UNLABELED, dtype=np.uint8)
    yy, xx = coords[keep].T
    raster[yy, xx] = predictions[keep]

    palette = ListedColormap(["#999999", "#2CA02C", "#FF0000"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, values, title in [
        (axes[0], img.labels, "Annotations"),
        (axes[1], raster, "Held-out predictions"),
    ]:
        ax.imshow(
            np.ma.masked_equal(values, imzdesk.UNLABELED),
            cmap=palette,
            vmin=0,
            vmax=2,
            interpolation="nearest",
        )
        ax.set_title(title)
        ax.axis("off")
    plt.show()
```

![Held-out predictions for the sampled pixels, alongside the full label raster of the first image in the cohort](/screenshots/python-predictions.png)

The prediction image is sparse because we evaluated a sample of labeled
pixels, not every pixel in the raster. Unsampled and unlabeled pixels remain
masked instead of being interpreted as background. This code doesn't write
predictions over your existing annotations.

## Where to go next

You now have feature vectors, targets and spatial coordinates that can be
used with other estimators or neural networks. To predict every measured
pixel, retain the trained model and bin the other spectra on exactly the
same feature grid. For large datasets, consider writing feature matrices
into a NumPy memory map with `out=` rather than keeping them in RAM.

The Python package does not require the workbench's caches or modeling
code. Explore the [API reference](/api/) for supported operations and the
[sidecar reference](/api/sidecar) for the stored data format.
