# imzDesk

[![Tests](https://img.shields.io/github/actions/workflow/status/aryan-f/imzDesk/ci.yml?branch=main&label=tests&logo=github)](https://github.com/aryan-f/imzDesk/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/aryan-f/imzDesk/graph/badge.svg)](https://codecov.io/gh/aryan-f/imzDesk)
[![Docs](https://img.shields.io/github/actions/workflow/status/aryan-f/imzDesk/docs.yml?branch=main&label=docs&logo=vitepress&logoColor=white)](https://aryan-f.github.io/imzDesk/)
[![PyPI](https://img.shields.io/pypi/v/imzdesk?logo=pypi&logoColor=white)](https://pypi.org/project/imzdesk/)
[![Python](https://img.shields.io/pypi/pyversions/imzdesk?logo=python&logoColor=white)](https://pypi.org/project/imzdesk/)
[![3D Slicer](https://img.shields.io/badge/3D%20Slicer-5.12%2B-1F65B0)](https://www.slicer.org/)
[![License](https://img.shields.io/github/license/aryan-f/imzDesk)](LICENSE.txt)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)

Inspect, register, annotate and model mass spectrometry images (imzML), then
use the annotations in your own code.

<p align="center">
  <img src="https://raw.githubusercontent.com/aryan-f/imzDesk/main/docs/public/screenshots/images.png"
       alt="The imzDesk workbench in 3D Slicer: image browser, MSI and optical views, and the display inspector"
       width="1000" />
</p>

imzDesk comes in two parts:

- **`imzdesk`**, a small Python package that reads imzML images quickly
  (memory-mapped, without loading the binary data) together with everything
  the workbench stores next to them: metadata, segmentation labels and their
  classes, the crop, the associated optical image and its registration.
- **The imzDesk extension for [3D Slicer](https://www.slicer.org/)**, the
  workbench: browse a folder of images; view TIC, ion and false-RGB images
  (PCA, t-SNE or UMAP of binned spectra or of foundation-model embeddings);
  probe the spectra of pixels and regions, and compare two regions peak by
  peak on a volcano chart; register optical and whole-slide images with
  landmarks and view them in deep zoom; label pixels with a brush, marquee,
  lasso or spectral magic wand; and fit and evaluate PCA + LDA or
  foundation-model (Ostanes, DreaMS) classifiers with subject-disjoint splits.

Everything lives next to your data in hidden `.imzDesk/` folders, as plain
YAML and NumPy files. There is no database and no import step.

## Installation

```bash
pip install imzdesk
```

Python 3.12 or newer. Whole-slide images are read with OpenSlide, whose
library comes with the `openslide-bin` wheel, so nothing else needs installing.

## Quick start

```python
import imzdesk

img = imzdesk.Image("slide.imzML")
print(img.shape, img.mpp)  # (height, width), µm per pixel (y, x)

tic = img.tic()  # (height, width) total ion current
pixels, y = img.labeled_pixels()  # annotated pixels and their class ids
X = pixels.binned(width=1.0)  # (k, n_bins) feature matrix
names = {c.id: c.name for c in img.label_classes}

if img.opticals:  # associated optical images, the last one selected first
    slide = img.opticals[0].open()  # Pillow or OpenSlide image
    transform = img.opticals[0].transform  # optical -> MSI registration
```

See the [documentation](https://aryan-f.github.io/imzDesk/) for the full API.

## The Slicer workbench

Requires 3D Slicer 5.12 or newer. Until the extension is in the Slicer
Extensions Index, install it from a checkout:

1. In Slicer, open *Edit → Application Settings → Modules*, add
   `slicer/ImzDesk` from this repository to *Additional module paths*, and
   restart Slicer.
2. Pick *imzDesk* in the module list (category *Mass Spectrometry*). On first
   use it offers to install the `imzdesk` package and scikit-learn into
   Slicer's Python (`umap-learn` when UMAP is first used).
   Foundation models also need the **PyTorch** extension from the Extensions
   Manager; imzDesk then offers to install PyTorch and the Hugging Face
   libraries the first time a model is used.
3. Open a workspace: any folder containing imzML images, however deeply nested.

## Development

```bash
uv sync
uv run pytest --cov                      # package tests, >95 % coverage enforced
uv run ruff check . && uv run ruff format --check .
uv run python docs/scripts/gen_api.py    # regenerate the API reference
cd docs && pnpm install && pnpm dev      # preview the documentation
```

In-Slicer tests:

```bash
/path/to/Slicer --no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImzDesk" --python-script slicer/scripts/run_tests.py
```

Releases are published to PyPI by pushing a tag `vX.Y.Z` that matches the
version in `pyproject.toml`.

## License

[Apache 2.0](LICENSE.txt)
