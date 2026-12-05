# imzDesk

Inspect, register, annotate and model mass spectrometry images (imzML).

This repository holds two things:

- **`imzdesk`**, a small Python package (`src/imzdesk/`) that reads imzML
  images quickly, together with everything the workbench stores next to them
  in `.imzDesk/` folders: metadata, segmentation labels and their classes, the
  crop, the associated optical image and its registration.
- **The imzDesk extension for [3D Slicer](https://www.slicer.org/)**
  (`slicer/ImzDesk/`), the workbench: browse a workspace with thumbnails,
  view TIC, ion and false-RGB (PCA, t-SNE, UMAP) images and spectra, register
  optical images with landmarks, paint labels (with a spectral magic wand), and
  fit and evaluate PCA + LDA classifiers with subject-disjoint splits. See the
  [workbench guide](docs/workbench/index.md).

## Python package

```python
import imzdesk

img = imzdesk.Image("slide.imzML")
pixels, y = img.labeled_pixels()  # annotated pixels and their class ids
X = pixels.binned(width=1.0)  # (k, n_bins) features
```

See the [API reference](docs/api/index.md).

## Slicer extension (development)

Requires Slicer 5.12 or newer.

1. Make the package available in Slicer's Python. Until it is released on
   PyPI, install it from this checkout:

   ```bash
   /path/to/Slicer/bin/PythonSlicer -m pip install -e .
   ```

   (Once released, the module offers to install it itself, along with
   scikit-learn. `umap-learn` is offered when UMAP is first used.)
2. In Slicer, open *Edit → Application Settings → Modules*, add
   `slicer/ImzDesk` from this repository to *Additional module paths*, and
   restart Slicer.
3. Pick *imzDesk* in the module list (category *Mass Spectrometry*).

To run the in-Slicer tests:

```bash
/path/to/Slicer/Slicer --no-splash --no-main-window --additional-module-paths "$PWD/slicer/ImzDesk" --python-script slicer/scripts/run_tests.py
```

## Development

```bash
uv sync
uv run pytest --cov
uv run ruff check . && uv run ruff format --check .
uv run python docs/scripts/gen_api.py   # regenerate the API reference
cd docs && pnpm install && pnpm dev     # preview the docs
```
