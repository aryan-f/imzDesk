# imzDesk

**imzDesk** is a lightweight Python library and a 3D Slicer extension (the workbench) for mass spectrometry images (MSIs) that fascilitates inspection, visualization, registration with optical images, annotation, and modeling.

- **Monorepo, two deliverables.** The `imzdesk` PyPI package only reads imzML images together with the data imzDesk stores in sidecars (metadata, labels and their classes, crop, optical image link, registration matrix). It has no GUI, cache, workspace or modeling code. The 3D Slicer extension is the workbench; it depends on the PyPI package (installed lazily through `slicer.packaging.pip_ensure`) and holds all GUI-only logic: workspaces, caching, false RGB, registration fitting, magic wand, modeling.
- **Filesystem-first, local-first.** The user picks a workspace folder in the extension. Source images stay in place, application data lives in hidden `.imzDesk` sidecars, which are the source of truth (Slicer scenes are only views). Do not introduce a database, mandatory import/copy workflow, or hosted service.
- **Co-registered optical images.** An MSI can be associated with several optical images (typical image formats or WSIs), each with its own affine registration transform mapping it onto the MSI and its own landmarks. The links are stored most recently selected first, so `Image.opticals[0]` is the image last picked in the workbench.
- **Spatial fidelity.** Preserve physical fields of view, anisotropic resolutions, coordinate frames, and pair registrations. Raster dimensions alone do not determine alignment.

## Project Structure

- `src/imzdesk/`: the PyPI package. Every module is a folder with an `__init__.py` (`image`, `imzml`, `optical`, `sidecar`, `spatial`), even if it holds a single file.
- `CMakeLists.txt` (extension level, at the repository root) and `slicer/ImzDesk/`: the 3D Slicer extension and its single scripted module. Slicer-independent logic lives in `slicer/ImzDesk/ImzDeskLib/` so it can be unit-tested with pytest.
- `docs/`: VitePress docs to be deployed via GitHub Pages. `docs/api/*.md` (except `index.md`) is generated from docstrings by `docs/scripts/gen_api.py` (griffe).
* `tests/`: Rigorous test suite aiming for >95% coverage over `src/imzdesk` (enforced by `fail_under`). `tests/extension/` tests `ImzDeskLib`; the extension is not part of the coverage figure. In-Slicer tests live in `ImzDesk.py` (`ImzDeskTest`) and run with `slicer/scripts/run_tests.py`.
* `pyproject.toml`, `uv.lock`, `docs/package.json`, `docs/pnpm-lock.yaml`, `.github/`: Dependency, build, test, and release configuration.

## Images

- imzDesk targets the open **imzML** specification. The software will need to be able to read these files at a reasonable speed and memory complexity.

## Requirements

- User must be able to recursively traverse the workspace, as it may contain thousands of images. Alternatively, user must be able to see all the MSIs found in the workspace listed with a thumbnail for easier access.
- User must be able to view the MSI as a TIC heatmap (with selectable colormap) or false RGB, generated through mass binning followed a dimension reduction algorithm like PCA, t-SNE or UMAP. Parameters must be exposed to user to adjust. False RGB generation parameters must be savable as **presets** (in Slicer's per-user settings) and reusable across images. Workspace settings must allow user to pick a preset for thumbnails.
- An optimal image can be associated with the MSI, which can be shown side by side or overlaid. User must be able to register the optical image onto the MSI either via landmark-based registration (computing user-specified rigid, similarity or affine transformation) or automated algorithm. Details of the algorithm will be discussed later.
- Annotations can be added to the MSI, specifically targetting **semantic **segmentation**. User must be able to define a set of labels at the workspace level, and then be able to *paint* the pixels of the MSI in those classes, via brushes of custom size or a *magic wand* like the one in Photoshop, with a simple flood fill algorithm based on cosine distance of pixels (represented as 1-Da mass bins). 
- User must be abe to add arbitrary metadata to the MSIs. We will also have a few always-present fields, which would be initialized as empty but still shown in the app. These for now only include "Subject ID".
- The workbench is a single Slicer module (one extension); "Images" and "Modeling" are sections of its panel. Modeling will allow users to use the PCA+LDA algorithm, or a linear probe on foundation-model embeddings (Ostanes, the default, or DreaMS), to fit and evaluate a classifier, picking a certain number of images for train and evaluation OR alternatively, k-folding, with subject-disjoint splits. False RGB can also reduce those embeddings instead of mass bins.

## Stack

- We can use `pyimzML` which is a well-established choice for reading imzMLs. However, the library is quite slow even with the `lxml` parser. I would prefer it if we were to use it as a reference, while rolling our own fatser and more efficient solution, with a faster XML parser and a `memmap`ed IBD reader to avoid pulling the entirity of those files (which can be dozens of GBs large) into memory. Note that this is exclusive to this particular task, because there are legitimately no good choice for this. For other tasks, if there is a well-established library that can do the job, let's use that rather than rolling our own solution which we have to test and maintain.
- Reading optical images can be handled either through **Pillow** (for the common image file formats) or **OpenSlide v4** (via `openslide-bin`) for WSIs. Only formats OpenSlide supports are read as WSIs.
- Most of the relevant libraries have already been added to `pyproject.toml`. Adding further dependencies is not prohibited but will require explicit human approval.
- Foundation models run on PyTorch from the Slicer **PyTorch** extension (declared in `EXTENSION_DEPENDS`; `PyTorchUtils` installs torch on first use), with `transformers`, `huggingface-hub` and `safetensors` installed lazily by the extension. None of these are dependencies of the PyPI package.
- Python 3.12+ and `uv`. The extension targets Slicer 5.12+ (Python 3.12). Keep the package's dependency minimums at major versions so they never force upgrades of the packages Slicer bundles (numpy, pillow, scipy, …).

## Coordinates and units

- Points are represented as **`(y, x)`** (row, column); access arrays as `array[y, x]`. Raster shapes are **`(height, width)`**, with channels placed last.
- Common unit of distance will be microns, and spatial resolution will be represented as microns per pixel `(y_mpp, x_mpp)`.

## Persistence

- For an MSI `p`, a hidden directory will be created at `p.parent / ".imzDesk"` to house persistence data, e.g., metadata as human-readable YAML files (UTF-8, Pydanic-backed), registration transforms as `.npy` files, cached results as binary files, etc. Names should reuse the stem of the MSI, e.g., `.imzDesk/<stem>.metadata.yaml`.
- Workspaces can also store persistence data at `workspace_dir / ".imzDesk".

## Scientific processing

- The **Image** class represents each MSI file. It takes the path to the `.imzML` (and optionally `.ibd` if the stem doesn't match) and exposes what users need to bring the data and annotations into their own code (scikit-learn, PyTorch, …): spectra, TIC, binned feature matrices, labels with class names, metadata, crop, optical image and registration.
- Processing used only by the workbench (embeddings, magic wand, PCA+LDA experiments, foundation models) belongs to the extension, not the package.

## Concurrency and caching

* Heavy computations in the extension run off the Qt main thread; MRML must only be touched from the main thread.
* The extension caches heavy results under `.imzDesk/<stem>.cache/`, keyed by a fingerprint of the image files. The package never caches.

## Documentation

Documentation for both the API and the workbench must be stored under `docs/` to be later deployed via VitePress on GitHub Pages.

## Versioning and compatibility

- The PyPI package and the Slicer extension follow semantic versioning (`MAJOR.MINOR.PATCH`) and are **compatible whenever their major versions match**; minor and patch versions may differ freely. The extension must work with any package release of its own major version.
- Anything that breaks that promise (a sidecar format change that older readers cannot handle, a removed or renamed public API, a changed meaning of stored data) requires a major version bump of both. Prefer additive, backward-compatible changes: new optional sidecar fields, readers that still accept older files.
- Version 1.0.0 is not released yet; breaking changes are still allowed until then. Do not tag a release, publish to PyPI or submit to the Slicer Extensions Index without explicit approval.

## Conventions and Rules

- Use "Conventional Commits" for commit messages.
- Commit only when I say so.
