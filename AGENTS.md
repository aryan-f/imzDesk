# imzDesk

**imzDesk** is a workbench for mass spectrometry images (MSIs), distribured as a **3D Slicer** extension. **imzDesk**  fascilitates inspection, visualization, registration with optical images, annotation, and modeling. It also comes with a lightweight Python library that enables users to programatiicaly access the data created by the workbench.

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

## Stack

- `pyimzML` which is a well-established choice for reading imzMLs. However, the library is quite slow even with the `lxml` parser. We use it as a reference, while rolling our own fatser and more efficient solution, with a faster XML parser and a `memmap`ed IBD reader to avoid pulling the entirity of those files (which can be dozens of GBs large) into memory. Note that this is exclusive to this particular task, because there are legitimately no good choice for this. For other tasks, if there is a well-established library that can do a job, let's use that rather than rolling our own solution which we have to test and maintain.
- Reading optical images can be handled either through **Pillow** (for the common image file formats) or **OpenSlide v4** (via `openslide-bin`) for WSIs. Only formats OpenSlide supports are read as WSIs.
- Most of the relevant libraries have already been added to `pyproject.toml`. Adding further dependencies is not prohibited but will require explicit human approval.
- Foundation models run on PyTorch from the Slicer **PyTorch** extension (declared in `EXTENSION_DEPENDS`; `PyTorchUtils` installs torch on first use), with `transformers`, `huggingface-hub` and `safetensors` installed lazily by the extension. None of these are dependencies of the PyPI package.
- Python 3.12+ and `uv`. The extension targets Slicer 5.12+ (Python 3.12). Keep the package's dependency minimums at major versions so they never force upgrades of the packages Slicer bundles (numpy, pillow, scipy, …).

## Coordinates and units

- Points are represented as **`(y, x)`** (row, column); access arrays as `array[y, x]`. Raster shapes are **`(height, width)`**, with channels placed last.
- Common unit of distance will be microns, and spatial resolution will be represented as microns per pixel `(y_mpp, x_mpp)`.

## Persistence

- For an MSI `p`, a hidden directory will be created at `p.parent / ".imzDesk"` to house persistence data, e.g., metadata as human-readable YAML files (UTF-8, Pydanic-backed), registration transforms as `.npy` files, cached results as binary files, etc. Names should reuse the stem of the MSI, e.g., `.imzDesk/<stem>.metadata.yaml`.

## Scientific processing

- The **Image** class represents each MSI file. It takes the path to the `.imzML` (and optionally `.ibd` if the stem doesn't match) and exposes what users need to bring the data and annotations into their own code (scikit-learn, PyTorch, …): spectra, TIC, binned feature matrices, labels with class names, metadata, crop, optical image and registration.
- Processing used only by the workbench (embeddings, magic wand, PCA+LDA experiments, foundation models) belongs to the extension, not the package.

## Concurrency and caching

* Heavy computations in the extension run off the Qt main thread; MRML must only be touched from the main thread.
* The extension caches heavy results under `.imzDesk/<stem>.cache/`, named by what they hold and the parameters that made them (never by paths or file times: images are written once, then only read). The package never caches.

## Documentation

Documentation for both the API and the workbench must be stored under `docs/` to be later deployed via VitePress on GitHub Pages.

## Versioning and compatibility

- The PyPI package and the Slicer extension follow semantic versioning (`MAJOR.MINOR.PATCH`) and are **compatible whenever their major versions match**; minor and patch versions may differ freely. The extension must work with any package release of its own major version.
- Anything that breaks that promise (a sidecar format change that older readers cannot handle, a removed or renamed public API, a changed meaning of stored data) requires a major version bump of both. Prefer additive, backward-compatible changes: new optional sidecar fields, readers that still accept older files.
- Version 1.0.0 is not released yet; breaking changes are still allowed until then. Do not tag a release, publish to PyPI or submit to the Slicer Extensions Index without explicit approval.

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

Releases are published to PyPI by pushing a tag `vX.Y.Z` that matches the version in `pyproject.toml`.

## Conventions and Rules

- Use "Conventional Commits" for commit messages.
- Commit only when I say so.
