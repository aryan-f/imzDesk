# Tutorials

Learn imzDesk using a real mass spectrometry imaging dataset: ten colorectal
cancer specimens with matched H&E images and tissue annotations. We'll start
with one MSI, explore its spectra, align the histology and label regions of
interest, then move on to classifier evaluation and analysis in Python.

![A false-RGB MSI alongside a registered, annotated H&E image, with spectra below](/screenshots/images.png)

You don't need to follow every tutorial. The first seven use the 3D Slicer
workbench; the last two use the standalone `imzdesk` Python library.
If you have not installed the extension yet, start with the
[installation guide](/workbench/installation).

## In the workbench

| Tutorial | What you'll do |
| --- | --- |
| [00 — Prepare the workspace](./workspace) | Get the example data and open an image. |
| [01 — Explore an MSI](./exploration) | View the TIC, probe spectra and display ion images. |
| [02 — Visualize spectral structure](./false-rgb) | Make false-RGB images with dimension reduction and clustering. |
| [03 — Register optical images](./registration) | Align H&E images to the MSI and inspect the registration. |
| [04 — Annotate tissue](./annotation) | Label background, normal tissue and tumour. |
| [05 — Compare tissue regions](./comparison) | Compare spectra and explore discriminative m/z bins. |
| [06 — Evaluate a classifier](./modeling) | Train a pixel classifier and inspect its predictions on held-out images. |

## In Python

| Tutorial | What you'll do |
| --- | --- |
| [07 — Read MSI data and annotations](./python) | Access spectra, spatial coordinates, labels and registered optical images. |
| [08 — Build a custom classifier](./python-modeling) | Assemble a feature matrix and evaluate your own scikit-learn model. |

See the [workbench guide](/workbench/) for details about its tools and
settings, or the [API reference](/api/) for the Python library.
