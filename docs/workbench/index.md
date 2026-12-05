# The imzDesk workbench

The workbench is a [3D Slicer](https://www.slicer.org/) extension with a single
module, *imzDesk* (category *Mass Spectrometry*). Its panel has one section per
task: **Workspace**, **Image**, **Optical image**, **Annotation**, **Metadata**
and **Modeling**.

Everything it saves lives next to the images, in hidden `.imzDesk` folders
(see [Sidecar files](/api/sidecar)). The images themselves are never copied or
changed, and any Slicer scene is only a view of those files.

## Installation

Requires Slicer 5.12 or newer. On first use the module installs what it needs
into Slicer's Python: the `imzdesk` package and scikit-learn. UMAP embeddings
need `umap-learn`, which is offered for installation the first time you pick
UMAP.

During development, see the repository's README.

## Workspace

Pick a folder. It is searched recursively for `.imzML` files, which are listed
as a tree that mirrors the folders; the *Labels* and *Optical* columns show
which images are annotated or have an optical image. Type in the filter box to
narrow the list.

Tick **Thumbnails** to draw a thumbnail for every image, in the background.
The combo picks what they show: the TIC in the current colormap, or false RGB
from one of your presets. The choice is a workspace setting.

Double-click an image to open it.

## Viewing an image

**Show** switches the red view between:

- **TIC**, the total ion current, in the selected colormap;
- **Ion**, the ion image of one m/z ± a tolerance;
- **RGB**, a false-colour image (see below).

Display windows are computed from the pixels inside the crop, so a bright
artefact outside the tissue does not wash the image out.

### Spectra

Tick **Show spectrum** to add a plot under the image. Place the *Pick pixel*
point on the image and drag it around to see each pixel's spectrum, or click
**Mean spectrum** for the mean over all pixels (computed once, then cached).
Centroid spectra are drawn as sticks.

### Crop

**Edit** shows a box over the image; drag its handles and click **Apply**.
The crop limits false RGB, the magic wand, thumbnails, display windows and the
pixels used for modeling. **Clear** goes back to the whole image.

### False RGB

Spectra are binned (bin width and m/z range), normalised (TIC, RMS, max or
none, optionally log-transformed) and reduced to three dimensions with PCA,
t-SNE or UMAP; each dimension becomes a colour channel. t-SNE and UMAP run on
a random sample of pixels (*Advanced*), and the rest are placed by their
nearest neighbours.

Save parameter sets you like as **presets** (*Save as…*). Presets are stored
in your Slicer settings, so they are available in every workspace and can be
used for thumbnails.

Binned spectra and embeddings are cached in `.imzDesk/<stem>.cache/`, keyed by
the image files' size and modification time, so recomputing with the same
parameters is instant. The cache can be deleted at any time.

## Metadata

Free-form key–value fields for each image, saved as
`.imzDesk/<stem>.metadata.yaml`. *Subject ID* is always shown; modeling uses it
to keep a subject's images out of both training and evaluation.

## Long tasks

Heavy work (binning, embeddings, modeling, thumbnails) runs in the background
with a progress bar and can be cancelled. Results that take long to compute are
cached as described above.
