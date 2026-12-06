# The imzDesk workbench

The workbench is a [3D Slicer](https://www.slicer.org/) extension with a single
module, *imzDesk* (category *Mass Spectrometry*). While the module is open it
replaces Slicer's interface with its own:

![The imzDesk workbench](/screenshots/images.png)

- the **tool bar** at the top: *Images* and *Modeling*, the open image with
  previous/next buttons, the view layout, the tools, the spectrum plot, *Fit*,
  whether everything is saved, and a menu;
- the **image browser** on the left;
- the **views** in the middle: the MSI, the optical image and the spectrum plot;
- the **inspector** on the right, whose pages (*Display*, *Labels*, *Optical
  image*, *Metadata*) are picked from the icons along its edge;
- the **status bar**, showing the pixel under the cursor, its value and class,
  and the progress of background work.

*Leave imzDesk* in the menu (or picking another module) brings Slicer's own
interface back; the image stays loaded in the scene.

Everything is saved as you work, next to the images, in hidden `.imzDesk`
folders (see [Sidecar files](/api/sidecar)). The images themselves are never
copied or changed, and the Slicer scene is only a view of those files.

## Installation

Requires Slicer 5.12 or newer. On first use the module installs what it needs
into Slicer's Python: the `imzdesk` package and scikit-learn. UMAP embeddings
need `umap-learn`, which is offered for installation the first time you pick
UMAP.

During development, see the repository's README.

## Workspace and images

Open a folder with the folder button in the browser, *Open workspace…* in the
menu, or **Ctrl+O**; recent workspaces are in the menu too. The folder is
searched recursively for `.imzML` files, listed as a tree that mirrors the
folders. Icons after a name show that the image has an optical image (a
microscope, or a link once registered) and labels (a tag). Type in the filter
box to narrow the list.

Click an image to open it; **←** and **→** step through the (filtered) list.
Images open in the background, so the workbench stays responsive with large
files. Right-click an image to copy its path or show it in your file manager.

## Navigating the views

- **Drag** to pan, **scroll** to zoom at the cursor, **F** (or *Fit*) to fit the
  image to its view. A fitted view stays fitted when panels are resized, until
  you pan or zoom.
- The layout buttons show the **MSI** alone, the MSI and the optical image
  **side by side** (*Split*), or the optical image as an **overlay** on the MSI
  with an opacity slider. With *Split*, the link button pans and zooms both
  views together.

## Display

The *Display* page shows the image's size, pixel size, number of spectra and
m/z range, and how it is rendered:

- **TIC**, the total ion current, or **Ion**, the ion image of one m/z ± a
  tolerance, in the selected colormap. **Contrast** sets the percentiles mapped
  to the ends of the colormap; they are computed from the pixels inside the
  crop, so a bright artefact outside the tissue does not wash the image out.
- **False RGB** (see below).

### Spectra

Pick the **Probe** tool (**P**, right after *Navigate* in the tool bar) and
click a pixel to plot its spectrum; the plot opens below the image.
**Shift**-click to compare up to eight pixels, each in its own colour with a
matching marker on the image. **S** shows or hides the plot. Centroid spectra
are drawn as sticks.

The bar above the plot holds:

- **Raw** / **Normalised**: show each spectrum as measured, or normalised on
  its own (by its TIC, RMS or highest peak; pick one from the arrow menu), as
  the models see them. The choice is remembered.
- **Mean**: add or remove the mean over all pixels (computed once, then
  cached). The *Mean spectrum* button on the *Display* page does the same and
  shows whether it is on.
- **Clear**, **Reset zoom** and **Hide**.

**Click** the plot to show the ion image at that m/z (with the tolerance set on
the *Display* page); a dashed line marks it. The plot zooms along m/z only; the
intensity axis always fits the highest peak in view. **Drag** across a range to
zoom to it, **scroll** to zoom at the cursor, drag with the **middle** (or
right) button to pan, and **double-click** to see the whole spectrum. The zoom
is kept while you pick other pixels.

### Crop

Pick the *Crop* tool (**C**) and drag the box's handles; **Enter** (or picking
another tool) applies it, **Esc** cancels. The crop limits false RGB, the magic
wand, the contrast and the pixels used for modeling. *Reset* goes back to the
whole image.

### False RGB

Spectra are binned (bin width and m/z range), normalised (TIC, RMS, max or
none, optionally log-transformed) and reduced to three dimensions with PCA,
t-SNE or UMAP; each dimension becomes a colour channel. t-SNE and UMAP run on
a random sample of pixels (*Advanced*), and the rest are placed by their
nearest neighbours.

Instead of binned spectra, *Features* can reduce the embeddings of a
foundation model, **Ostanes** or **DreaMS** (see
[Modeling](./modeling#foundation-models) for what they need). The first
rendering embeds every spectrum of the image, which takes a while; the
embeddings are cached and shared with modeling.

Save parameter sets you like as **presets**. Presets are stored in your Slicer
settings, so they are available in every workspace.

Binned spectra and embeddings are cached in `.imzDesk/<stem>.cache/`, keyed by
the image files' size and modification time, so recomputing with the same
parameters is instant. The cache can be deleted at any time.

## Metadata

Free-form key–value fields for each image, saved as
`.imzDesk/<stem>.metadata.yaml` as you type. *Subject ID* is always shown;
modeling uses it to keep a subject's images out of both training and
evaluation.

## Saving

There is no save button: labels, metadata, crops, landmarks and registrations
are written to the sidecar files a moment after each change, and before
another image is opened. The tool bar shows *All changes saved* once they are
on disk (**Ctrl+S** saves at once). If a file cannot be written, it says *Not
saved* and the status bar gives the reason.

## Keyboard shortcuts

| Keys | Action |
| --- | --- |
| **V**, **P**, **C**, **B**, **E**, **W**, **L** | Navigate, Probe, Crop, Brush, Eraser, Magic wand, Landmarks |
| **Esc** / **Enter** | Back to Navigate (cancelling a crop) / apply the crop |
| **←** / **→** | Previous / next image |
| **F** | Fit the image to the view |
| **S** | Spectrum plot |
| **1** – **9** | Pick a class |
| **[** / **]** | Smaller / larger brush |
| **O** | Paint over other classes |
| **Alt+↑** / **Alt+↓** | Move the selected class up / down |
| **Ctrl+Z** / **Ctrl+Shift+Z** | Undo / redo a label edit |
| **Ctrl+1** / **Ctrl+2** | Images / Modeling |
| **Ctrl+O** | Open a workspace |
| **Ctrl+S** | Save now |

*Keyboard shortcuts* in the menu lists them too.

## Long tasks

Heavy work (opening images, ion images, binning, embeddings, modeling) runs in
the background; the status bar shows its progress and a button to cancel it.
