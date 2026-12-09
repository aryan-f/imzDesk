# The imzDesk workbench

The workbench is a [3D Slicer](https://www.slicer.org/) extension with a single
module, *imzDesk* (category *Spectral Imaging*). While the module is open it
replaces Slicer's interface with its own:

![The imzDesk workbench](/screenshots/images.png)

- the **tool bar** at the top: *Images* and *Modeling*, the open image with
  previous/next buttons, the view layout, the tools, the spectrum plot, *Fit*,
  whether everything is saved, and a menu;
- the **image browser** on the left;
- the **views** in the middle: the MSI, the optical image and the spectrum plot;
- the **inspector** on the right, whose pages (*Display*, *Probing*, *Optical
  image*, *Labels*, *Metadata*) are picked from the icons along its edge;
- the **status bar**, showing the pixel under the cursor, its value and class,
  and the progress of background work.

The buttons at both ends of the tool bar (**Ctrl+B** and **Ctrl+Alt+B**) hide
the image browser and the inspector to give the views more room, and bring
them back at the width they had. imzDesk remembers which ones you closed.

*Leave imzDesk* in the menu (or picking another module) brings Slicer's own
interface back; the image stays loaded in the scene.

Everything is saved as you work, next to the images, in hidden `.imzDesk`
folders (see [Sidecar files](/api/sidecar)). The images themselves are never
copied or changed, and the Slicer scene is only a view of those files.

## Requirements

Requires Slicer 5.12 or newer. On first use the module offers to install what it needs
into Slicer's Python: the `imzdesk` package and scikit-learn. UMAP embeddings
need `umap-learn`, which is offered for installation the first time you pick
UMAP. See [Installation](./installation) to add imzDesk to Slicer while the
Extension Index submission is pending, then follow [the tutorials](/tutorials/).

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
  image to its view. Dragging with the **right** (or middle) button pans with
  any tool, even while a lasso is half drawn. A fitted view stays fitted when panels are resized, until
  you pan or zoom.
- The layout buttons show the **MSI** alone, the MSI and the optical image
  **side by side** (*Split*), or the optical image as an **overlay** on the MSI
  with an opacity slider. With *Split*, the link button pans and zooms both
  views together.

## Display

![The Display page in Aggregative mode, showing the total ion current, colour map and contrast controls](/screenshots/tutorial-tic.png)

The *Display* page shows the image's size, pixel size, number of spectra and
m/z range, and how it is rendered:

- **Aggregative**: one value per pixel summarising its whole spectrum. The
  method is the **TIC**, the total ion current.
- **Selective**: one value per pixel from a chosen part of its spectrum. The
  method is the **Ion image**, the intensities within one m/z ± a tolerance.
- **False RGB** (see below).

![Selective rendering at m/z 281.267 ± 0.5, with the ion window on the Display page and the corresponding spectrum marker](/screenshots/tutorial-ion.png)

Aggregative and selective images are shown in the selected colormap.
**Contrast** sets the percentiles mapped to the ends of the colormap; they are
computed from the pixels inside the crop, so a bright artefact outside the
tissue does not wash the image out.

### Probes and spectra

Pick the **Probe** tool (**P**, right after *Navigate* in the tool bar) and
click a pixel to plot its spectrum, or paint over a region to plot the mean
spectrum of its pixels; the plot opens below the image and the *Probing* page
opens in the inspector. Each probe has its own colour, on the image and in the
plot. The modifiers held as you start a stroke decide what it does:

- nothing: a new probe, which replaces the others;
- **Shift**: another probe, to compare up to eight (the oldest goes);
- **Ctrl**: add the pixels to the probe selected on the *Probing* page.

![Two regions painted with the Probe tool, their mean spectra and the Probing page](/screenshots/tutorial-probes.png)

The *Brush* slider on the *Probing* page (or **[** and **]**) sets the brush's
diameter in pixels; at 1 px a click probes a single pixel. Pixels without a
spectrum are left out. The *Probing* page lists the probes with their pixel
counts; right-click one, or select it and press **Delete**, to remove it.
The eye next to the list hides the probes on the image (or shows them again);
painting a new stroke shows them. Probes last for the session: they are not
saved.

**S**, or *Show plot* on the *Probing* page, shows or hides the plot. Centroid
spectra are drawn as sticks. The bar above the plot holds:

- **Raw** / **Normalised**: show each plotted spectrum as measured, or normalised on
  its own (by its TIC, RMS or highest peak; pick one from the arrow menu).
  For a region, the mean is computed before display normalisation; models
  normalise individual binned pixel spectra. The choice is remembered.
- **Mean**: add or remove the mean over all pixels (computed once, then
  cached). The *Mean spectrum* button on the *Probing* page does the same and
  shows whether it is on.
- **Clear** (removes every probe), **Reset zoom** and **Hide**.

**Click** the plot to show the ion image at that m/z (with the tolerance set on
the *Display* page); a dashed line marks it. The plot zooms along m/z only; the
intensity axis always fits the highest peak in view. **Drag** across a range to
zoom to it, **scroll** to zoom at the cursor, drag with the **middle** (or
right) button to pan, and **double-click** to see the whole spectrum. The zoom
is kept while you probe other pixels.

### Comparing two regions

*Compare* on the *Probing* page shows which peaks tell two painted probes
apart. Pick probes **A** and **B** (right-click a probe to *Compare as A* or
*as B*), the width of the m/z bins and how each spectrum is normalised first
(TIC by default, so peaks are compared by their share of the spectrum), then
click **Compare A with B**.

Every bin is tested with a Mann–Whitney U test on the pixels of the two
regions (regions over 5,000 pixels are randomly sampled down to 5,000), and the
p-values are corrected for the number of bins (Benjamini–Hochberg, giving
q-values). The results appear as a **volcano chart**: the log2 ratio of the
mean intensities across (right: higher in A), −log10 q up. Bins past both
thresholds (*q <* and *|log2 FC| ≥*, 0.05 and 1 by default, changed below the
chart) take the colour of the probe they are higher in, and the strongest are
labelled with their m/z. A q-value too small to represent is drawn as a
triangle on the top edge. Hover a point for its values; click it, or a row of
the table of significant bins below, to show its ion image. The copy button
puts every bin's statistics on the clipboard as a table.

![The volcano chart, thresholds and table of significant bins, with each region shown in its own colour](/screenshots/guide-volcano-table.png)

Neighbouring pixels are not independent samples, so read the q-values as a
ranking of the peaks rather than as proof of a difference between tissues. If
a probe changes after a comparison, the page says so; compare again to update.

### Crop

![The active Crop tool displaying the editable region-of-interest box](/screenshots/guide-crop.png)

Pick the *Crop* tool (**C**) and drag the box's handles; **Enter** (or picking
another tool) applies it, **Esc** cancels. The crop limits false RGB, the magic
wand, the contrast and the pixels used for modeling. *Reset* goes back to the
whole image.

### False RGB

![The default PCA false-RGB rendering and its three-stage configuration](/screenshots/tutorial-pca.png)

A false-RGB rendering has three stages, each picked in the row named after it:

1. **Input**: what describes each pixel. *Binned spectra* are binned (bin
   width and m/z range) and normalised (TIC, RMS, max or none, optionally
   log-transformed). The embeddings of a foundation model, **Ostanes** or
   **DreaMS**, can be used instead (see
   [Modeling](./modeling#foundation-models) for what they need). The first
   rendering embeds every spectrum of the image, which takes a while; the
   embeddings are cached and shared with modeling.
2. **Reduction**: dimension reduction with PCA, t-SNE or UMAP, to a number of
   *Dimensions* (t-SNE gives at most three). t-SNE and UMAP run on a random
   sample of pixels (*Advanced*), and the rest are placed by their nearest
   neighbours.
3. **Clustering**, optional. With *None*, the first three dimensions are shown
   as red, green and blue. Otherwise the reduced pixels (all their dimensions)
   are clustered and every cluster gets its own colour, the largest first:
   **k-means** and **Gaussian mixture** find a set number of clusters,
   **HDBSCAN** finds the number itself and leaves outliers grey.

![A false-RGB image with t-SNE reduction and a sample of 1,500 pixels](/screenshots/guide-tsne.png)

*The same MSI with t-SNE instead of PCA.*

![The PCA-reduced spectra grouped into eight k-means clusters, each shown in its own colour](/screenshots/guide-clusters.png)

*With clustering on, the colours denote clusters, not individual reduced dimensions.*

![A PCA false-RGB image using Ostanes embeddings instead of binned spectra](/screenshots/guide-ostanes.png)

*Advanced* only shows the settings of the chosen methods.

Save parameter sets you like as **presets**. Presets are stored in your Slicer
settings, so they are available in every workspace.

Binned spectra, embeddings, reductions and renderings are cached in
`.imzDesk/<stem>.cache/`, so recomputing with the same parameters is instant.
Results are named only by the parameters that matter to each step, never by
where the image is, so the same files opened from another workspace, a symlink
or another mount point share one cache. Images are not checked for changes:
after replacing an image's files, delete its cache folder. Changing only the colouring (clustering,
clip percentiles) reuses the reduction, so t-SNE and UMAP do not run again. The
cache can be deleted at any time.

## Metadata

![The Metadata page with an empty Subject ID and sample-specific key-value fields](/screenshots/guide-metadata.png)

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
| **V**, **P**, **C**, **M**, **L**, **W**, **B**, **E**, **K** | Navigate, Probe, Crop, Marquee, Lasso, Magic wand, Brush, Eraser, Landmarks |
| **Shift+M** / **Shift+L** | Next marquee / lasso shape |
| **Esc** / **Enter** | Drop the shape being drawn, or back to Navigate (cancelling a crop) / close the lasso, or apply the crop |
| **Backspace** | Remove the lasso's last corner or point |
| **←** / **→** | Previous / next image |
| **Right-drag** | Pan, whatever the tool |
| **F** | Fit the image to the view |
| **S** | Spectrum plot |
| **1** – **9** | Pick a class |
| **[** / **]** | Smaller / larger brush (labels or probes) |
| **Delete** | Remove the selected probe, landmark pair or run |
| **Alt+↑** / **Alt+↓** | Move the selected class up / down |
| **Ctrl+Z** / **Ctrl+Shift+Z** | Undo / redo a label edit |
| **Ctrl+1** / **Ctrl+2** | Images / Modeling |
| **Ctrl+B** / **Ctrl+Alt+B** | Show or hide the image list / the side panel |
| **Ctrl+O** | Open a workspace |
| **Ctrl+S** | Save now |

*Keyboard shortcuts* in the menu lists them too.

## Long tasks

Heavy work (opening images, ion images, binning, embeddings, modeling) runs in
the background; the status bar shows its progress and a button to cancel it.
