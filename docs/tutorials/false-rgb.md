# 02 — Visualize spectral structure

TIC and ion images reduce the spectrum at every pixel to a single intensity.
What if we want to see differences in the *whole* spectrum? imzDesk can
represent spectral variation in a false-RGB image.

Open the sample from the [previous tutorial](./exploration). Hide any label
overlays by setting their opacity to zero on the **Labels** page if you want
to focus on the MSI.

## Principal component analysis (PCA)

1. Open **Display** and select **False RGB**.
2. Select the **PCA (default)** preset, or set the parameters below.
3. Click **Compute false RGB** and wait for the rendering to finish.

| Setting | Value |
| --- | --- |
| Input | Binned spectra |
| Bin width | 1 Da |
| m/z range | auto |
| Normalisation | TIC |
| Reduction | PCA |
| Dimensions | 3 |
| Clustering | None |

![A false-RGB MSI displaying spectral variation across the tissue](/screenshots/tutorial-pca.png)

With these settings, imzDesk sums spectral intensities into m/z bins and
normalizes each spectrum by its TIC. PCA finds directions of greatest
variation in the resulting feature vectors. The first three components
are scaled to the red, green and blue channels.

Pixels with similar colors have similar reduced features. Look for areas
that form continuous regions and changes near tissue boundaries. The
colors are not individual ions or assigned tissue classes; PCA components
may combine information from many m/z bins.

## Try a nonlinear reduction

Change **Reduction** to **t-SNE** or **UMAP** and compute the rendering again
to explore nonlinear structure.
UMAP requires an additional package, which imzDesk offers to install when
first selected.

These methods fit on a random sample of pixels and place the remaining
pixels using nearest neighbors. See *Advanced* for the sample size and
method-specific settings.

![A t-SNE false-RGB rendering using 1,500 sampled pixels](/screenshots/guide-tsne.png)

Here we set the sample size to 1,500 under *Advanced* for a quick
comparison. Nonlinear embedding colors need not correspond
between separately computed images, even with identical settings.

## Cluster the pixels

Return to the PCA configuration, and select **k-means** under *Clustering*.
Start with eight clusters and recompute after changing the number to see
how regions merge or split.

![Eight k-means clusters based on the three PCA dimensions](/screenshots/guide-clusters.png)

Each cluster is assigned a color. You can also try a Gaussian mixture or
HDBSCAN, which estimates the number of clusters and leaves outliers gray.
Clustering uses all the reduced dimensions, not just the three displayed
channels.

Clusters are an exploratory aid, not validated tissue classifications.
We'll use histology to guide semantic labels in the next tutorials.

## Optional: pretrained spectral embeddings

Choose **Ostanes embeddings** as the input instead of *Binned spectra*,
with PCA as the reduction. Ostanes produces a feature vector for each
spectrum using a pretrained spectral encoder. This can reveal different
patterns from the 1 Da binned representation.

![The same MSI rendered using PCA of Ostanes spectral embeddings](/screenshots/guide-ostanes.png)

The first run may require installing additional software and downloading
model weights. Computing embeddings can take a long time without a GPU.
See [Foundation models](/workbench/modeling#foundation-models) for
requirements. This step is optional for the rest of the tutorials.

The workbench caches binning, reduction and embeddings in the image's
`.imzDesk/<stem>.cache/` folder. Changing only the coloring or clustering
reuses the reduction. Save a preset you like to return to those settings
later.

Next: [Register optical images](./registration).
