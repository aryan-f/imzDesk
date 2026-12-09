# 00 — Prepare the workspace

imzDesk works directly with data on disk. A workspace is simply a folder
containing your images, not a project file or a database. In this tutorial,
we'll open the example data and get acquainted with the workbench.
If you are new to imzDesk, follow the [installation guide](/workbench/installation)
before starting.

## The example dataset

We'll use [MTBLS12868](https://www.ebi.ac.uk/metabolights/MTBLS12868), a
colorectal cancer DESI-MSI dataset. The [paired imaging release on Hugging
Face](https://huggingface.co/datasets/aryan-f/MTBLS12868) contains ten anonymized
samples, with a matched H&E whole-slide image and a pathologist-annotated
optical reference for each. The MSI was acquired in negative-ion mode at
100 × 100 µm per pixel. The imzML files contain profile spectra, so we can
explore them without having to pick peaks first.

The original acquisition is described by [Kaufmann et al. (2023)](https://doi.org/10.3390/metabo13040508).
See also [Jamzad et al. (2025)](https://doi.org/10.1021/acs.analchem.5c04018)
and [Gabriel et al. (2025)](https://doi.org/10.3390/technologies13100434).
The paired release is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Get the data

Download the sample folder `sample-4a053c679e2c` from the paired imaging
release into a folder of your choice. If the repository asks you to request
access, follow the instructions on its dataset page.

For the first tutorials, you only need this one sample. The uncompressed
MSI and accompanying images take about 22 GB; all ten samples together take
about 228 GB. You'll need more samples for the [modeling tutorial](./modeling).

Keep the files together, particularly the two parts of the MSI:

```text
MTBLS12868/
└── sample-4a053c679e2c/
    ├── sample-4a053c679e2c.imzML
    ├── sample-4a053c679e2c.ibd
    ├── sample-4a053c679e2c.tif
    └── sample-4a053c679e2c.annotated.png
```

The `.imzML` file describes the acquisition and the location of each spectrum;
the `.ibd` file holds the binary spectral data. The TIFF is the high-resolution
H&E image and the PNG shows the pathologist's annotations on the same section.
Keep any accompanying `.imzDesk` directories too: those contain imzDesk's
annotations, registration and other saved data.

## Open a workspace

1. Open 3D Slicer and select **imzDesk** from the *Spectral Imaging* module
   category.
2. Click the folder icon in the image browser (or press **Ctrl+O**).
3. Select the parent folder `MTBLS12868`.
4. Click the MSI in the browser. Wait for it to finish opening.

imzDesk searches the workspace recursively for matching imzML/ibd pairs.
You can add more samples later and click the rescan button in the browser.

![The example workspace with its sample open in the single-MSI layout](/screenshots/tutorial-tic.png)

The browser on the left lists images. The centre displays the MSI and, when
associated, an optical image; the inspector on the right controls what you
see and do. The toolbar contains the tools and view layouts, along with the
**Images** and **Modeling** workspaces.

![The workbench with the image browser on the left, image views in the centre and inspector on the right](/screenshots/images.png)

This second screenshot shows an image later in the workflow, with registration,
false RGB, spectral probes and labels. A fresh workspace without sidecars will
initially open with much less on display. If you're using the prepared dataset
and see existing annotations or registration, that's fine.

## Navigating an image

- Select the **Navigate** tool (**V**) and drag to pan.
- Scroll to zoom at the cursor.
- Press **F** to fit the view.
- Press **Ctrl+B** to toggle the browser and **Ctrl+Alt+B** to toggle the inspector.

You can pan with the right mouse button even when another tool is active.

## Where is my work saved?

imzDesk never modifies the source imzML or optical images. It writes labels,
registration, metadata and crops as sidecar files in hidden `.imzDesk`
directories next to the images. Workspace class definitions and modeling runs
are saved in the workspace's own `.imzDesk` directory.

Changes are saved automatically. You don't have to save a Slicer scene.
If you want to experiment with existing annotations, make a separate copy
of the workspace sidecars first (the original data files need not be copied).
To move or back up your work, preserve both the workspace and image-level
sidecars as well as the data and relative optical paths. The image's
`<stem>.cache/` directory contains replaceable computations, not annotations.

Next: [Explore an MSI](./exploration).
