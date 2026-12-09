# 03 — Register optical images

Our MSI was acquired from the same section that was subsequently stained
with H&E. Registering the images lets us inspect histological features and
spectral distributions side by side.

We'll associate and align the two optical files supplied with
`sample-4a053c679e2c`: the whole-slide TIFF and the smaller, annotated PNG.

::: tip
If your dataset already has registrations, you can inspect the existing
landmarks and skip to [checking the alignment](#check-the-alignment). Only
reset or replace an existing registration if you intend to change it.
:::

## Associate the H&E image

1. Open the sample and select the **Optical image** page (microscope icon).
2. Click **+** in its *Images* list.
3. Select the `.tif` file matching the MSI's name. If it isn't in the
   suggested files, choose it using the file dialog.
4. Choose the **Split** view in the toolbar.

imzDesk reads the slide's resolution when available. If it isn't available,
enter the known microns per pixel in the optical page; don't infer a
physical pixel size just from the image dimensions. An unknown resolution
is allowed, but physical scaling cannot be assumed accurate before
registration.

With split views, zoom into the optical image to see its higher-resolution
pyramid levels. You can unlink the views while finding corresponding points,
then link them again to pan and zoom together.

![Linked views zoomed into the same region, with discrete MSI pixels at left and fine histological detail at right](/screenshots/guide-deepzoom.png)

The high-resolution WSI is streamed into view when you zoom in; the MSI
pixels remain at their original spatial resolution.

## Place corresponding landmarks

Choose the **Similarity** transform and select the **Landmarks** tool (**K**).
Find an identifiable feature in the MSI, such as a notch in the outer contour
of the tissue, and click the same location in the H&E image.

Repeat for another feature far from the first. The image is re-aligned once
there are enough pairs. Place several more landmarks spread throughout the
section, rather than concentrating all of them around one corner.

The point positions can be dragged to refine them. The landmark table
includes the individual residuals and root-mean-square error in microns.

![Seven paired landmarks between the PCA rendering and the H&E WSI, with residuals on the Optical image page](/screenshots/guide-registration.png)

The example alignment uses seven landmarks and a similarity transform.
Its RMS residual is about 51 µm (roughly half the nominal MSI pixel size),
but alignment elsewhere still needs to be checked visually.

The available transforms are:

| Transform | Allows | Minimum pairs |
| --- | --- | ---: |
| Rigid | Rotation and translation | 2 |
| Similarity | Rotation, translation and uniform scale | 2 |
| Affine | Linear scaling, shearing and translation | 3 |

Use the simplest transformation that gives satisfactory alignment. A low
landmark residual alone does not guarantee that the rest of the tissue is
aligned correctly, particularly if the tissue deformed during preparation.

## Check the alignment

Switch to **Overlay** and adjust the optical opacity. Alternate between
the MSI and H&E appearance as you inspect tissue boundaries and structures
across the field of view.

![The registered H&E superimposed on the MSI at 50% opacity](/screenshots/tutorial-overlay.png)

Return to **Split**, link the views and zoom into
areas where you need to check finer detail.

## Associate the annotated reference

Return to the **Optical image** page and add the
`sample-4a053c679e2c.annotated.png` file. This is a separate image of the
section with pathologist-drawn markings. It has its own resolution,
landmarks and registration; the transform for the TIFF is not automatically
copied to the PNG.

Register the second image in the same way. Select either entry in the
*Images* list to switch between the registered optical images.

![False-RGB MSI and the aligned pathologist-annotated H&E reference](/screenshots/images.png)

imzDesk saves the associations, landmarks and registration matrices
automatically. The source photographs and spectra remain unchanged.

See [Optical images and registration](/workbench/registration) for more
information about linking, unlinking and registration.

Next: [Annotate tissue](./annotation).
