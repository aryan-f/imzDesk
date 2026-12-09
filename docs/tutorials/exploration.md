# 01 — Explore a mass spectrometry image

An MSI is not a conventional photograph. Each measured pixel contains a
spectrum, so there are many ways to turn it into an image. Let's inspect the
spectra of our colorectal tissue section and see how selected ions are
distributed across it.

## Start with the TIC

Open `sample-4a053c679e2c` from the [example workspace](./workspace).

1. Select the single-MSI layout in the toolbar.
2. Open the **Display** page of the inspector.
3. Under *Rendering*, select **Aggregative**, then **TIC**.

The total ion current (TIC) is the sum of the measured intensities in each
pixel's spectrum. It gives a useful overview of tissue and areas with
unusually high or low signal, without selecting an individual molecule.

![The TIC of the example MSI with the Inferno colormap and Display page](/screenshots/tutorial-tic.png)

Try a different colormap and move the **Contrast** handles. The lower and
upper handles determine which intensity percentiles map to the ends of the
colormap. Changing contrast changes the display, not the measured spectra.

## Look at a spectrum

Select **Probe** (**P**) in the toolbar. Click a pixel on the tissue;
the spectrum plot opens below the image. Increase the probe brush size
on the **Probing** page (or with **]**) and paint a small region to plot its
mean spectrum.

Hold **Shift** while starting a second probe in a different part of the
tissue to compare the two regions. Their curves and markers have different
colors.

![Two 49-pixel regional probes and the image mean spectrum plotted in TIC-normalized mode](/screenshots/tutorial-probes.png)

The spectrum plot can show raw or normalized intensities. Choose
**Normalised** and TIC normalization for this exercise: the displayed spectrum (or regional mean spectrum)
is divided by the sum of its absolute intensities. This helps compare
relative intensities when total signal differs between probes.
Use **Mean** to show the mean spectrum across the image as a reference.

::: tip
Drag over an m/z interval in the spectrum to zoom into it. Double-click
the plot to return to the full range. Press **S** to toggle the spectrum plot.
:::

## Display an ion image

Click an interesting peak in the spectrum plot. The MSI switches to
**Selective → Ion image** at that m/z. Every pixel now shows the summed
intensities within the selected m/z window.

![Ion image at m/z 281.267 ± 0.5, with the corresponding spectral marker](/screenshots/tutorial-ion.png)

In this example, m/z 281.267 with a tolerance of 0.5 shows a much
more localized intensity pattern than the TIC.

On the **Display** page, adjust the tolerance. A wider window collects
signal over a larger interval, but may include neighboring peaks; a narrower
one may miss part of a profile peak. Try zooming the spectrum to choose a
suitable interval.

Compare the ion image with the TIC. Do high values occur everywhere on
the tissue, or only in certain regions? Try another peak and compare their
spatial patterns.

A nominal m/z or an ion image alone does not establish a compound's identity.

## Limit the field of view

Select **Crop** (**C**) and adjust the rectangle to include the tissue
while leaving unnecessary margins outside. Press **Enter** to apply it
or **Esc** to cancel.

![The Crop tool active, with handles on the white region-of-interest rectangle](/screenshots/guide-crop.png)

In this example, the rectangle excludes the bright acquisition artefact
along the top of the MSI.

The crop affects contrast, false-RGB computation and which pixels will be
used for modeling. It does not alter the MSI, its pixel coordinates or
the stored label raster.

See [Display and probing](/workbench/#display) for the full guide.

Next: [Visualize spectral structure](./false-rgb).
