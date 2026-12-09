# 05 — Compare tissue regions

Having identified regions with the optical reference, let's use spectral probes
to investigate differences between them. We will compare two regions and
visualize m/z bins with different relative intensities.

Open the annotated and registered image from the [previous tutorial](./annotation).

## Select two regions

Choose the **Probe** (**P**) tool and paint a region within clearly
identified normal tissue. Hold **Shift** and paint another probe within a
clearly identified tumour region. Try to avoid tissue boundaries and keep
the two probes disjoint.

The plot shows a mean spectrum for each region. Choose TIC-normalized
spectra to compare the relative intensity patterns visually.

![Two 49-pixel probes and their regional spectra, before the comparison](/screenshots/tutorial-probes.png)

## Compare the spectra

Open the **Probing** page and find the *Compare* section. Choose the tumour
probe as **A** and the normal probe as **B** (or right-click each probe and
assign it to A or B).

- Choose a bin width of 1 Da.
- Select TIC normalization.
- Click **Compare A with B**.

For each m/z bin, the workbench compares the pixel intensities in the
two probes using a Mann–Whitney U test. It corrects for testing many
bins using the Benjamini–Hochberg procedure. Large regions are sampled
down to at most 5,000 pixels per probe.

## Read the volcano chart

![Regional comparison on the example MSI, with tumour as A (orange) and normal tissue as B (blue)](/screenshots/tutorial-volcano.png)

The horizontal axis is the log2 ratio of mean intensities in A and B:
positive values indicate larger mean intensity in tumour; negative
values indicate larger mean intensity in normal tissue. The vertical
axis is −log10 of the adjusted p-value (q-value). High points represent
smaller q-values.

Adjust the q-value and absolute log2 fold-change thresholds below the
chart. The bins that pass both thresholds are colored by the direction
of the difference.

![The chart with q-value and fold-change thresholds and the table of significant bins below it](/screenshots/guide-volcano-table.png)

In this example, the 504.5 m/z bin is higher in the tumour probe (orange),
while the 277.5 bin is higher in the normal probe (blue). These are bin
centres rather than identified molecular species.

Hover over a point to inspect its statistics. Click a point or a
significant bin in the table below the chart to display its ion image.
Check whether the signal is restricted to the selected regions or
shows a broader pattern. Use the copy button to copy the result table
for further exploration.

::: warning Interpret the results as exploratory
Neighboring pixels in an MSI are spatially correlated, and the two regions
come from the same specimen. The q-values are useful for prioritizing
features, but do not by themselves establish a difference across patients.
A discriminative m/z bin is also not evidence of a particular molecule's
identity.
:::

See [Comparing two regions](/workbench/#comparing-two-regions) for more
details about the comparison controls.

Next: [Evaluate a classifier](./modeling).
