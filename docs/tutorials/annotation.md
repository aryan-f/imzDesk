# 04 — Annotate tissue

With the MSI aligned to the H&E images, we can use information from both
modalities to create semantic segmentation labels. We'll work with three
classes: **Background**, **Normal** and **Tumour**.

The original dataset has finer-grained histological categories. Here we
use a simplified classification task. The labels you paint are your own
annotations guided by the pathologist's reference, not new pathologist
assessments.

## Set up the classes

Open the sample used for [registration](./registration). Switch to the
annotated optical PNG and choose the **Labels** page.

**Background** is always available; use **+** to add *Normal* and
*Tumour* if they aren't already present. Double-click the class color to
set a color, or its name to rename it. For this tutorial, use green
for *Normal*, red for *Tumour*, and gray for *Background*.

![The Labels page with Background, Normal and Tumour, and the MSI beside the optical reference](/screenshots/tutorial-labels.png)

Classes are shared across the workspace. If your dataset includes prepared
labels, you can inspect them with the opacity and visibility controls.
Use a copy of your sidecars if you want to practice changing them without
overwriting the originals.

## Label the slide background

Select the plain H&E TIFF (rather than the PNG with colored markings) in
the **Optical image** list. Return to **Labels**, select *Background*,
then click **Label the slide's background**.

The tool distinguishes stained tissue from unstained glass based on
saturation. It uses the registration to map that information onto MSI
pixels. Inspect the result, especially at the boundaries and within
small gaps in tissue. It is a heuristic, not a tissue segmentation model.

![Background labeled gray around the tissue, with the plain registered H&E alongside](/screenshots/guide-background.png)

The example tool result labels 26,211 pixels as Background. The other
pixels inside the crop remain available for tissue annotations.

You can correct the labels manually and undo an edit with **Ctrl+Z**.
Once satisfied, click the lock on the *Background* row to prevent other
painting tools from overwriting those pixels.

## Paint representative tissue regions

Pick the annotated optical PNG again and choose the **Split** layout. Use
the pathologist's reference to identify clear examples of normal tissue and
tumour. Leave ambiguous regions unlabeled instead of guessing.

1. Select *Normal*, then the **Brush** tool (**B**).
2. Set a small brush diameter under *Painting*, and paint inside one clearly
   identifiable region.
3. Select *Tumour* and repeat on another region.
4. Adjust label opacity to inspect where the labels fall relative to the
   reference.

![Zoomed-in MSI with the Brush tool active and an example red Tumour label painted near the corresponding reference outline](/screenshots/guide-brush.png)

You don't have to label every pixel. Pixels without a class are different
from pixels explicitly labeled *Background*.

## Use shape tools

Try **Marquee** (**M**) to mark a rectangular region or **Lasso** (**L**)
to trace an irregular region. Hold the lasso button (or right-click it)
to try the polygonal or magnetic variant. For the polygonal lasso, click
around the region and double-click or press **Enter** to close it.

![A rectangular marquee in progress, before the selection is applied](/screenshots/guide-rectangle.png)

*Rectangular marquee — drag to select a box.*

![An elliptical marquee previewing a rounded selection](/screenshots/guide-ellipse.png)

*Elliptical marquee — preview the pixels inside the ellipse.*

![The polygonal lasso previewing the pixels inside an irregular outline](/screenshots/guide-polygon.png)

*Polygonal lasso — click corners to trace an irregular region.*

![The magnetic lasso following edges in the displayed MSI](/screenshots/guide-magnetic.png)

*Magnetic lasso — the live outline follows image edges.*

These tools preview the exact MSI pixels that will change. Hold **Shift**
at the start of the shape to remove those pixels from the selected class
instead. Use the **Eraser** (**E**) to clear labels.

## Select spectrally similar pixels

Switch to a false-RGB rendering from the [visualization tutorial](./false-rgb).
Select a tissue class, choose **Magic wand** (**W**) and click a representative
pixel.

In *Rendered image* mode, the wand selects pixels similar to the displayed
colors or intensities. Keep **Contiguous** on to restrict it to connected
pixels and adjust the tolerance to avoid spreading into unrelated regions.

![The magic wand in Rendered image mode, after selecting similar pixels](/screenshots/guide-wand.png)

*Rendered image mode — tolerance 0.1 and contiguous selection.*

In *Spectra* mode, it compares binned spectra using cosine similarity instead.

![The Spectra mode with a minimum similarity of 0.9 and its selected pixels](/screenshots/guide-spectral-wand.png)

*Spectra mode — cosine similarity of 0.9 or greater.*

Always check the resulting selection against histology and correct it if
necessary. Spectral similarity is not proof of shared pathology.

When you've finished, switch to **Navigate** (**V**) and wait for *All changes
saved*. The full-resolution label raster and class definitions are stored
next to the MSI. They will be available when you reopen the workspace and
when you read the image from Python.

See [Annotation](/workbench/annotation) for more details about the tools.

Next: [Compare tissue regions](./comparison).
