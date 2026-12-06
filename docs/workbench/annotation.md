# Annotation

Labels are for semantic segmentation: every pixel belongs to at most one
class. Classes are defined once per workspace and shared by all its images.
Labels are saved as `.imzDesk/<stem>.labels.npy` with the class names
alongside, so they can be read with
[`Image.labels`](/api/image) in your own code.

## Classes

The *Labels* page lists the classes of the open image: the workspace's, in the
workspace's order, plus any only this image has. **+** adds a class, **−**
removes the selected one from the image. Double-click a name to rename it, or
its colour to change it; keys **1**–**9** pick a class. The arrow buttons (or
**Alt+↑** / **Alt+↓**) move the selected class up or down, for every image of
the workspace. New classes are added to the workspace when the labels are
saved. Renaming a class changes the saved image and the workspace's list, not
other images already labeled with the old name.

**Opacity** sets how strongly the labels cover the image, fill and outline;
it is remembered between sessions.

Right-click a class for more: rename it, change its colour, move it, show only
that class (or all again), clear its labels in this image, or remove it from
the image.

## Painting

Pick a tool in the tool bar:

- **Brush** (**B**) paints the selected class, **Eraser** (**E**) clears
  labels of any class. The brush is round; its diameter is set in MSI pixels on
  the *Labels* page, or with **[** and **]** (a size of 1 paints a single
  pixel). If the pixels are not square, the shorter side is the unit.
- **Magic wand** (**W**), below.

*Overwrite labels* (**O**) decides whether the brush and the wand relabel
pixels that already have a class or only label unlabeled ones (the stroke
preview covers both; only unlabeled pixels change when it is off). **Ctrl+Z** and **Ctrl+Shift+Z** undo
and redo. Labels are saved automatically a moment after each change.

While a painting tool is active, dragging paints; pan with the middle mouse
button, or switch back to *Navigate* (**V** or **Esc**).

## Magic wand

Click a pixel to add every similar pixel to the selected class; hold
**Shift** to remove them instead.

- **Rendered image** (the default) compares what the view shows: the TIC or
  ion image within its contrast setting, or the false-RGB colour. Different
  renderings delineate different structures, so pick the one that separates
  what you are labeling. The tolerance is a fraction of the shown range.
- **Spectra** compares pixels by the cosine similarity of their spectra binned
  into 1-Da bins. 1 selects identical spectra only; 0.9 is a good start. The
  binning is computed once per image (and cached).

With **Contiguous** ticked only pixels connected to the clicked one are
selected (a flood fill); **Connect diagonal neighbours** also follows
diagonals. Selections stay inside the crop and follow *Overwrite labels*;
Shift-click removes the selected class from its pixels either way.
