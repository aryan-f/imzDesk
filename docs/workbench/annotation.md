# Annotation

Labels are for semantic segmentation: every pixel belongs to at most one
class. Classes are defined once per workspace and shared by all its images.
Labels are saved as `.imzDesk/<stem>.labels.npy` with the class names
alongside, so they can be read with
[`Image.labels`](/api/image) in your own code.

## Classes

The *Labels* page lists the classes of the open image: its own plus the
workspace's. **+** adds a class, **−** removes the selected one from the image.
Double-click a name to rename it, or its colour to change it; keys **1**–**9**
pick a class. New classes are added to the workspace when the labels are saved.
Renaming a class changes the saved image and the workspace's list, not other
images already labeled with the old name.

## Painting

Pick a tool in the tool bar:

- **Brush** (**B**) paints the selected class, **Eraser** (**E**) clears
  labels. The brush size is set in pixels on the *Labels* page, or with **[**
  and **]**.
- **Magic wand** (**W**), below.

*Paint over other classes* (**O**) decides whether painting replaces other
classes or only fills unlabeled pixels. **Ctrl+Z** and **Ctrl+Shift+Z** undo
and redo. Labels are saved automatically a moment after each change.

While a painting tool is active, dragging paints; pan with the middle mouse
button, or switch back to *Navigate* (**V** or **Esc**).

## Magic wand

Click a pixel to add every similar pixel to the selected class; hold
**Shift** to remove them instead.

- **Spectra** compares pixels by the cosine similarity of their spectra binned
  into 1-Da bins. 1 selects identical spectra only; 0.9 is a good start.
- **Display** compares the values shown in the view (TIC, ion image or
  false-RGB colour). The tolerance is a fraction of their range.

With **Contiguous** ticked only pixels connected to the clicked one are
selected (a flood fill); **Connect diagonal neighbours** also follows
diagonals. Selections stay inside the crop and follow *Paint over other
classes*.
