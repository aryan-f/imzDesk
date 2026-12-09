# Annotation

Labels are for semantic segmentation: every pixel belongs to at most one
class. Classes are defined once per workspace and shared by all its images.
Labels are saved as `.imzDesk/<stem>.labels.npy` with the class names
alongside, so they can be read with
[`Image.labels`](/api/image) in your own code.

## Classes

Classes belong to the workspace: it decides what each class is called, its
colour and the number it is stored as, the same in every image. *Background* is
always a class, always first and always stored as `0`; it cannot be renamed or
removed, but you never have to use it. Pixels without a class are stored as
`255`.

The *Labels* page lists the workspace's classes, in the workspace's order
(plus any an image brought along from elsewhere). **+** adds a class to the
workspace, **−** removes the selected one from the image. Double-click a name
to rename it, or its colour to change it; keys **1**–**9** pick a class. The
arrow buttons (or **Alt+↑** / **Alt+↓**) move the selected class up or down,
for every image of the workspace. A rename or a new colour applies to every
image of the workspace, including their label files. An image's label file
lists the classes it uses, with *Background* always among them.

![The Labels page, showing the three classes, opacity and painting controls alongside the MSI and annotated optical reference](/screenshots/tutorial-labels.png)

**Opacity** sets how strongly the labels cover the image, fill and outline;
it is remembered between sessions.

Right-click a class for more: lock or unlock it, rename it, change its colour,
move it, show only that class (or all again), clear its labels in this image,
or remove it from the image.

### Locking a class

The lock at the end of a class's row locks it: its pixels keep their class,
whatever tool is used. Painting another class over them, erasing them, or
removing them from the class with Shift leaves them as they are. A locked class can
still gain pixels: unlabeled ones, and those of classes that are not locked. Lock
the classes you have finished, then paint the rest freely around them. A locked
class cannot be cleared or removed until it is unlocked. Locks hold for the
session, from image to image, and **Ctrl+Z** still undoes any edit.

## Painting

Pick a tool in the tool bar:

- **Marquee** (**M**) and **Lasso** (**L**) label the pixels inside a shape,
  below.
- **Magic wand** (**W**), below.
- **Brush** (**B**) paints the selected class, **Eraser** (**E**) clears
  labels of any class. The brush is round; its diameter is set in MSI pixels on
  the *Labels* page, or with **[** and **]** (a size of 1 paints a single
  pixel). If the pixels are not square, the shorter side is the unit.

![Tumour selected with a brush diameter of 8 MSI pixels and painted red labels, beside the registered reference](/screenshots/guide-brush.png)

The painting tools relabel pixels that already have a class, except those of
locked classes (see [Locking a class](#locking-a-class)). **Ctrl+Z** and
**Ctrl+Shift+Z** undo and redo. Labels are saved automatically a moment after
each change.

While a painting tool is active, dragging paints; pan by dragging with the
right (or middle) mouse button, or switch back to *Navigate* (**V** or **Esc**).

## Marquee and lasso

As in Photoshop, the marquee and the lasso each have one button with several
shapes: press and hold the button (or right-click it) to pick one, or press
**Shift+M** / **Shift+L** to go to the next. The button shows the shape in use,
which is remembered between sessions.

- **Rectangular** and **Elliptical marquee**: drag across the pixels. The
  rectangle snaps to whole pixels, from the pixel you start on to the one under
  the cursor; the ellipse fits inside that rectangle. Hold **Ctrl** for a
  square or a circle.
- **Lasso**: drag around the region; letting go closes the outline.
- **Polygonal lasso**: click the corners; double-click, **Enter** or a click
  on the first corner closes the outline.
- **Magnetic lasso**: click on an edge in the image and move along it without
  holding the button. The outline snaps to the edges of what the view shows
  (the aggregative or selective image within its contrast, or the false-RGB
  colours) and fastens itself every few dozen pixels; click to fasten it by
  hand where it strays. Double-click, **Enter** or a click on the first point
  closes it, along the edges too. The pixels the outline runs along are
  included.

![A rectangular marquee in progress, showing exactly which MSI pixels are inside the shape](/screenshots/guide-rectangle.png)

*Rectangular marquee — drag to select a box.*

![An elliptical marquee preview, filled with the selected class colour](/screenshots/guide-ellipse.png)

*Elliptical marquee — preview the pixels inside the ellipse.*

![A polygonal lasso outline and pixel preview before the shape is applied](/screenshots/guide-polygon.png)

*Polygonal lasso — click corners to trace an irregular region.*

![Magnetic lasso in progress, with its live outline following the displayed intensity edges](/screenshots/guide-magnetic.png)

*Magnetic lasso — the live outline follows image edges.*

Labeling is pixel-perfect: a pixel is inside a shape when its centre is, and
while you draw, the pixels that will change are shown filled in the class
colour. Closing the shape gives them the selected class (locked classes keep
theirs); hold **Shift** as you start to remove them from the class instead.
**Backspace** or **Delete** removes the lasso's last corner or fastening
point, and **Esc** drops the shape.

## Magic wand

Click a pixel to add every similar pixel to the selected class; hold
**Shift** to remove them instead.

- **Rendered image** (the default) compares what the view shows: the
  aggregative or selective image within its contrast setting, or the false-RGB
  colour (with clustering, a tolerance of 0 selects one cluster). Different
  renderings delineate different structures, so pick the one that separates
  what you are labeling. The tolerance is a fraction of the shown range.
- **Spectra** compares pixels by the cosine similarity of their spectra binned
  into 1-Da bins. 1 selects identical spectra only; 0.9 is a good start. The
  binning is computed once per image (and cached).

![The magic wand in Rendered image mode, with tolerance and connectivity settings](/screenshots/guide-wand.png)

*Rendered image mode — tolerance 0.1 and contiguous selection.*

![The same tool in Spectra mode, with cosine similarity threshold](/screenshots/guide-spectral-wand.png)

*Spectra mode — cosine similarity of 0.9 or greater.*

With **Contiguous** ticked only pixels connected to the clicked one are
selected (a flood fill); **Connect diagonal neighbours** also follows
diagonals. Selections stay inside the crop, and locked classes keep their
pixels; Shift-click removes the selected class from its pixels instead.

## Background from the optical image

Stained tissue is coloured and bare glass is not, so the slide's background can
be labeled in one click. Select the class for it (e.g. *Background*), then
click **Label the slide's background** on the *Labels* page. It needs a
registered optical image (see [Registration](./registration)).

![The result of labeling the slide background from the plain registered H&E image](/screenshots/guide-background.png)

The optical image is sampled 16 times inside every MSI pixel through the
registration, and glass is told from tissue by colour saturation, with a
threshold found automatically on an overview of the whole slide (Otsu's
method). A pixel is tissue as soon as a quarter of its samples are: a pixel
only partly on tissue still holds that tissue's ions. Every other pixel is
background, including glass enclosed by tissue (tears, lumens, the gaps of
loose or fatty tissue); pixels off the optical image are never touched. Like
the brush, it leaves locked classes alone, and **Ctrl+Z** undoes it.

Pen marks on the slide are coloured, so they count as tissue.

