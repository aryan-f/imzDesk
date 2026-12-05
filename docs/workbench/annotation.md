# Annotation

Labels are for semantic segmentation: every pixel belongs to at most one
class. Classes are defined once per workspace and shared by all its images.
Labels are saved as `.imzDesk/<stem>.labels.npy` with the class names
alongside, so they can be read with
[`Image.labels`](/api/image) in your own code.

## Classes

Each class is a segment in the **Annotation** section's segment list, where
classes are added, renamed and recoloured. An opened image shows its own
classes plus the workspace's; saving adds new classes to the workspace. Renaming
a class changes the saved image and the workspace's list, not other images
already labeled with the old name.

## Painting

The annotation section embeds Slicer's Segment Editor, reduced to the tools
that suit 2-D images:

- **Paint** and **Erase**, with an adjustable brush size;
- **Magic wand** (below);
- **Islands**, **Smoothing** and **Scissors** for clean-up.

Click **Save labels** to write them, or **Revert** to go back to the last save.
You are asked before unsaved labels are discarded.

## Magic wand

Click a pixel to add every similar pixel to the selected class; hold
**Shift** to remove them instead.

- **Spectra** compares pixels by the cosine similarity of their spectra binned
  into 1-Da bins. 1 selects identical spectra only; 0.9 is a good start.
- **Display** compares the values shown in the view (TIC, ion image or
  false-RGB colour). The tolerance is a fraction of their range.

With **Contiguous** ticked only pixels connected to the clicked one are
selected (a flood fill); **Connect diagonal neighbours** also follows
diagonals. Selections stay inside the crop and respect the editor's masking
settings (for example, not overwriting other classes).
