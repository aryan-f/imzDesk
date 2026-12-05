# Modeling

**Modeling** (in the tool bar, or **Ctrl+2**) fits and evaluates pixel
classifiers on the labeled images of the workspace. The model is PCA followed
by linear discriminant analysis (PCA + LDA), on binned, normalised spectra.

![Modeling](/screenshots/modeling.png)

The views show the stored runs and the results of the selected one, next to
an image view. The inspector holds the form for a new experiment.

## Setting up an experiment

1. Tick the images to use. Only labeled images are listed, with their subject.
2. Tick the classes to predict.
3. Choose the validation:
   - **K-fold**: images are split into *k* folds. A subject's images (by the
     *Subject ID* metadata field) always stay in the same fold, so no subject
     is used for both training and evaluation. Images without a subject ID
     count as their own subject.
   - **Hold-out**: tick *Test* for the evaluation images. You are warned if a
     subject appears on both sides.
4. Set the bin width, normalisation, the PCA variance to keep, the number of
   pixels per class drawn from each training image, and whether to balance the
   classes.

Click **Run experiment**. Experiments run in the background, with progress
below the button, and can be cancelled.

## Results

Runs are saved in the workspace's `.imzDesk/runs/` folder and listed with
their date and mean IoU. Select a run to see:

- its key figures: mean IoU, balanced accuracy, pixel accuracy, mean Dice and
  Cohen's κ;
- per-class IoU, Dice, precision and recall;
- the confusion matrix, as a percentage of each labeled class or in pixels;
- each evaluated image with its IoU and accuracy. Select one to show it in the
  view with its **prediction**, its **labels** or neither;
- the folds: which images each tested, the training pixels and PCA components.

Rename a run, add notes, reuse its settings for a new experiment or delete it
with the buttons next to its title, or by right-clicking it in the list. Select
several runs (**Ctrl**- or **Shift**-click) to delete them together; **Delete**
deletes the selected runs.

Runs made by earlier versions of the workbench open as before. An image whose
prediction was not stored is shown without one.
