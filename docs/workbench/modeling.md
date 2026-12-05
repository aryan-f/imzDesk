# Modeling

**Modeling** fits and evaluates pixel classifiers on the labeled images of the
workspace. The model is PCA followed by linear discriminant analysis
(PCA + LDA), on binned, normalised spectra.

## Setting up an experiment

1. Tick the images to use. Only labeled images are listed.
2. Tick the classes to predict.
3. Choose the evaluation:
   - **k-fold**: images are split into *k* folds. A subject's images (by the
     *Subject ID* metadata field) always stay in the same fold, so no subject
     is used for both training and evaluation. Images without a subject ID
     count as their own subject.
   - **Hold-out**: tick *Test* for the evaluation images. You are warned if a
     subject appears on both sides.
4. Set the bin width, normalisation, the PCA variance to keep, the number of
   pixels per class drawn from each training image, and whether to balance the
   classes.

Click **Run**. Experiments run in the background and can be cancelled.

## Results

Runs are saved in the workspace's `.imzDesk/runs/` folder and listed with
their mean IoU, balanced accuracy and Cohen's κ. Select a run to see its
per-class report and confusion matrix for each fold and overall.

- **Show** a run's prediction for an image as a label layer over the MSI.
- **Rename** a run or add **Notes**.
- **Reuse settings** loads a run's settings to start a new experiment.
- **Delete** removes the run's files.
