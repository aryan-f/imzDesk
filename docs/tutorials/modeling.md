# 06 — Evaluate a tissue classifier

Can a model distinguish background, normal tissue and tumour from MSI
spectra alone? We'll use imzDesk's modeling workbench to evaluate a
pixel classifier on images it has not seen during training.

This tutorial requires multiple annotated samples from MTBLS12868. Use
the supplied annotations when available, or annotate additional samples
as in the [previous tutorials](./annotation). A single annotated image
isn't enough for this exercise.

## Prepare the images

Open the workspace containing your samples. On the **Labels** page, check
that the classes have the same meaning in every image. Use the **Crop**
tool to mark the relevant field of view if needed.

On each image's **Metadata** page, enter its *Subject ID* if the subject
of that sample is known. Use the same ID for every image from the same
subject, and a different one for each distinct subject.

![The Metadata page with example fields for the acquisition and an empty Subject ID](/screenshots/guide-metadata.png)

::: warning Avoid leaking related images into the test set
imzDesk treats missing Subject IDs as distinct subjects, but a distinct
sample ID does not establish a distinct patient. Check the study metadata
before interpreting the evaluation as patient-disjoint. If patient
relationships are unknown, describe the results as image-disjoint.
:::

## Configure the experiment

Switch to **Modeling** (**Ctrl+2**). The right-hand panel holds the
experiment settings; only labeled images appear in the list.

1. Tick the images to use.
2. Tick both *Use* and *Train* for Background, Normal and Tumour.
3. Select **K-fold** and set *Folds* to 5 (or fewer if you have fewer
   independent subject groups).
4. Select **PCA-LDA** and use the settings below.
5. Click **Run experiment** and wait for it to complete.

| Setting | Value |
| --- | --- |
| Bin width | 1 Da |
| Normalisation | TIC |
| PCA variance | 0.95 |
| Standardise bins | Off |
| Few-shot | Off |
| Balance classes | Off |
| Seed | 0 |

![The experiment form with all three classes enabled and the PCA-LDA settings for this tutorial](/screenshots/tutorial-modeling-setup.png)

The model first bins each spectrum on a shared m/z grid and normalizes it.
PCA is fitted on the training features, retaining components that explain
95% of their variance. Linear discriminant analysis then uses the
reduced features to predict a tissue class.

In K-fold validation, each image is tested only by a model trained on the
other folds. imzDesk keeps images with the same Subject ID together.
Alternatively, choose **Hold-out** and explicitly select your test images.

Only labeled pixels with spectra inside the crop contribute to fitting
and scoring. Unlabeled pixels are excluded from the metrics, but the
model predicts all measured pixels inside the test image's crop.

## Interpret the results

Select the experiment in the list of saved runs.

![An example PCA-LDA evaluation on MTBLS12868, showing the aggregate metrics, per-class results and confusion matrix](/screenshots/modeling.png)

*Example results from an all-pixels PCA-LDA experiment on this dataset,
with bin standardisation enabled. Subject metadata are not verified for
this demonstration, so the results should be interpreted as image-disjoint.
The exact numbers depend on annotations, grouping, crops and settings;
they aren't a performance benchmark. Hide the inspector with Ctrl+Alt+B
if you need more room for the dashboard.*

Start with the per-class results, not just the overall accuracy.
Background can account for many pixels and make accuracy look high even
if tissue discrimination is poor.

- **IoU** (intersection over union) measures overlap of a predicted
  class and the corresponding labeled class.
- **Dice** is another overlap measure.
- **Precision** asks how often a prediction of a class is correct;
  **recall** asks how much of the labeled class was recovered.
- The **confusion matrix** shows which classes were confused. Rows are
  labeled classes and columns are predicted classes.

With K-fold validation these summary scores are means and standard
deviations across folds (and draws, if repeated). Hover over key figures
to see pooled results over test pixels.

Select a test image in the results table. Switch between **Prediction**,
**Labels** and **Image** to inspect where the classifier agrees or disagrees
with the annotations.

## Try few-shot learning

Reuse the experiment settings in a new run by clicking the reuse button
next to its title. Enable **Few-shot**, set it to 10 pixels per class and
use three repeats. Keep **Spread over subjects** enabled.

![Few-shot configuration with ten pixels per class and three draws](/screenshots/guide-fewshot.png)

The training pixels are now sampled from the training groups up to the
specified number per class. With five folds and three draws, imzDesk
fits 15 models. Compare the resulting accuracy and IoU with the first
experiment, paying attention to the variation across folds and draws.

## Optional: foundation models

In a new experiment, choose **Foundation model** instead of PCA-LDA.
Select Ostanes, keep the same validation and training pixels settings,
and run the experiment.

![The Foundation model experiment form, with Ostanes selected as the encoder](/screenshots/guide-foundation-setup.png)

The classifier is a linear probe on the
pretrained spectrum embeddings. See [Foundation models](/workbench/modeling#foundation-models)
for dependency and model-download requirements.

Embeddings are cached across experiments and shared with false-RGB
renderings.

These experiments evaluate models against your labels, rather than
establishing clinical performance. Results depend on annotation
quality, sample selection and whether the train/test split is genuinely
independent. Runs are saved in the workspace's `.imzDesk/runs/` folder.

See [Modeling](/workbench/modeling) for the complete explanation of
experiment configuration and metrics.

Next: [Read MSI data and annotations in Python](./python).
