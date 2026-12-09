# Modeling

**Modeling** (in the tool bar, or **Ctrl+2**) fits and evaluates pixel
classifiers on the labeled images of the workspace, with one of two methods:

- **PCA-LDA**: principal component analysis followed by linear discriminant
  analysis, on binned, normalised spectra.
- **Foundation model**: a linear probe (standardised features, then one-vs-rest
  logistic regression) on the embeddings of a pretrained spectrum encoder:
  **Ostanes** (the default; 512 dimensions, pretrained on mass spectrometry
  images) or **DreaMS** (1024 dimensions, an MS2 model adapted to MS1 with the
  base peak standing in for the precursor).

![Modeling dashboard showing per-class results, confusion matrix and an evaluated image](/screenshots/modeling.png)

*An illustrative experiment on the tutorial dataset; see [Evaluate a tissue
classifier](/tutorials/modeling) for the validation caveats.*

The views show the stored runs and the results of the selected one, next to
an image view. The inspector holds the form for a new experiment.

## Setting up an experiment

![The experiment setup form, showing classes, validation and PCA-LDA settings](/screenshots/tutorial-modeling-setup.png)

1. Tick the images to use. Only labeled images are listed, with their subject.
   Only the labeled pixels inside an image's crop are used, for training and
   for evaluation, and predictions are made inside the crop only.
2. Tick the classes to use. Untick *Train* to leave a class out of training
   (see [Classes left out of training](#classes-left-out-of-training)).
3. Choose the validation:
   - **K-fold**: images are split into *k* folds. A subject's images (by the
     *Subject ID* metadata field) always stay in the same fold, so no subject
     is used for both training and evaluation. Images without a subject ID
     count as their own subject.
   - **Hold-out**: tick *Test* for the evaluation images. You are warned if a
     subject appears on both sides.
4. Choose the method. For PCA-LDA, set the bin width, normalisation and the
   PCA variance to keep; for a foundation model, the encoder and the logistic
   regression's regularisation *C* (smaller is stronger). **Standardise bins**
   (PCA-LDA, off by default) scales every bin to unit variance before PCA: it
   helps with many training pixels but amplifies noise with only a few. Runs
   made before this option existed were standardised.
5. Choose the training pixels:
   - **Few-shot**: tick it to train on at most this many pixels per class,
     drawn from all the training images together. Untick it to train on every
     labeled pixel again.
   - **Balance classes**: train on as many pixels of every class as the rarest
     class has.
   - **Spread over subjects** (on by default): draw every class's pixels from
     each training subject in turn, in a random order reshuffled after every
     round, so that 5 pixels per class come from 5 different subjects however
     large each one's labeled region is. Unticked, pixels are drawn at random
     from all subjects together, and a few shots may all come from one or two
     of them. Runs made before this option existed drew at random.
   - **Repeats**: with few-shot or balanced training, the number of random
     draws of the training pixels per fold. Each draw trains and evaluates its
     own model: 10 draws over 5 folds make 50 models.
   - **Seed**: makes the draws reproducible.

![Few-shot configuration with ten pixels per class, three draws and Spread over subjects enabled](/screenshots/guide-fewshot.png)

Click **Run experiment**. Experiments run in the background, with progress
below the button, and can be cancelled.

## Foundation models

![Foundation model configuration with the Ostanes encoder selected](/screenshots/guide-foundation-setup.png)

The encoders run with [PyTorch](https://pytorch.org/), which the **PyTorch**
extension provides (imzDesk depends on it, so the Extensions Manager installs
it alongside). The first time you use a foundation model, imzDesk asks to
install PyTorch (the CUDA build when an NVIDIA GPU is available, otherwise the
CPU build) and the Hugging Face libraries (`transformers`, `huggingface-hub`,
`safetensors`). The model itself is downloaded from the Hugging Face Hub once,
at a pinned revision.

Every pixel's spectrum is embedded once per image, then cached in
`.imzDesk/<stem>.cache/`, so later experiments and false-RGB renderings with
the same model start at once. Embedding is much faster on a GPU.

On Linux with an NVIDIA GPU, Ostanes runs about three times faster with its fused
[Triton](https://triton-lang.org/) kernels. They are used automatically when
Triton can compile them, which needs a C compiler (e.g. `build-essential` on
Ubuntu) and the Python 3.12 headers (`Python.h`, which Slicer does not ship:
copy the `Include` folder of the CPython source of Slicer's Python version into
`lib/Python/include/python3.12` in Slicer's folder). Otherwise the portable
kernels are used, with the same embeddings.

If a model's repository is private or gated, set a token with access to it
under *Hugging Face token…* in the imzDesk menu. Without one, the `HF_TOKEN`
environment variable or the login stored by `hf auth login` is used.

## Results

Runs are saved in the workspace's `.imzDesk/runs/` folder and listed with
their date and mean IoU. Select a run to see:

- its key figures: mean IoU, balanced accuracy, pixel accuracy, mean Dice and
  Cohen's κ;
- per-class IoU, Dice, precision and recall;
- the confusion matrix, as a percentage of each labeled class or in pixels;
- each evaluated image with its IoU and accuracy. Select one to show it in the
  view with its **prediction**, its **labels** or neither;
- the folds: which images each tested, the training pixels and PCA components
  (or embedding dimensions), and the IoU.

Every fold, and every draw of a fold, trains one model. With several models,
the key figures and the per-class metrics are their **mean ± standard
deviation** (the sample deviation, over all folds and draws), and the whiskers
on the bars span it. Hover over a key figure for its value pooled over every
test pixel. With a single model (a hold-out without repeats), the figures are
those of that model.

With several draws, the images show the first draw's prediction, their
figures are pooled over the draws, the folds show the mean ± deviation over
their draws, and pixel counts are per draw.

## Classes left out of training

A class whose *Train* box is unticked is kept from the model, but its pixels
are still evaluated. This shows how the model treats tissue it has never seen,
for example whether leaving out *Background* makes it mistake background for
tissue.

The model can only predict the classes it was trained on, so:

- the confusion matrix shows the left-out classes as rows only: which classes
  their pixels were taken for;
- the key figures and per-class metrics are over the trained classes, and
  ignore the pixels of the left-out ones;
- **Untrained AUROC** tells how well the model's doubt picks out the pixels of
  the left-out classes among all evaluated pixels. The doubt is the log odds of
  the other classes against the predicted one, from the model's class
  probabilities. 1 separates them perfectly, 0.5 is chance, and below 0.5 the
  model is *more* confident on the classes it has never seen.

![An example run in which Background was left out of training: the confusion matrix includes Background as a row but not a predicted class](/screenshots/guide-unseen.png)

Rename a run, add notes, reuse its settings for a new experiment or delete it
with the buttons next to its title, or by right-clicking it in the list. Select
several runs (**Ctrl**- or **Shift**-click) to delete them together; **Delete**
deletes the selected runs.

Runs made by earlier versions of the workbench open as before. An image whose
prediction was not stored is shown without one.
