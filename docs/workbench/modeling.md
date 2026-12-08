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
4. Choose the method. For PCA-LDA, set the bin width, normalisation and the
   PCA variance to keep; for a foundation model, the encoder and the logistic
   regression's regularisation *C* (smaller is stronger).
5. Set the number of pixels per class drawn from each training image, and
   whether to balance the classes.

Click **Run experiment**. Experiments run in the background, with progress
below the button, and can be cancelled.

## Foundation models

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
  (or embedding dimensions).

Rename a run, add notes, reuse its settings for a new experiment or delete it
with the buttons next to its title, or by right-clicking it in the list. Select
several runs (**Ctrl**- or **Shift**-click) to delete them together; **Delete**
deletes the selected runs.

Runs made by earlier versions of the workbench open as before. An image whose
prediction was not stored is shown without one.
