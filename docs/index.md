---
layout: home
hero:
  name: imzDesk
  text: Mass spectrometry images in Python and 3D Slicer
  tagline: Inspect, register, annotate and model imzML images, then use the annotations in your own code.
  image:
    src: /logo.png
    alt: imzDesk
  actions:
    - theme: brand
      text: Tutorials
      link: /tutorials/
    - theme: alt
      text: API Reference
      link: /api/
    - theme: alt
      text: GitHub
      link: https://github.com/aryan-f/imzDesk
features:
  - icon: ⚡
    title: Fast imzML reading
    details: The XML is parsed once and the binary data is memory-mapped, so even files of tens of gigabytes open in moments and are read in chunks.
  - icon: 🏷️
    title: Annotations in your code
    details: Labels, class names, metadata, crop and registration are plain YAML and NumPy files next to your images. One call turns them into training data for scikit-learn or PyTorch.
  - icon: 🔬
    title: Optical and whole-slide images
    details: Associate each MSI with a microscopy image or a whole-slide image and register it with landmarks, keeping physical pixel sizes and coordinate frames intact.
  - icon: 🖥️
    title: A workbench in 3D Slicer
    details: Browse thousands of images, view TIC, ion and false-RGB images, paint labels with a spectral magic wand, and fit PCA + LDA classifiers with subject-disjoint splits.
    link: /workbench/
    linkText: Workbench guide
---

<div class="home-install">

```bash
pip install imzdesk
```

```python
import imzdesk

img = imzdesk.Image("slide.imzML")
pixels, y = img.labeled_pixels()  # annotated pixels and their class ids
X = pixels.binned(width=1.0)  # (k, n_bins) feature matrix
```

</div>
