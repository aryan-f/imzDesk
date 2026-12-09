---
layout: home
hero:
  name: imzDesk
  text: Mass Spectrometry Imaging Analysis
  tagline: 'A <a href="https://slicer.org/">3D Slicer</a> Workbench'
  image:
    src: /hero.png
    alt: Illustration of a false-RGB mass spectrometry image, registered histology and a mass spectrum
  actions:
    - theme: brand
      text: Install
      link: /workbench/installation
    - theme: alt
      text: Tutorials
      link: /tutorials/
    - theme: alt
      text: Workbench
      link: /workbench/
    - theme: alt
      text: GitHub
      link: https://github.com/aryan-f/imzDesk
features:
  - icon: 🖥️
    title: Visualization
    details: View each MSI as a TIC or ion image, or in false RGB by reducing binned spectra or foundation-model embeddings with PCA, t-SNE or UMAP.
    link: /workbench/#display
    linkText: Learn how
  - icon: 📈
    title: Spectral Probing
    details: Plot spectra for individual pixels or painted regions, compare regions with a volcano chart and explore the spatial distribution of interesting ions.
    link: /tutorials/comparison
    linkText: Learn how
  - icon: 🔬
    title: Optical Imaging
    details: Associate each MSI with a microscopy image or a WSI and register it with landmarks, keeping physical pixel sizes and coordinate frames intact.
    link: /workbench/registration
    linkText: Learn how
  - icon: 🏷️
    title: Annotation
    details: Paint semantic labels with brushes, lassos or a spectral magic wand, or label the slide's background from its optical image in one click.
    link: /workbench/annotation
    linkText: Learn how
  - icon: ⚡
    title: Programmatic Access
    details: Python library available via PyPI that allows you to read the files and their annotations in order to integrate them into your machine learning pipelines.
    link: /api/
    linkText: See API Reference
  - icon: 🧪
    title: Modeling
    details: Evaluate pixel classifiers with PCA-LDA or pretrained spectral embeddings using grouped validation and few-shot experiments.
    link: /workbench/modeling
    linkText: Learn how
---
