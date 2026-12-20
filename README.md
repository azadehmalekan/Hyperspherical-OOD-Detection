# Hyperspherical OOD Detection with von Mises–Fisher Distributions

## Overview

This project explores out-of-distribution (OOD) detection using hyperspherical representations and von Mises–Fisher (vMF) probability distributions.

A pretrained ResNet18 is used as a feature extractor to map CIFAR-10 images into 512-dimensional embeddings. The embeddings are L2-normalized and modeled using class-conditional vMF distributions.

Two approaches are investigated:

- **Single vMF:** one vMF distribution per known class.
- **Mixture of vMFs:** a two-component vMF mixture per known class, fitted using an EM-based procedure.

## Experimental Setup

- Dataset: CIFAR-10
- In-distribution classes: Cat and Dog
- Out-of-distribution samples: images from the remaining eight classes
- Feature extractor: pretrained ResNet18
- Embedding dimension: 512
- Mixture components: K = 2
- OOD evaluation: 1,000 OOD test samples
- Random seed for OOD sampling: 42

The OOD anomaly score is based on the negative maximum class-conditional log-likelihood. Lower likelihood indicates that a sample is less compatible with the known classes.

## Preliminary Results

| Model | AUROC | AUPR |
|---|---:|---:|
| Single vMF | 0.8521 | 0.7242 |
| Mixture of vMFs | 0.8533 | 0.7356 |

The mixture model also improves the average test log-likelihood:

- Cat: +7.77 per sample
- Dog: +13.98 per sample

These results suggest that a mixture of vMF distributions provides a more flexible representation of the in-distribution embedding geometry.

## Methodological Notes

The concentration parameter is estimated using a high-dimensional approximation. The mixture fitting procedure therefore uses an approximate concentration update rather than an exact vMF maximum-likelihood update.

The reported results are preliminary and based on one experimental run. Further evaluation across multiple random seeds and different mixture sizes is needed to assess robustness.

## Repository Structure

```text
Hyperspherical-OOD-Detection/
├── README.md
├── requirements.txt
├── .gitignore
└── notebooks/
    └── 01_CIFAR10_vMF_OOD.ipynb
```

## Requirements

Python, PyTorch, torchvision, NumPy, SciPy, scikit-learn, and Matplotlib.

## Future Work

- Evaluate robustness across multiple random seeds.
- Investigate different numbers of mixture components.
- Compare alternative hyperspherical density models.
- Explore calibration and more challenging OOD datasets.
