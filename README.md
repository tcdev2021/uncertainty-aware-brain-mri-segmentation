# Uncertainty-Aware and Interpretable Deep Learning for Brain MRI Segmentation

## Overview

This project investigates segmentation accuracy, predictive uncertainty, probability calibration and interpretability in brain tumor MRI segmentation using a lightweight PyTorch U-Net. Three inference approaches are compared: deterministic inference, Monte Carlo Dropout and Deep Ensemble.

## Dataset and preprocessing

The [BraTS 2020 dataset](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) provides multimodal MRI and tumor annotations. A fixed-seed subset of 150 patients was selected. FLAIR and T2 images were normalized over nonzero voxels, extracted as axial slices and resized to 128 × 128. All positive annotation labels were combined into binary whole-tumor masks. Both tumor and non-tumor slices were retained. Splitting was performed by patient to avoid leakage.

| Split | Patients | Slices | Tumor slices |
|---|---:|---:|---:|
| Training | 105 | 16,275 | 6,829 |
| Validation | 22 | 3,410 | 1,372 |
| Test | 23 | 3,565 | 1,518 |
| Total | 150 | 23,250 | 9,719 |

## Methodology

- Lightweight 2D U-Net with two input channels, skip connections, batch normalization and spatial dropout (0.2).
- Three independent models trained with seeds 42, 123 and 2026 using AdamW, learning rate 0.001, weight decay 0.0001, batch size 16, combined BCE and Dice loss, up to 25 epochs and early stopping patience 5.
- Deterministic baseline: seed 42 model with dropout disabled.
- MC Dropout: 25 stochastic passes with dropout enabled and batch normalization in evaluation mode.
- Deep Ensemble: average probabilities from three independently trained models.
- Predictive entropy and, where applicable, variance quantify uncertainty. ECE (15 bins) and Brier score evaluate calibration within an approximate brain foreground region.
- Pixel-level error detection is assessed using AUROC and average precision. Segmentation metrics are aggregated by patient using a 0.5 probability threshold.
- Grad-CAM uses the final decoder block of the deterministic model. Localization and perturbation-based faithfulness are assessed on the largest annotated tumor slice per test patient, using a 0.5 activation threshold and removal of 20% of foreground pixels compared with five random trials.

## Results

The following values come from the saved experimental outputs, not a new training run.

### Segmentation performance

| Method | Dice (%) | IoU (%) | Precision (%) | Recall (%) | Dice SD (%) |
|---|---:|---:|---:|---:|---:|
| Deterministic U-Net | 87.16 | 77.76 | 83.37 | 92.26 | 6.48 |
| MC Dropout | 87.18 | 77.80 | 83.45 | 92.22 | 6.47 |
| Deep Ensemble | **89.03** | **80.57** | **87.60** | 91.17 | **4.95** |

![Segmentation performance](figures/segmentation_performance_comparison.png)

![Training curves](figures/training_curves.png)

### Calibration and uncertainty

| Method | ECE | Brier score | Mean entropy | Mean variance |
|---|---:|---:|---:|---:|
| Deterministic U-Net | 0.013751 | 0.015070 | 0.008927 | N/A |
| MC Dropout | 0.013074 | 0.014725 | 0.010230 | 0.000406 |
| Deep Ensemble | **0.008724** | **0.011747** | 0.014877 | 0.002116 |

![Reliability diagram](figures/reliability_diagram.png)

### Error detection

| Method | Measure | AUROC | Average precision |
|---|---|---:|---:|
| Deterministic U-Net | Entropy | 0.970490 | **0.369352** |
| MC Dropout | Entropy | 0.971017 | 0.366914 |
| MC Dropout | Variance | 0.971439 | 0.349688 |
| Deep Ensemble | Entropy | **0.973775** | 0.345087 |
| Deep Ensemble | Variance | 0.971838 | 0.301561 |

![Error detection](figures/uncertainty_error_detection.png)

### Interpretability

| Metric | Mean |
|---|---:|
| Localization Dice | 0.740616 |
| Localization IoU | 0.602430 |
| Pointing Game | 0.956522 |
| Energy inside tumor | 0.953130 |
| Grad-CAM removal confidence drop | 0.972594 |
| Random removal confidence drop | 0.271897 |
| Faithfulness difference | 0.700697 |

![Interpretability evaluation](figures/interpretability_evaluation.png)

### Computational efficiency

| Method | Total inference (s) | ms/slice | Relative time |
|---|---:|---:|---:|
| Deterministic U-Net | 3.88 | 1.09 | 1.00x |
| MC Dropout | 73.98 | 20.75 | 19.05x |
| Deep Ensemble | 9.88 | 2.77 | 2.54x |

Timing includes data loading and prediction collection, excluding saving and metric calculations. Original environment: Google Colab, Tesla T4 GPU.

## Qualitative visualizations

These selected examples illustrate the methods, not population-wide performance. Keep this repository private pending verification of dataset-sharing permissions.

![Representative MRI modalities and masks](figures/dataset_visualization.png)

### Grad-CAM examples

![Grad-CAM case 1](figures/gradcam_case_1.png)

![Grad-CAM case 2](figures/gradcam_case_2.png)

![Grad-CAM case 3](figures/gradcam_case_3.png)

### Predictive uncertainty examples

![Uncertainty case 1](figures/uncertainty_case_1.png)

![Uncertainty case 2](figures/uncertainty_case_2.png)

![Uncertainty case 3](figures/uncertainty_case_3.png)

## Key findings

Deep Ensemble improved mean Dice by 1.87 percentage points over the baseline and achieved the lowest ECE and Brier score. It was faster at inference than MC Dropout, but requires three trained models. The deterministic baseline had the highest error-detection average precision. Grad-CAM-guided removal caused a larger confidence drop than random removal, supporting faithfulness under the selected perturbation protocol.

## Repository structure

```text
figures/                                      # Aggregate and qualitative plots
results/                                      # Metrics, histories and configuration
splits/                                       # Patient-level split records
uncertainty_aware_brain_mri_segmentation.ipynb  # Complete implementation
README.md
requirements.txt
.gitignore
```

## How to run

1. Download or clone this repository and open the notebook in Google Colab.
2. Enable a GPU under Runtime > Change runtime type. Ensure at least 45 GiB of free storage.
3. Run the notebook sequentially. It installs dataset-related dependencies and downloads the dataset through KaggleHub. Access may require authentication and acceptance of dataset terms.
4. Download the checkpoints and final backup when prompted, before the temporary runtime expires.

The notebook is designed for Colab. `requirements.txt` lists the main dependencies; `results/requirements_full.txt` records the original environment. Fixed seeds and saved split records support reproducibility, but hardware and software differences can affect results. Raw MRI volumes, trained weights and full prediction maps are not included. Selected MRI-derived case figures are included for private research review only; do not publish them until dataset permissions are verified. The notebook outputs have been cleared for distribution; saved CSV files and aggregate plots preserve the experimental results.

## Limitations

Single dataset and split, 150 selected patients, 2D architecture, reduced resolution, approximate foreground region, and interpretability restricted to the deterministic model and selected slices. Pixel removal may introduce artificial patterns. No statistical significance testing or external clinical validation was performed. Dataset access and redistribution terms must be reviewed before making the repository public, including patient-level records.

## References

- Ronneberger et al. (2015), U-Net: Convolutional Networks for Biomedical Image Segmentation.
- Gal and Ghahramani (2016), Dropout as a Bayesian Approximation.
- Lakshminarayanan et al. (2017), Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.
- Guo et al. (2017), On Calibration of Modern Neural Networks.
- Selvaraju et al. (2017), Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization.
- BraTS 2020 Challenge.

## Author

Tapas Dev Rahul — MSc in Computational Engineering, University of Stavanger, Norway.

Academic and educational project; not intended for clinical use.
