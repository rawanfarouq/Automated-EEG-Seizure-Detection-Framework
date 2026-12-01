# Automated EEG Seizure Detection Framework

**A modular biomedical signal analysis framework for automated seizure detection, integrating digital signal processing, classical machine learning, and deep learning.**

[![Python](https://img.shields.io/badge/Python-3.11%20suggested-blue)](https://www.python.org/) [![PyTorch](https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C)](https://pytorch.org/) [![MNE](https://img.shields.io/badge/MNE-EEG%20processing-5271A3)](https://mne.tools/) [![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626)](https://jupyter.org/)

Developed by **Rawan Farouk** as a Master's thesis at the **German International University in Berlin**.

[**Read the full Master's thesis — methodology, experiments, architectures and results (PDF)**](https://drive.google.com/file/d/1z7PXx4vxOxxD242a45IicDrXkjJJFR9u/view?usp=sharing)

## Overview

The main contribution is an automated research framework, not a single classifier. Given the dataset location and experiment settings, the framework connects EEG loading, annotation parsing, preprocessing, windowing, feature extraction, augmentation, model training, seizure-window classification, evaluation and result storage. Intermediate representations are cached so that different configurations can be evaluated without rebuilding the complete pipeline.

- **12 preprocessing modes** retained from 37 developmental candidates.
- **7 feature modes:** six individual families (statistical, spectral, wavelet, Hjorth-derived, morphological and Lyapunov) and one combined representation.
- **5 experimental pipelines** spanning three classical classifiers and three deep architectures.
- **Patient-independent classical evaluation across all 12 cases**, plus a separate within-patient temporal protocol and patient-specific deep-learning refinement.

![Framework overview](assets/framework-overview.png)

*Framework architecture — revised thesis, Figure 3.1. The companion NeuroLab/Emotiv application is a separate project.*

## Dataset and experimental pipelines

The study uses CHB-MIT cases `chb01`–`chb12`: 357 EDF recordings and 98 annotated seizures at 256 Hz. EEG is segmented into six-second context windows with a two-second stride and four-second overlap. A window is positive if it overlaps an annotated seizure sample. Deep-learning inputs are aligned to 22 × 1,536 by positional truncation or padding.

| Pipeline | Processing sequence |
|---|---|
| `CL-A` | Preprocessing → handcrafted features → classical models |
| `CL-B` | Preprocessing → signal augmentation → features → classical models |
| `CL-C` | Preprocessing → features → feature augmentation → classical models |
| `DL-A` | Preprocessed windows + precomputed signal-augmented seizure windows + online MixUp → deep models |
| `DL-B` | Preprocessed windows + online MixUp → deep models (no precomputed augmentation) |

**Classical models:** Random Forest, SVM, XGBoost.  
**Deep learning:** CNN–Transformer, SE–ResNet–Transformer, 1D U-Net.

See [methodology](docs/methodology.md) for the preprocessing modes, architecture diagrams and feature representations.

## Evaluation strategy

### Classical learning — patient-independent testing

Each of the 12 cases is evaluated as an unseen patient in at least one test arrangement. The classical experiments use two passes, with patient-level separation between training, validation and test data:

| Pass / fold | Held-out test cases |
|---|---|
| Fixed-pair pass (5 validation-bearing runs) | `chb03`, `chb12` |
| Rotation fold 1 | `chb01`, `chb02` |
| Rotation fold 2 | `chb04`, `chb05` |
| Rotation fold 3 | `chb06`, `chb07` |
| Rotation fold 4 | `chb08`, `chb09` |
| Rotation fold 5 | `chb10`, `chb11` |

In each development run, the ten non-test cases are deterministically shuffled into **8 training + 2 validation** cases. Validation pairs can repeat. Each test pair is excluded from classifier fitting and threshold selection; individual patient metrics are reported. This is a five-fold **test-pair rotation**, not leave-one-patient-out cross-validation.

For each classifier/pipeline/feature setting, the five highest-ranked preprocessing modes proceed to full training on all ten non-test cases. Final evaluation covers six test arrangements (one fixed pair plus five rotating pairs); thresholds are carried over from the earlier validation runs. The LLE construction caveat below applies even with patient-independent classifier partitions.

### Deep learning — temporal evaluation and challenging-case refinement

Unlike the classical branch, deep learning uses earlier recording portions for development and later portions for within-patient testing. Five-fold shuffled window-level cross-validation is performed on the earlier pool. A separate common-split experiment evaluates selected classical and deep models under a shared within-patient partition.

The final deep-learning framework incorporates a five-stage offline refinement workflow:

1. **Main model:** train a cohort model and calculate earlier patient-level validation F1.
2. **Challenging-case identification:** validation F1 ≤ 0.60 triggers further refinement; signal-energy analysis is diagnostic only.
3. **Group specialist:** train on pooled earlier data of challenging cases when at least two are available; cases still at or below the threshold progress.
4. **Individual specialist:** train a patient-specific model for unresolved cases using their earlier data.
5. **Frozen-route evaluation:** fix the main, group or individual route and its post-processing settings from validation, then evaluate the corresponding later portion and aggregate confusion counts.

## Challenging patients: why patient-level analysis matters

Early deep-learning experiments (MIL-CNN and focal-loss CNN) exposed substantial differences between cases, particularly `chb12`. The study investigated spectral deviation, seizure/background differences and cross-patient spectral similarity instead of relying only on aggregate scores.

In the illustrative spectral-deviation analysis, seizure deviation exceeded non-seizure deviation in 35% of frequency bins for `chb12`, versus 92–98% for the three other illustrated cases (revised thesis, Figure E.1). This is a descriptive observation, not a causal explanation.

![Spectral differences and correlation](assets/spectral-difference-correlation.png)

*Revised thesis, Figure E.2 (p. 125): spectral-difference vectors and their correlations. These descriptive examples motivated investigation of patient variability; they do not establish its cause.*

In the final selected deep-learning configurations, `chb05`, `chb09` and `chb10` reached approximately 0.93 or higher across all three architectures, while `chb06` and `chb08` showed more variable results (0.57–0.88). `chb12` reached approximately 0.71–0.84 depending on architecture and the validation-selected route.

![CNN–Transformer patient-level F1 and confusion matrix](assets/cnn-patient-results.png)

*Revised thesis, Figure E.4 (p. 127): patient-level F1, selected routes and pooled confusion matrix for CNN–Transformer.*

See [challenging-patient analysis](docs/challenging-patients.md) for individual results, additional spectral figures and the high-contrast versus challenging recording examples.

## Selected research results

| Evaluation protocol | Selected model | Window F1 |
|---|---|---:|
| Patient-independent ten-case rotation | Random Forest (CL-A, Lyapunov + FFT) | **0.968** |
| Within-patient temporal | 1D U-Net / CNN–Transformer | **0.846** |
| Common within-patient split | Random Forest (selected CL-C / CL-B) | **0.974** |

These are thesis-reported exploratory results, not independently reproduced benchmarks. Classical headline results use label-assisted Lyapunov feature construction, which consults test-window labels and makes results optimistic for unlabelled deployment. The deep-learning temporal protocol has overlapping windows and shared file-level normalisation statistics. Scores from different protocols are not directly equivalent, and a common split does not establish general superiority of either model family.

[**Read the complete thesis and detailed results**](https://drive.google.com/file/d/1z7PXx4vxOxxD242a45IicDrXkjJJFR9u/view?usp=sharing) · [Machine-readable result tables](results/README.md)

## Repository structure

```text
EEG-Seizure-Detection/
├── 01_Preprocessing/       # Loading, signal processing and windowing
├── 02_Feature_Extraction/  # Seven feature modes
├── 03_Augmentation/        # Signal augmentation
├── 04_Machine_Learning/    # Classical experiments (24 notebooks)
├── 05_Deep_Learning/       # Deep-learning experiments (2 notebooks)
├── 06_Full_Train/          # Full-training experiments (23 notebooks)
├── assets/                 # Framework and diagnostic figures
├── docs/                   # Methodology and experiment documentation
├── results/                # Thesis-derived results
├── DATASET.md
├── INSTALLATION.md
├── requirements.txt
├── CITATION.cff
├── .gitignore
└── README.md
```

## Getting started

```bash
python -m venv .venv
# Activate the environment (see INSTALLATION.md).
python -m pip install -r requirements.txt
```

The preparation scripts support local data or an explicit `EEG_DATA_ROOT`. The training notebooks retain their original Colab workflow; generated datasets and experiment settings are required. Raw EEG, checkpoints and historical intermediate data are not bundled.

- [Dataset and data layout](DATASET.md)
- [Installation and execution](INSTALLATION.md)
- [Experiment index](docs/experiments.md)
- [Reproducibility and limitations](docs/reproducibility.md)
- [Figure and thesis sources](docs/source-version.md)
- [Citation](CITATION.cff)

**Research status:** Research prototype, not a clinically validated medical device. Final evaluation is at window and patient level; final event sensitivity, precision, false alarms/hour and latency were not retained. Independent label-blind and external validation are needed. The historical notebooks have not been rerun to verify the revised thesis protocol.
