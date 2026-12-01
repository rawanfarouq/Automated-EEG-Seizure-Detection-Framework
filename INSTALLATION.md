# Installation and execution

## 1. Environment

The original experiments used Google Colab, Google Drive and GPU acceleration. Python 3.11 is a reasonable starting environment, not a verified historical version. Dependencies in `requirements.txt` are inferred from imports, not a lockfile. PyTorch/GPU installation may require a platform-specific wheel. Install a compatible ICLabel inference backend if required by your `mne-icalabel` version.

Windows PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Configure storage

Place raw data as described in [DATASET.md](DATASET.md). The five preparation scripts default to the repository root. For a separate storage disk set `EEG_DATA_ROOT` to the data directory:

```powershell
$env:EEG_DATA_ROOT = "D:\EEGResearch"
```

or in Bash: `export EEG_DATA_ROOT=/path/to/EEGResearch`. If executing the scripts inside Colab, mount Drive first and set the same variable before launching them. Do not mix metadata generated under different roots.

## 3. Prepare data

Run the following from the repository root. The metadata script also performs exploratory plotting and sampling-rate checks. Preprocessing and feature extraction can take substantial time and disk space; inspect `PREPROC_MODES` and `FEAT_MODES` before starting.

```bash
python 01_Preprocessing/load_data.py
python 01_Preprocessing/preprocess_data.py
python 01_Preprocessing/sliding_windows_all_preprocessed.py
python 02_Feature_Extraction/feature_extraction.py
python 03_Augmentation/augment_data.py
```

The original feature script reads `data_processed` by default. Signal augmentation also reads this folder and produces a separate windowed dataset. To extract features from those augmented signals for CL-B, set both feature paths explicitly (PowerShell example):

```powershell
# Set EEG_DATA_ROOT to the actual data directory first, even when using the repository root.
$env:EEG_FEATURE_INPUT = Join-Path $env:EEG_DATA_ROOT 'data_processed_aug'
$env:EEG_FEATURE_OUTPUT = Join-Path $env:EEG_DATA_ROOT 'data_processed_aug_features'
python 02_Feature_Extraction/feature_extraction.py
Remove-Item Env:EEG_FEATURE_INPUT, Env:EEG_FEATURE_OUTPUT
```

This is a portability option added to reuse the supplied extractor, not a verified recreation of the original CL-B feature files. Verify feature dimensions, file naming, window order and labels. For CL-C, a standalone feature-space augmentation script was not supplied. The notebook expects precomputed `data_features_aug`; do not assume the signal-level script generates it.

## 4. Train and evaluate

Open the relevant notebook listed in [docs/experiments.md](docs/experiments.md) in Colab. The notebooks use `drive.mount('/content/drive')`, a historical `MastersColab` Drive root and `/content/` caches. Configure each notebook's `BASE_DIR` to the same root used for data preparation. Some notebooks contain repeated or alternate experiment cells; inspect the model, split, paths, cache and output configuration before running. Do not blindly use Run All. For local Jupyter, you must also adapt Colab imports/mounts and `/content/` cache paths.

Run the relevant cross-validation experiment first, then its matching `06_Full_Train` notebook; full-training notebooks can expect prior CV output directories. Deep notebooks typically require CUDA/GPU and large cache space. Verify train/validation/test isolation and use the reproducibility notes before treating any new score as a benchmark.

The revised thesis describes a validation-frozen specialist route and both deep-learning branches retain online MixUp. The supplied historical notebooks have not been independently verified to implement every aspect of that revised protocol; do not treat the installation steps as a reproduction guarantee.

No data, model weights, exact package versions or full original Colab runtime are bundled. The scripts were statically checked but the full training pipeline has not been rerun with CHB-MIT.
