# Dataset and generated artifacts

The thesis uses the CHB-MIT Scalp EEG Database: https://physionet.org/content/chbmit/1.0.0/ . Obtain recordings and annotations from the official provider, follow its access and attribution terms, and retain the original directory structure. Use only `chb01` through `chb12` to match the study (the loader scans every supplied patient folder). The examiner-revised thesis reports 357 EDF files and 98 seizure annotations in its selected cohort (Table 3.1, printed p. 17); exact downloaded counts may differ with dataset selection. No raw recordings are bundled.

## Directory layout (under EEG_DATA_ROOT or the repository root)

```text
data_raw/
  chb01/
    chb01-summary.txt
    chb01_01.edf
    ...
  ...
  chb12/
metadata/records_metadata.csv
data_processed/<preprocessing_mode>/<patient>/<record>.npz
data_processed_windowed/<preprocessing_mode>/<patient>/<record>.npz
data_processed_aug/<preprocessing_mode>/<patient>/<record>__aug.npz
data_features/<feature_mode>/<preprocessing_mode>/<patient>/<record>.npz
data_processed_aug_features/<feature_mode>/<preprocessing_mode>/<patient>/<record>__aug.npz
data_features_aug/<feature_mode>/<preprocessing_mode>/<patient>/<record>.npz
```

The metadata CSV includes patient, record, path, duration_sec, num_seizures and seizure_intervals. Paths are absolute; regenerate metadata when changing machine or storage location. Summary files are needed by the loader; sidecar seizure files may supplement annotations.

| Representation | Expected arrays |
|---|---|
| Continuous preprocessed | `X` (channels × time), `y` (sample labels), `sfreq` and record/channel metadata |
| Windowed signal | `X` (windows × channels × 1536), `y` (window labels), `sfreq` |
| Augmented windows | `X`, `y`, `sfreq` (generated separately with `__aug` suffix) |
| Handcrafted features | `X` (windows × feature dimensions), `y` |

Actual channel count can vary by preprocessing and recording; the deep loader uses positional truncation/zero-padding to a 22-channel target, not channel-name matching. Check shape and anatomical channel alignment before running a notebook. The filterbank produces expanded channels. `data_processed_aug_features` is the actual notebook input name for CL-B; `data_aug_Features` in the source tree is a **code folder**, not the dataset. The supplied ZIP does not contain a standalone feature-space augmentation generator for `data_features_aug` (CL-C). Restore that missing generation step or provide existing derived data before attempting CL-C replication.

The thesis reports a cumulative intermediate footprint of approximately 8 TB for the evaluated cohort. Start with a small subset and a selected preprocessing mode to validate the workflow. Keep datasets and checkpoints outside version control; only load trusted `.npz` / pickle artifacts.
