
import os
import re
import ast
from pathlib import Path


import mne
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pywt  # for wavelet denoising
import time  # <<< NEW


from mne.preprocessing import ICA
from mne_icalabel import label_components


# =========================================================
#                   PATHS & CONFIG
# =========================================================

# Base directory = repository root, or EEG_DATA_ROOT (local or Colab storage).
BASE_DIR = Path(os.environ.get("EEG_DATA_ROOT", Path(__file__).resolve().parent.parent)).expanduser().resolve()

DATA_PATH = BASE_DIR / "data_raw"
METADATA_PATH = BASE_DIR / "metadata" / "records_metadata.csv"
PROCESSED_DIR = BASE_DIR / "data_processed"
FIGURES_DIR = BASE_DIR / "figures"    # where we save plots
REPORTS_DIR = BASE_DIR / "reports"    # <<< NEW: for PDF reports


PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)  # <<< NEW


# ----- Preprocessing config -----
SF_TARGET = 256.0        # Hz
LOWCUT = 0.5             # Hz
HIGHCUT = 40.0           # Hz
NOTCH_FREQ = 50.0        # Hz (Europe power line)

# ----- ICA / ICLabel config -----
ICA_N_COMPONENTS = 20           # or None → auto
ICA_PROB_THRESHOLD = 0.80       # min prob to trust an ICLabel class as artifact
ICA_ARTIFACT_CLASSES = {
    "eye blink",
    "eye movement",
    "muscle artifact",
    "heart beat",
    "line noise",
    "channel noise",
}

# =========================================================
#        PREPROCESSING MODES (COMBINATIONS OF STEPS)
# =========================================================
# Tokens:
# Keeps the main EEG frequency range and removes very slow drifts and very high-frequency noise
#   - "filter"   → band-pass (0.5–40 Hz) 

#Specifically removes power-line interference at 50 Hz from the signal.
#   - "notch"    → notch at 50 Hz

#Uses an adaptive filter to suppress narrow-band, periodic noise that changes over time (like residual line noise).
#   - "adapt"    → adaptive / hybrid filtering (LMS Adaptive Line Enhancer)

# Removes slow baseline drifts by subtracting the mean signal value from each channel.
#   - "base"     → baseline correction (per-channel DC offset removal)

#Detects very noisy time windows (high amplitude) and scales them down to reduce transient artifacts.
#   - "asr"      → simple Autoreject/ASR-like artifact attenuation

#Uses wavelet decomposition to shrink high-frequency noise while preserving the main EEG waveform.
#   - "wav"      → wavelet denoising

#removes components identified as artifacts using ICA and ICLabel.
#   - "ica"      → ICA + ICLabel

# Standardizes each channel to have zero mean and unit variance.
#   - "norm"     → z-score normalization

# Divides the EEG signal into overlapping time windows for temporal context.
#   - "win"      → sliding windows (2 s windows + 6 s stacking)

# Decomposes the EEG signal into multiple frequency bands (delta, theta, alpha, beta, gamma).
#   - "fbank"    → filterbank spectral decomposition (multi-band expansion)
#
# All modes ALWAYS:
#   - set average reference
#   - resample to SF_TARGET
PREPROC_MODES = [
    # --- Simple isolated modes ---
    "filter_only",              # band-pass only leave it
    "wavelet_only",             # avg ref + resample + wavelet  leave it
    "ica_only",                 # avg ref + ICA + resample leave it

    # --- Explicit combos: core filter+notch family ---
    "filter_notch",                 # band-pass + notch
    "filter_notch_ica",             # band-pass + notch + ICA () leave it )
    "filter_notch_ica_wav_norm",    # band-pass + notch + ICA + wavelet + norm

    #--- Adaptive / hybrid variants ---
    "filter_notch_adapt_wav_norm",      # band-pass + notch + adaptive + wavelet + norm

    #--- Baseline-corrected variants ---
    "filter_notch_base_wav",            # band-pass + notch + baseline + wavelet

    #--- ASR / Autoreject variants ---
    "filter_notch_asr_wav_norm",        # band-pass + notch + ASR + wavelet + norm

    #--- Sliding-window variants ---
    "filter_notch_win_wav_norm",        # band-pass + notch + sliding windows + wav + norm

    #--- Filterbank spectral variants ---
    "filter_notch_wav_fbank_norm",      # band-pass + notch + wavelet + filterbank + norm

    # Full hybrid combo:
    # filter + notch + ICA + adaptive + ASR + wavelet + baseline + fbank + norm + windows
    "filter_notch_ica_adapt_asr_wav_base_fbank_norm_win",
]

# ----- Plotting config -----
PLOT_COMPARE = True           # compare, but SAVE instead of show
PLOT_DURATION_SEC = 10        # max seconds to show before/after
PLOT_CHANNEL = None           # None → auto-pick common channels
N_PLOT_CHANNELS = 5

# Track which patients we already printed channels for
PRINTED_PATIENTS: set[str] = set()


# =========================================================
#               HELPERS: METADATA / INTERVALS
# =========================================================

def parse_intervals(cell):
    """
    Parse seizure_intervals field from CSV.
    It was saved as a Python-like list of tuples, e.g. "[(2996, 3036)]".
    Returns a list of (start_sec, end_sec) floats.
    """
    if pd.isna(cell):
        return []

    if isinstance(cell, list):
        return [(float(s), float(e)) for (s, e) in cell]

    if isinstance(cell, str):
        cell = cell.strip()
        if cell == "" or cell == "[]":
            return []
        try:
            parsed = ast.literal_eval(cell)
            intervals = []
            for item in parsed:
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    start, end = float(item[0]), float(item[1])
                    intervals.append((start, end))
            return intervals
        except Exception:
            return []

    # fallback
    return []


# =========================================================
#              LOADING & CHANNEL HANDLING
# =========================================================

def load_raw_record(row: pd.Series) -> mne.io.BaseRaw:
    """
    Load one EDF as mne.Raw, remove duplicate channels (keep first),
    keep all remaining channels (bipolar CHB-MIT naming).
    """
    edf_path = row["path"]
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

    # 1) handle duplicate channels: keep first index per base name
    base_to_idx = {}
    for idx, ch_name in enumerate(raw.ch_names):
        base = re.sub(r"-\d+$", "", ch_name)  # "T8-P8-0" -> "T8-P8"
        if base not in base_to_idx:
            base_to_idx[base] = idx

    keep_indices = sorted(base_to_idx.values())
    raw.pick(keep_indices)

    return raw


def _standard1020_pos():
    """Return dict {10-20-name -> 3D position} from standard_1020 montage."""
    base_montage = mne.channels.make_standard_montage("standard_1020")
    return base_montage.get_positions()["ch_pos"]  # dict: name -> np.array(3,)


def _canon_1020_name(name: str) -> str | None:
    """
    Map CHB-MIT labels (FP1, F7, T8, OZ, FT9, FT10, etc.) to 10–20 montage names.
    """
    name = name.strip().upper()

    mapping = {
        # Frontal pole
        "FP1": "Fp1",
        "FP2": "Fp2",

        # Frontal
        "F3": "F3",
        "F4": "F4",
        "F7": "F7",
        "F8": "F8",
        "FZ": "Fz",

        # Central
        "C3": "C3",
        "C4": "C4",
        "CZ": "Cz",

        # Parietal
        "P3": "P3",
        "P4": "P4",
        "P7": "P7",
        "P8": "P8",
        "PZ": "Pz",

        # Temporal
        "T7": "T7",
        "T8": "T8",

        # Occipital
        "O1": "O1",
        "O2": "O2",
        "OZ": "Oz",

        # FT9 / FT10 don’t exist in standard_1020 → approximate:
        "FT9": "T7",
        "FT10": "T8",
    }

    return mapping.get(name, None)


def set_chbmit_bipolar_montage(raw: mne.io.BaseRaw):
    """
    Build a custom montage for CHB-MIT bipolar channels.
    For each channel like 'FP1-F7', we place it at the midpoint between Fp1 and F7.
    Then we attach a DigMontage to raw (needed for ICLabel).
    """
    base_pos = _standard1020_pos()
    ch_pos = {}
    missing = set()

    for ch in raw.ch_names:
        if "-" not in ch:
            continue

        left, right = ch.split("-")[:2]
        left_std = _canon_1020_name(left)
        right_std = _canon_1020_name(right)

        if left_std is None or right_std is None:
            missing.add(left)
            missing.add(right)
            continue

        if left_std not in base_pos or right_std not in base_pos:
            missing.add(left_std)
            missing.add(right_std)
            continue

        pos = (base_pos[left_std] + base_pos[right_std]) / 2.0
        ch_pos[ch] = pos

    if not ch_pos:
        print("    WARNING: no positions could be built for any channel – montage not set.")
        return

    montage = mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame="head")
    raw.set_montage(montage, on_missing="ignore")
    print(f"    Custom CHB-MIT bipolar montage set with {len(ch_pos)} channels.")

    if missing:
        print("    NOTE: some electrode names had no mapping to 10-20 and were ignored:",
              sorted(missing))



def is_valid_chbmit_bipolar(ch: str) -> bool:
    """
    Valid CHB-MIT bipolar channels look like: 'FP1-F7' or 'T8-P8-0'
    Invalid examples: '--0', '-', '', etc.
    """
    ch = ch.strip()
    m = re.match(r"^([A-Za-z0-9]+)-([A-Za-z0-9]+)(-\d+)?$", ch)
    if not m:
        return False

    left, right = m.group(1), m.group(2)

    # must be mappable to 10-20 names (this automatically rejects LOC/ROC and empty names)
    return (_canon_1020_name(left) is not None) and (_canon_1020_name(right) is not None)



# =========================================================
#       NORMALIZATION, WAVELET, ADAPTIVE, ASR, WINDOWS, FBANK
# =========================================================

def normalize_raw(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """
    Per-channel z-score normalization:
      X_norm = (X - mean_channel) / std_channel
    """
    data = raw.get_data()  # shape (n_channels, n_times)
    ch_mean = data.mean(axis=1, keepdims=True)
    ch_std = data.std(axis=1, keepdims=True)
    ch_std[ch_std == 0] = 1.0  # avoid divide-by-zero

    data_norm = (data - ch_mean) / ch_std
    raw._data = data_norm  # modify in place

    return raw


def baseline_correct_raw(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """
    Simple baseline correction for continuous EEG:
    subtract per-channel mean over the whole recording.
    """
    data = raw.get_data()
    ch_mean = data.mean(axis=1, keepdims=True)
    data_corr = data - ch_mean
    raw._data = data_corr
    return raw


def wavelet_denoise_raw(raw: mne.io.BaseRaw,
                        wavelet: str = "db4",
                        level: int = 3) -> mne.io.BaseRaw:
    """
    Simple channel-wise wavelet denoising using soft thresholding.
    """
    data = raw.get_data()
    n_channels, n_times = data.shape
    denoised = np.zeros_like(data)

    for ch in range(n_channels):
        x = data[ch, :]
        coeffs = pywt.wavedec(x, wavelet, level=level)
        detail = coeffs[-1]
        sigma = np.median(np.abs(detail)) / 0.6745 if detail.size > 0 else 0.0
        if sigma == 0:
            denoised[ch, :] = x
            continue

        uth = sigma * np.sqrt(2 * np.log(len(x)))  # universal threshold

        new_coeffs = [coeffs[0]]
        for c in coeffs[1:]:
            new_coeffs.append(pywt.threshold(c, value=uth, mode="soft"))

        x_rec = pywt.waverec(new_coeffs, wavelet)
        denoised[ch, :] = x_rec[:n_times]

    raw._data = denoised
    return raw


def adaptive_filter_raw(raw: mne.io.BaseRaw,
                        mu: float = 0.001,
                        filter_len: int = 8,
                        delay: int = 2) -> mne.io.BaseRaw:
    """
    Adaptive/hybrid filtering using an LMS Adaptive Line Enhancer (ALE).
    """
    data = raw.get_data()
    n_channels, n_times = data.shape

    if n_times <= delay + filter_len + 1:
        print("    [adaptive_filter_raw] Signal too short for ALE, skipping.")
        return raw

    filtered = np.zeros_like(data)

    for ch in range(n_channels):
        x = data[ch, :]

        w = np.zeros(filter_len, dtype=float)
        y = np.zeros_like(x)
        e = np.zeros_like(x)

        start = delay + filter_len

        for n in range(start, n_times):
            x_ref = x[n - delay - filter_len:n - delay]
            y[n] = np.dot(w, x_ref)
            e[n] = x[n] - y[n]
            w = w + 2 * mu * e[n] * x_ref

        e[:start] = x[:start]
        filtered[ch, :] = e

    raw._data = filtered
    return raw


def autoreject_asr_raw(raw: mne.io.BaseRaw,
                       z_thresh: float = 5.0,
                       win_sec: float = 1.0) -> mne.io.BaseRaw:
    """
    Simple Autoreject/ASR-like artifact attenuation.
    """
    data = raw.get_data()
    n_channels, n_times = data.shape
    sf = raw.info["sfreq"]
    win_len = int(win_sec * sf)
    if win_len <= 0 or win_len > n_times:
        print("    [autoreject_asr_raw] Window length invalid, skipping.")
        return raw

    cleaned = data.copy()

    for ch in range(n_channels):
        x = data[ch, :]
        n_win = n_times // win_len
        if n_win < 2:
            continue

        rms_vals = []
        for w in range(n_win):
            seg = x[w * win_len:(w + 1) * win_len]
            rms_vals.append(np.sqrt(np.mean(seg ** 2)))
        rms_vals = np.array(rms_vals)

        median_rms = np.median(rms_vals)
        mad_rms = np.median(np.abs(rms_vals - median_rms)) + 1e-8
        z_scores = (rms_vals - median_rms) / mad_rms

        for w in range(n_win):
            if z_scores[w] > z_thresh:
                start = w * win_len
                end = (w + 1) * win_len
                seg = cleaned[ch, start:end]
                factor = median_rms / (rms_vals[w] + 1e-8)
                cleaned[ch, start:end] = seg * factor

    raw._data = cleaned
    return raw


def make_sliding_windows(X: np.ndarray,
                         y: np.ndarray,
                         sf: float,
                         win_sec: float = 2.0,
                         stack_sec: float = 6.0):
    """
    Create sliding-window representation:
      - base window = win_sec (2 s)
      - stacked context = stack_sec (6 s) = 3 consecutive windows
      - stride = win_sec (non-overlapping base windows, overlapping stacks)

    Input:
      X: (n_channels, n_times)
      y: (n_times,)
      sf: sampling frequency

    Output:
      X_win: (n_windows, n_channels, stack_len_samples)
      y_win: (n_windows,)  -> 1 if any seizure sample in that window, else 0
    """
    n_channels, n_times = X.shape
    win_len = int(win_sec * sf)
    stack_len = int(stack_sec * sf)

    if win_len <= 0 or stack_len <= 0 or stack_len > n_times:
        print("    [make_sliding_windows] Invalid window/stack length, skipping windows.")
        return X, y  # fallback: return original

    if stack_len % win_len != 0:
        print("    [make_sliding_windows] stack_sec must be a multiple of win_sec; skipping.")
        return X, y

    step = win_len  # 2 s stride
    n_windows = (n_times - stack_len) // step + 1
    if n_windows <= 0:
        print("    [make_sliding_windows] Not enough samples for sliding windows; skipping.")
        return X, y

    X_win = np.zeros((n_windows, n_channels, stack_len), dtype=X.dtype)
    y_win = np.zeros(n_windows, dtype=y.dtype)

    for i in range(n_windows):
        start = i * step
        end = start + stack_len
        X_win[i] = X[:, start:end]
        # label window as seizure if ANY sample in the window is seizure
        y_win[i] = 1 if np.any(y[start:end] == 1) else 0

    print(f"    Sliding windows created: X_win.shape={X_win.shape}, y_win.shape={y_win.shape}")
    return X_win, y_win


def filterbank_spectral_raw(raw: mne.io.BaseRaw) -> mne.io.BaseRaw:
    """
    Filterbank spectral decomposition into classical EEG bands.
    """
    data = raw.get_data()
    sf = raw.info["sfreq"]
    orig_ch_names = raw.ch_names

    bands = [
        ("delta", 0.5, 4.0),
        ("theta", 4.0, 8.0),
        ("alpha", 8.0, 13.0),
        ("beta", 13.0, 30.0),
        ("gamma", 30.0, 40.0),
    ]

    fb_data_list = []
    fb_names = []

    for band_name, lo, hi in bands:
        print(f"    Filterbank: {band_name} band ({lo}-{hi} Hz)")
        band_data = mne.filter.filter_data(
            data,
            sfreq=sf,
            l_freq=lo,
            h_freq=hi,
            fir_design="firwin",
            verbose=False,
        )
        fb_data_list.append(band_data)
        fb_names.extend([f"{ch}_{band_name}" for ch in orig_ch_names])

    fb_data = np.concatenate(fb_data_list, axis=0)  # (n_channels * n_bands, n_times)

    info = mne.create_info(ch_names=fb_names, sfreq=sf, ch_types="eeg")
    raw_fb = mne.io.RawArray(fb_data, info)

    try:
        montage = raw.get_montage()
        if montage is not None:
            raw_fb.set_montage(montage, on_missing="ignore")
    except Exception:
        pass

    return raw_fb


# =========================================================
#    NEW: CONVERT X, y TO (n_samples, n_features) FOR MODELS
# =========================================================

def build_feature_matrix(X: np.ndarray,
                         y: np.ndarray,
                         sf: float,
                         max_samples_per_record: int = 2000):
    """
    Turn X, y into something classical ML can use:

      - If X is 2D: (n_channels, n_times)
          -> downsample in time and transpose: (n_samples, n_channels)

      - If X is 3D: (n_windows, n_channels, win_len)
          -> extract compact statistical features per window
             (mean, std, RMS per channel) so each window becomes a
             1D feature vector of length = n_channels * 3.

    Returns:
      X_feat: (n_samples, n_features)   # float32
      y_feat: (n_samples,)
    """

    # ---------- CASE 1: continuous 2D signal ----------
    if X.ndim == 2:
        n_channels, n_times = X.shape

        if n_times <= max_samples_per_record:
            step = 1
        else:
            step = max(1, n_times // max_samples_per_record)

        X_ds = X[:, ::step]          # (n_channels, n_downsampled_times)
        y_ds = y[::step]             # (n_downsampled_times,)

        X_feat = X_ds.T.astype(np.float32)  # (n_samples, n_channels)
        return X_feat, y_ds

    # ---------- CASE 2: sliding-window 3D signal ----------
    elif X.ndim == 3:
        # X: (n_windows, n_channels, win_len)
        n_win, n_ch, win_len = X.shape

        # We will compute, for each window and each channel:
        #   - mean over time
        #   - std over time
        #   - RMS over time
        # -> 3 features per channel
        n_feat = n_ch * 3
        feats = np.zeros((n_win, n_feat), dtype=np.float32)

        # Compute stats per window
        for i in range(n_win):
            seg = X[i]  # (n_channels, win_len)
            # mean, std, rms along the time axis
            mean_ch = seg.mean(axis=1)                           # (n_channels,)
            std_ch = seg.std(axis=1)                             # (n_channels,)
            rms_ch = np.sqrt((seg ** 2).mean(axis=1))            # (n_channels,)

            feats[i] = np.concatenate([mean_ch, std_ch, rms_ch]) # (n_feat,)

        X_feat = feats
        y_feat = y

        # Optionally subsample windows if too many
        if n_win > max_samples_per_record:
            idx = np.linspace(0, n_win - 1, max_samples_per_record).astype(int)
            X_feat = X_feat[idx]
            y_feat = y_feat[idx]

        return X_feat, y_feat

    else:
        raise ValueError(f"Unsupported X.ndim = {X.ndim}")



# =========================================================
#              PREPROCESSING PIPELINES
# =========================================================

def preprocess_raw(raw: mne.io.BaseRaw,
                   mode: str,
                   patient: str | None = None,
                   record: str | None = None) -> mne.io.BaseRaw:
    """
    Preprocessing pipeline, controlled by `mode`.
    """
    use_bp = ("filter" in mode)
    use_notch = ("notch" in mode) or (mode == "notch_only")
    has_ica = ("ica" in mode) or (mode == "ica_only")
    has_adapt = ("adapt" in mode) or (mode == "adaptive_only")
    has_asr = ("asr" in mode) or (mode == "asr_only")
    has_base = ("base" in mode) or (mode == "baseline_only")
    has_wavelet = ("wavelet" in mode) or ("wav" in mode) or (mode == "wavelet_only")
    has_fbank = ("fbank" in mode) or (mode == "fbank_only")
    has_norm = ("norm" in mode) or (mode == "norm_only")

    # 1) Optional band-pass
    if use_bp:
        print("    Applying band-pass filter (0.5–40 Hz).")
        raw.filter(LOWCUT, HIGHCUT, fir_design="firwin")
    else:
        print("    Skipping band-pass filter for this mode.")

    # 2) Optional notch
    if use_notch:
        print("    Applying notch filter at 50 Hz.")
        raw.notch_filter(NOTCH_FREQ)
    else:
        print("    Skipping notch filter for this mode.")

    # 3) Always set average reference
    raw.set_eeg_reference("average")

    # 4) Optional ICA + ICLabel (before resampling)
    if has_ica:
        # set custom montage for EEG channels
        set_chbmit_bipolar_montage(raw)

        montage = raw.get_montage()
        if montage is None:
            print("    [ICA] Montage is not set -> skipping ICA/ICLabel for this record.")
        else:
            print(f"    Running ICA + ICLabel for {patient} {record} ...")

            # Work on a copy for ICA
            raw_ica = raw.copy()

            # 1) keep EEG channels only
            raw_ica.pick(mne.pick_types(raw_ica.info, eeg=True))

            # 2) keep ONLY valid CHB-MIT bipolar channels (rejects --0, -, LOC-ROC, VNS, etc.)
            keep = [ch for ch in raw_ica.ch_names if is_valid_chbmit_bipolar(ch)]
            drop = [ch for ch in raw_ica.ch_names if ch not in keep]
            if drop:
                print(f"    [ICA] Dropping invalid/aux EEG channels: {drop}")

            raw_ica.pick(keep)

            # 3) safety: ensure every remaining channel has a montage position
            montage = raw.get_montage()
            ch_pos = montage.get_positions().get("ch_pos", {}) if montage is not None else {}
            pos_chs = set(ch_pos.keys())

            bad_no_pos = [ch for ch in raw_ica.ch_names if ch not in pos_chs]
            if bad_no_pos:
                print(f"    [ICA] Dropping channels with missing montage positions: {bad_no_pos}")
                raw_ica.drop_channels(bad_no_pos)

            # If too few channels remain, ICA/ICLabel becomes unreliable
            if len(raw_ica.ch_names) < 5:
                print(f"    [ICA] Too few valid-position EEG channels ({len(raw_ica.ch_names)}) -> skipping ICA/ICLabel.")
            else:
                # Optional: improve ICA stability without changing the final output
                try:
                    # ICLabel expects something like 1–100 Hz; use safe upper bound
                    sf = raw_ica.info["sfreq"]
                    h_freq = min(100.0, sf / 2.0 - 1.0)
                    raw_ica.filter(l_freq=1.0, h_freq=h_freq, fir_design="firwin", verbose=False)
                except Exception as e:
                    print(f"    [ICA] Warning: could not bandpass raw_ica for ICLabel: {e}")

                ica = ICA(
                    method="picard",
                    fit_params=dict(ortho=False, extended=True),
                    n_components=ICA_N_COMPONENTS,
                    random_state=97,
                )

                ica.fit(raw_ica)

                # ICLabel now sees ONLY channels that have valid positions
                ic_labels = label_components(raw_ica, ica, method="iclabel")

                labels = ic_labels["labels"]
                y_proba = ic_labels["y_pred_proba"]

                artifact_idx = []
                print("    ICLabel component summary:")
                for comp_idx, lab in enumerate(labels):
                    prob = float(y_proba[comp_idx])
                    is_artifact = (lab in ICA_ARTIFACT_CLASSES and prob >= ICA_PROB_THRESHOLD)
                    status = "ARTIFACT" if is_artifact else "kept"
                    print(f"      IC {comp_idx:02d}: label={lab:16s}  prob={prob:0.3f}  -> {status}")
                    if is_artifact:
                        artifact_idx.append(comp_idx)

                if artifact_idx:
                    print(f"    Excluding components: {artifact_idx}")
                    ica.exclude = artifact_idx

                    # Apply ICA only on the channels we fit on (raw_ica), then write them back into raw
                    raw_tmp = raw.copy()
                    raw_tmp.pick(raw_ica.ch_names)  # keep only channels ICA knows
                    raw_tmp = ica.apply(raw_tmp)

                    if raw_tmp.n_times != raw.n_times:
                        raise RuntimeError("Time axis mismatch after ICA apply — cannot merge safely.")

                    # copy cleaned data back into the original raw (only those channels)
                    for ch in raw_ica.ch_names:
                        i_full = raw.ch_names.index(ch)
                        i_tmp = raw_tmp.ch_names.index(ch)
                        raw._data[i_full, :] = raw_tmp._data[i_tmp, :]

                else:
                    print("    No components exceeded artifact threshold → nothing excluded.")
    else:
        print(f"    Skipping ICA/ICLabel (mode = {mode})")



    # 5) Resample (ALL modes go to 256 Hz)
    raw.resample(SF_TARGET)

    # 6) Optional adaptive/hybrid filtering (LMS ALE)
    if has_adapt:
        print("    Applying adaptive/hybrid filtering (LMS Adaptive Line Enhancer).")
        adaptive_filter_raw(raw)

    # 7) Optional ASR/autoreject-like artifact attenuation
    if has_asr:
        print("    Applying Autoreject/ASR-like artifact attenuation.")
        autoreject_asr_raw(raw)

    # 8) Optional baseline correction
    if has_base:
        print("    Applying baseline correction (per-channel DC removal).")
        baseline_correct_raw(raw)

    # 9) Optional wavelet denoising
    if has_wavelet:
        print("    Applying wavelet denoising.")
        wavelet_denoise_raw(raw)

    # 10) Optional filterbank spectral decomposition
    if has_fbank:
        print("    Applying filterbank spectral decomposition (delta–gamma bands).")
        raw = filterbank_spectral_raw(raw)

    # 11) Optional normalization
    if has_norm:
        print("    Applying per-channel z-score normalization.")
        normalize_raw(raw)

    return raw


# =========================================================
#                  LABEL VECTOR (y)
# =========================================================

def create_label_vector(raw: mne.io.BaseRaw, seizure_intervals):
    """
    Create a 0/1 label vector for each time sample in the processed raw.
    """
    sf = raw.info["sfreq"]   # should be SF_TARGET
    n_samples = raw.n_times
    y = np.zeros(n_samples, dtype=np.int8)

    for (start, end) in seizure_intervals:
        s0 = int(start * sf)
        s1 = int(end * sf)
        s0 = max(0, min(s0, n_samples))
        s1 = max(0, min(s1, n_samples))
        if s1 > s0:
            y[s0:s1] = 1

    return y


# =========================================================
#                   PLOTTING  (SAVE FIGURES)
# =========================================================

def plot_before_after(raw_before: mne.io.BaseRaw,
                      raw_after: mne.io.BaseRaw,
                      patient: str,
                      record: str,
                      mode: str,
                      start_sec: float | None = None,
                      duration_sec: float = PLOT_DURATION_SEC,
                      ch_name=None):
    """
    Plot multiple channels for a short duration before vs after preprocessing,
    then SAVE to disk (do not show).
    """

    # ---------- decide which channels to plot ----------
    if isinstance(ch_name, str):
        ch_list = [ch_name]
    elif isinstance(ch_name, (list, tuple)):
        ch_list = list(ch_name)
    else:
        common = sorted(set(raw_before.ch_names).intersection(set(raw_after.ch_names)))
        if not common:
            print("No common channel between before/after, skipping plot.")
            return
        ch_list = common[:N_PLOT_CHANNELS]

    ch_list = [ch for ch in ch_list
               if ch in raw_before.ch_names and ch in raw_after.ch_names]

    if not ch_list:
        print("None of the requested channels exist in both Raw objects, skipping plot.")
        return

    n_ch = len(ch_list)

    if start_sec is None:
        start_sec = 0.0

    # ---------- compute time windows ----------
    sf_b = raw_before.info["sfreq"]
    n_b = raw_before.n_times
    s0_b = int(start_sec * sf_b)
    s1_b = int((start_sec + duration_sec) * sf_b)
    s0_b = max(0, min(s0_b, n_b))
    s1_b = max(0, min(s1_b, n_b))
    if s1_b <= s0_b:
        print("Invalid before-interval for plotting, skipping.")
        return

    sf_a = raw_after.info["sfreq"]
    n_a = raw_after.n_times
    s0_a = int(start_sec * sf_a)
    s1_a = int((start_sec + duration_sec) * sf_a)
    s0_a = max(0, min(s0_a, n_a))
    s1_a = max(0, min(s1_a, n_a))
    if s1_a <= s0_a:
        print("Invalid after-interval for plotting, skipping.")
        return

    # ---------- figure ----------
    fig, axes = plt.subplots(
        n_ch,
        2,
        figsize=(12, 2.5 * n_ch),
        sharex="col",
    )

    if n_ch == 1:
        axes = np.array([axes])

    for i, ch in enumerate(ch_list):
        idx_before = raw_before.ch_names.index(ch)
        idx_after = raw_after.ch_names.index(ch)

        data_b, times_b = raw_before[idx_before, s0_b:s1_b]
        data_b = data_b[0]
        times_b = times_b - times_b[0]

        data_a, times_a = raw_after[idx_after, s0_a:s1_a]
        data_a = data_a[0]
        times_a = times_a - times_a[0]

        ax_b = axes[i, 0]
        ax_a = axes[i, 1]

        ax_b.plot(times_b, data_b * 1e6)
        ax_a.plot(times_a, data_a * 1e6)

        ax_b.set_ylabel(f"{ch}\n(µV)")

        if i == n_ch - 1:
            ax_b.set_xlabel("Time (s)")
            ax_a.set_xlabel("Time (s)")

    axes[0, 0].set_title(
        f"BEFORE preprocessing\n{patient} {record}\nStart: {start_sec:.1f}s",
        fontsize=10,
        pad=12
    )
    axes[0, 1].set_title(
        f"AFTER preprocessing\n{patient} {record}\nStart: {start_sec:.1f}s",
        fontsize=10,
        pad=12
    )

    fig.suptitle(
        f"Before vs After preprocessing – {patient} {record} [{mode}]",
        fontsize=14,
        y=1.02
    )

    plt.tight_layout()

    # ---------- SAVE instead of show ----------
    mode_dir = FIGURES_DIR / mode / patient
    mode_dir.mkdir(parents=True, exist_ok=True)

    safe_record = record.replace(".edf", "")
    fig_name = f"{patient}_{safe_record}_start{start_sec:.1f}s.png"
    fig_path = mode_dir / fig_name

    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print(f"    Figure saved to: {fig_path}")


# =========================================================
#               ONE-RECORD PIPELINE
# =========================================================

def process_one_record(row: pd.Series,
                       mode: str,
                       plot_compare: bool = PLOT_COMPARE):
    """
    Full pipeline for one EDF.
    """
    global PRINTED_PATIENTS

    seizure_intervals = parse_intervals(row["seizure_intervals"])
    patient = row["patient"]

    if seizure_intervals:
        sz_start, sz_end = seizure_intervals[0]
        start_to_plot = sz_start
        duration_to_plot = max(0.1, min(PLOT_DURATION_SEC, sz_end - sz_start))
    else:
        start_to_plot = 0.0
        duration_to_plot = PLOT_DURATION_SEC

    raw = load_raw_record(row)

    if patient not in PRINTED_PATIENTS:
        print(f"\nChannels used for patient {patient} (after duplicate removal):")
        print(raw.ch_names)
        PRINTED_PATIENTS.add(patient)

    raw_before = raw.copy() if plot_compare else None

    raw = preprocess_raw(raw, mode=mode, patient=patient, record=row["record"])

    if plot_compare and raw_before is not None:
        plot_before_after(
            raw_before,
            raw,
            patient=patient,
            record=row["record"],
            mode=mode,
            start_sec=start_to_plot,
            duration_sec=duration_to_plot,
            ch_name=PLOT_CHANNEL,
        )

    y = create_label_vector(raw, seizure_intervals)
    X = raw.get_data()
    ch_names = raw.ch_names
    sf = raw.info["sfreq"]

    # ----- Optional sliding windows (2 s windows + 6 s stacking) -----
    has_win = ("win" in mode) or (mode == "win_only")
    if has_win:
        print("    Applying sliding windows (2 s windows + 6 s stacking).")
        X, y = make_sliding_windows(X, y, sf, win_sec=2.0, stack_sec=6.0)

    return X, y, ch_names, sf


def save_timing_report(timing_rows: list[tuple[str, str, float]],
                       out_path: Path,
                       mode: str):
    """
    Create a timing report for preprocessing runtime per (patient, record)
    **for a single preprocessing mode**.

    Parameters
    ----------
    timing_rows : list of (patient, record, runtime_seconds)
        One entry per EDF record in this mode.
    out_path : Path
        PDF file path to write (CSV will be written next to it).
    mode : str
        Name of the preprocessing mode (for title only).
    """
    if not timing_rows:
        print("No timing rows to report.")
        return

    # ---- Build rows for table ----
    rows = []
    total_sec_mode = 0.0

    for patient, record, rt_sec in sorted(timing_rows, key=lambda x: (x[0], x[1])):
        total_sec_mode += rt_sec
        rt_min = rt_sec / 60.0
        rt_hr = rt_sec / 3600.0

        # nice H:M:S string
        hours = int(rt_sec // 3600)
        minutes = int((rt_sec % 3600) // 60)
        seconds = int(rt_sec % 60)
        hms = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

        rows.append([
            patient,
            record,
            f"{rt_sec:.2f}",   # total seconds for THIS record
            f"{rt_min:.2f}",   # minutes
            f"{rt_hr:.3f}",    # hours
            hms,               # H:M:S formatted
        ])

    # ---- Save as CSV ----
    csv_path = out_path.with_suffix(".csv")
    df = pd.DataFrame(rows, columns=[
        "patient",
        "record",
        "seconds",
        "minutes",
        "hours",
        "hh_mm_ss",
    ])
    df.to_csv(csv_path, index=False)
    print(f"Timing CSV report saved to: {csv_path}")

    # ---- Save as PDF (table) ----
    header = ["Patient", "Record", "Seconds", "Minutes", "Hours", "H:M:S"]

    fig_height = 1.5 + 0.35 * len(rows)
    fig, ax = plt.subplots(figsize=(11.0, fig_height))
    ax.axis("off")

    table = ax.table(
        cellText=[header] + rows,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.2, 1.2)

    # Pretty title with total mode time
    total_hours = int(total_sec_mode // 3600)
    total_minutes = int((total_sec_mode % 3600) // 60)
    total_seconds = int(total_sec_mode % 60)
    total_hms = f"{total_hours:02d}:{total_minutes:02d}:{total_seconds:02d}"

    ax.set_title(
        f"Preprocessing Runtime per Record – mode = '{mode}'\n"
        f"Total mode runtime: {total_hms} (~{total_sec_mode:.1f} seconds)",
        fontsize=12,
        pad=20,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        pdf.savefig(fig, bbox_inches="tight")

    plt.close(fig)
    print(f"Timing PDF report saved to: {out_path}")




# =========================================================
#                        MAIN
# =========================================================

def main():
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

    # start timer for entire script
    start_time = time.time()

    df = pd.read_csv(METADATA_PATH)
    print(f"Loaded metadata: {len(df)} records (before filtering)")


    # Loop over each preprocessing mode
    for mode in PREPROC_MODES:
        print("\n" + "=" * 60)
        print(f"Running preprocessing mode: {mode}")
        print("=" * 60)

        mode_out_dir = PROCESSED_DIR / mode
        mode_out_dir.mkdir(parents=True, exist_ok=True)

        # 🔹 Collect per-record runtimes for THIS mode
        timing_rows_mode: list[tuple[str, str, float]] = []

        # path for this mode's timing report
        timing_report_path = REPORTS_DIR / f"preprocessing_timing_{mode}.pdf"

        # loop over all records in metadata
        for idx, row in df.iterrows():
            patient = row["patient"]
            record = row["record"]
            record_id = os.path.splitext(record)[0]  # e.g. "chb01_03"

            # patient-specific subfolder inside each mode
            patient_dir = mode_out_dir / patient
            patient_dir.mkdir(parents=True, exist_ok=True)

            out_path = patient_dir / f"{patient}_{record_id}.npz"

            print(f"\n[{idx+1}/{len(df)}] {mode}: Processing {patient} - {record} ...")

            t0 = time.time()
            try:
                X, y, ch_names, sf = process_one_record(row, mode=mode)
            except Exception as e:
                print(f"  ERROR processing {patient} - {record}: {e}")
                continue
            t1 = time.time()

            elapsed_sec = t1 - t0
            timing_rows_mode.append((patient, record, elapsed_sec))

            print(
                f"  Runtime for {patient} {record} in mode '{mode}': "
                f"{elapsed_sec:.2f} s"
            )

            # Save preprocessed data (compressed)
            np.savez_compressed(
                out_path,
                X=X.astype(np.float32),
                y=y.astype(np.int8),
                channels=np.array(ch_names),
                sfreq=np.array(sf, dtype=np.float32),
                patient=np.array(patient),
                record=np.array(record),
            )

            print(f"  Saved: {out_path}")
            print(f"  Shape X: {X.shape}, y: {y.shape}, seizure_ratio: {y.mean():.6f}")

        # 🔹 After finishing THIS mode → write its timing report once
        save_timing_report(timing_rows_mode, timing_report_path, mode)

    # print total runtime for the whole script
    elapsed = time.time() - start_time
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)
    hours = int(elapsed // 3600)
    print(
        f"\nTotal script runtime: {hours} h {minutes % 60} min {seconds} s "
        f"(~{elapsed:.1f} seconds)"
    )


if __name__ == "__main__":
    main()

