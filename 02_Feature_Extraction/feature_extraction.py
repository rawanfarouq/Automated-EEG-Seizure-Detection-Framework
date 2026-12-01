# ================================================================
#  PHASE 3 - UNIVERSAL WINDOW-BASED FEATURE EXTRACTION (UPDATED)
#      → Supports compressed .npz from preprocessing
# ================================================================

import numpy as np
import os
from pathlib import Path
from scipy.stats import skew, kurtosis, entropy
from scipy.signal import welch
import pywt
from scipy.spatial import cKDTree

import sys

# Keep the original numbered folder layout while allowing direct script execution.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_Preprocessing"))

from preprocess_data import (
    PROCESSED_DIR,
    make_sliding_windows,   # convert 2D → 3D windows
)

# ================================================================
#  CONFIG
# ================================================================
FEAT_MODES = [
    "stat_only",  #Statistical Features - mean, std, rms, var, skew, kurtosis, energy per channel
    "fft_only",   #Frequency-domain Features - bandpower + spectral entropy per channel
    "wavelet_only", #Wavelet Features - energy of wavelet coeff levels

    #Hjorth Parameters - Hjorth Activity measures the signal’s power,
    # Mobility measures how fast it changes, and Complexity measures how irregular those changes are.
    "hjorth_only",   
    "morph_only",
    "lyapunov_only",
    "combined_all",
]

BASE_DIR = Path(os.environ.get("EEG_DATA_ROOT", Path(__file__).resolve().parent.parent)).expanduser().resolve()
PROCESSED_DIR = Path(os.environ.get("EEG_FEATURE_INPUT", BASE_DIR / "data_processed")).expanduser().resolve()
OUT_DIR = Path(os.environ.get("EEG_FEATURE_OUTPUT", BASE_DIR / "data_features")).expanduser().resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================
#  Lyapunov speed controls
# =========================
LLE_SEG_SEC = 2.0              # B: compute LLE on 2 seconds only (inside each 6s window)
NONSEIZURE_RATIO = 0.10        # C: compute LLE for 10% of non-seizure windows
NONSEIZURE_PER_SEIZURE = 3     # C: additionally cap using k * (#seizure windows)
RANDOM_SEED = 42


COMPONENT_MODES = [
    "stat_only",
    "fft_only",
    "wavelet_only",
    "hjorth_only",
    "morph_only",
    "lyapunov_only",
]

def _feature_file_path(mode: str, preproc: str, patient: str, fname: str) -> Path:
    return OUT_DIR / mode / preproc / patient / fname

def _try_load_feature_file(mode: str, preproc: str, patient: str, fname: str):
    """Return (Xf, yf) if feature file exists else (None, None)."""
    p = _feature_file_path(mode, preproc, patient, fname)
    if not p.exists():
        return None, None
    d = np.load(p, allow_pickle=True)
    return d["X"], d["y"]


def _compute_features_from_windows(Xwin, ywin, yseg, sf, mode: str):
    feats = []

    if mode == "lyapunov_only":
        lle = compute_lyapunov_features_bc(Xwin, ywin, yseg, sf)
        return lle, np.asarray(ywin)

    for i in range(Xwin.shape[0]):
        win = Xwin[i]

        if mode == "stat_only":
            f = extract_stat_features(win)
        elif mode == "fft_only":
            f = extract_fft_features(win, sf)
        elif mode == "wavelet_only":
            f = extract_wavelet_features(win)
        elif mode == "hjorth_only":
            f = extract_hjorth(win)
        elif mode == "morph_only":
            f = extract_morph_features(win)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        feats.append(f)

    return np.asarray(feats), np.asarray(ywin)




# ================================================================
#  FEATURE EXTRACTORS (WINDOW-BASED)
# ================================================================

def extract_stat_features(win):
    mean = win.mean(axis=1)
    std = win.std(axis=1)
    rms = np.sqrt((win ** 2).mean(axis=1))
    var = np.var(win, axis=1)
    sk = skew(win, axis=1)
    kt = kurtosis(win, axis=1)
    energy = np.sum(win ** 2, axis=1)
    return np.concatenate([mean, std, rms, var, sk, kt, energy])


def extract_fft_features(win, sf):
    freqs, psd = welch(win, sf, axis=1)
    psd = np.maximum(psd, 1e-12)

    bands = {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 13),
        "beta":  (13, 30),
        "gamma": (30, 40),
    }

    feats = []
    for ch in range(win.shape[0]):
        ch_psd = psd[ch]

        for lo, hi in bands.values():
            idx = (freqs >= lo) & (freqs <= hi)
            feats.append(np.trapezoid(ch_psd[idx], freqs[idx]))

        p = ch_psd / np.sum(ch_psd)
        feats.append(entropy(p))

    return np.array(feats)


def extract_wavelet_features(win, wavelet="db4", level=3):
    feats = []
    for ch in range(win.shape[0]):
        coeffs = pywt.wavedec(win[ch], wavelet, level=level)
        for c in coeffs:
            feats.append(np.sum(c ** 2))
    return np.array(feats)


def extract_hjorth(win):
    feats = []
    for ch in range(win.shape[0]):
        x = win[ch]
        dx = np.diff(x)
        ddx = np.diff(dx)

        activity = np.var(x)
        mobility = np.sqrt(np.var(dx) / (np.var(x) + 1e-8))
        complexity = np.sqrt(
            (np.var(ddx) / (np.var(dx) + 1e-8)) / (mobility + 1e-8)
        )
        feats.extend([activity, mobility, complexity])
    return np.array(feats)


def _embed(x, m, tau):
    n = len(x) - (m - 1) * tau
    if n <= 0:
        return None
    return np.column_stack([x[i:i+n] for i in range(0, m*tau, tau)])

def largest_lyapunov_rosenstein_fast(x, fs, m=6, tau=None, theiler=None, max_t=None,
                                    k=20):
    """
    Fast Rosenstein LLE for ONE channel in ONE window.
    Uses KDTree and kNN to avoid O(N^2).
    Returns LLE (per second). If fails -> np.nan.
    """
    x = np.asarray(x, dtype=np.float32)

    if tau is None:
        tau = max(1, int(0.01 * fs))     # ~10 ms
    if theiler is None:
        theiler = int(0.5 * fs)          # for 6s windows, 0.5s exclusion is usually enough
    if max_t is None:
        max_t = int(0.25 * fs)           # fit early divergence

    X = _embed(x, m=m, tau=tau)
    if X is None:
        return np.nan

    N = X.shape[0]
    if N < (max_t + 2):
        return np.nan

    tree = cKDTree(X)
    # query k neighbors for every point (includes itself at idx 0)
    dists, idxs = tree.query(X, k=min(k, N))

    nn = np.full(N, -1, dtype=np.int32)
    for i in range(N):
        # find first neighbor outside Theiler window
        candidates = idxs[i]
        for j in candidates:
            if j == i:
                continue
            if abs(j - i) > theiler:
                nn[i] = j
                break

    valid_i = np.where(nn >= 0)[0]
    if len(valid_i) < 10:
        return np.nan

    max_t = min(max_t, N - 1)

    div = []
    t_vals = np.arange(1, max_t + 1)

    for t in t_vals:
        ii = valid_i[valid_i + t < N]
        if len(ii) == 0:
            div.append(np.nan)
            continue

        jj = nn[ii] + t
        ok = (jj < N)
        ii = ii[ok]
        jj = jj[ok]
        if len(ii) == 0:
            div.append(np.nan)
            continue

        d_t = np.linalg.norm(X[ii] - X[jj], axis=1)
        d_t = d_t[d_t > 1e-12]
        if len(d_t) == 0:
            div.append(np.nan)
        else:
            div.append(np.mean(np.log(d_t)))

    div = np.array(div, dtype=float)
    good = np.isfinite(div)
    if good.sum() < 5:
        return np.nan

    t = t_vals[good] / fs
    y = div[good]

    a, b = np.polyfit(t, y, 1)
    return float(a)   # per second

def _pick_lle_segment_indices(y_seg_row, sf, seg_sec=LLE_SEG_SEC):
    """
    B: Choose segment indices inside the 6s window.
    - If seizure exists in y_seg_row -> choose a segment centered inside seizure region
    - Else -> choose middle segment
    Returns (s0, s1) indices within [0, stack_len)
    """
    stack_len = len(y_seg_row)
    seg_len = int(seg_sec * sf)
    seg_len = max(16, min(seg_len, stack_len))  # safety

    seizure_idx = np.where(y_seg_row == 1)[0]
    if len(seizure_idx) > 0:
        # center inside seizure region
        center = int((seizure_idx[0] + seizure_idx[-1]) / 2)
        s0 = center - seg_len // 2
        s1 = s0 + seg_len
    else:
        # middle of window
        s0 = (stack_len - seg_len) // 2
        s1 = s0 + seg_len

    # clamp
    if s0 < 0:
        s0 = 0
        s1 = seg_len
    if s1 > stack_len:
        s1 = stack_len
        s0 = stack_len - seg_len

    return s0, s1


def _build_lle_compute_mask(ywin, ratio=NONSEIZURE_RATIO, k_per_seiz=NONSEIZURE_PER_SEIZURE, seed=RANDOM_SEED):
    """
    C: compute LLE for all seizure windows + sampled subset of non-seizure windows.
    Returns mask (n_windows,) boolean.
    """
    rng = np.random.default_rng(seed)

    ywin = np.asarray(ywin).astype(int)
    seiz_idx = np.where(ywin == 1)[0]
    non_idx = np.where(ywin == 0)[0]

    mask = np.zeros(len(ywin), dtype=bool)
    mask[seiz_idx] = True  # always compute seizure windows

    if len(non_idx) == 0:
        return mask

    # choose subset of non-seizure windows
    n_by_ratio = int(np.ceil(ratio * len(non_idx)))
    n_by_k = int(k_per_seiz * len(seiz_idx)) if len(seiz_idx) > 0 else n_by_ratio
    n_pick = max(1, min(len(non_idx), min(n_by_ratio, n_by_k)))

    pick = rng.choice(non_idx, size=n_pick, replace=False)
    mask[pick] = True
    return mask


def compute_lyapunov_features_bc(Xwin, ywin, yseg, sf):
    """
    Returns:
      lle_feats: (n_windows, n_channels) float32
    B: segment selection (seizure-overlap if possible)
    C: compute only for subset windows, others -> 0
    """
    n_windows, n_channels, stack_len = Xwin.shape
    lle = np.zeros((n_windows, n_channels), dtype=np.float32)

    mask = _build_lle_compute_mask(ywin)

    for i in range(n_windows):
        if not mask[i]:
            continue

        # choose segment indices
        if (yseg is not None):
            s0, s1 = _pick_lle_segment_indices(yseg[i], sf, seg_sec=LLE_SEG_SEC)
        else:
            # fallback if we don't have per-sample labels
            seg_len = int(LLE_SEG_SEC * sf)
            seg_len = max(16, min(seg_len, stack_len))
            s0 = (stack_len - seg_len) // 2
            s1 = s0 + seg_len

        for ch in range(n_channels):
            lle[i, ch] = largest_lyapunov_rosenstein_fast(Xwin[i, ch, s0:s1], sf, m=6, k=20)

    return lle


def extract_morph_features(win):
    """Morphological features per channel."""
    feats = []

    for ch in range(win.shape[0]):
        x = win[ch]

        pp = np.max(x) - np.min(x)                # peak-to-peak
        zc = np.sum(np.diff(np.sign(x)) != 0)     # zero crossings
        ssc = np.sum(np.diff(np.sign(np.diff(x))) != 0)  # slope sign changes

        pos_area = np.sum(x[x > 0])
        neg_area = np.sum(np.abs(x[x < 0]))
        total_area = np.sum(np.abs(x))

        feats.extend([pp, zc, ssc, pos_area, neg_area, total_area])

    return np.array(feats)



# ================================================================
#  MAIN WINDOW-BASED FEATURE EXTRACTION LOGIC
# ================================================================

def ensure_windows(X, y, sf):
    """
    If 2D -> create windows AND keep y_seg for seizure-local segment selection.
    If already 3D -> we only have ywin (no sample-level), so y_seg=None (fallback).
    """
    if X.ndim == 3:
        return X, y, None

    Xwin, ywin, yseg = make_sliding_windows_with_ysegments(X, y, sf, win_sec=2.0, stack_sec=6.0)
    if Xwin is None:
        return X, y, None

    print(f"    Sliding windows created: X_win.shape={Xwin.shape}, y_win.shape={ywin.shape}")
    return Xwin, ywin, yseg


def make_sliding_windows_with_ysegments(X, y, sf, win_sec=2.0, stack_sec=6.0):
    """
    Same as make_sliding_windows, but also returns y_seg:
      y_seg: (n_windows, stack_len) labels per sample inside each stacked window
    """
    n_channels, n_times = X.shape
    win_len = int(win_sec * sf)
    stack_len = int(stack_sec * sf)

    if win_len <= 0 or stack_len <= 0 or stack_len > n_times:
        return None, None, None

    if stack_len % win_len != 0:
        return None, None, None

    step = win_len
    n_windows = (n_times - stack_len) // step + 1
    if n_windows <= 0:
        return None, None, None

    X_win = np.zeros((n_windows, n_channels, stack_len), dtype=X.dtype)
    y_win = np.zeros(n_windows, dtype=np.int8)
    y_seg = np.zeros((n_windows, stack_len), dtype=np.int8)

    for i in range(n_windows):
        s = i * step
        e = s + stack_len
        X_win[i] = X[:, s:e]
        seg = y[s:e].astype(np.int8)
        y_seg[i] = seg
        y_win[i] = 1 if np.any(seg == 1) else 0

    return X_win, y_win, y_seg



def extract_features_from_npz(npz_path, feat_mode, preproc=None, patient=None, fname=None):
    """Load compressed .npz → ensure windows → extract OR reuse cached features."""

    data = np.load(npz_path, allow_pickle=True)
    X = data["X"]
    y = data["y"]
    sf = float(data["sfreq"])

    # Ensure window-based representation
    Xwin, ywin, yseg = ensure_windows(X, y, sf)

    # --- Normal single-mode extraction (no caching needed) ---
    if feat_mode != "combined_all":
        Xf, yf = _compute_features_from_windows(Xwin, ywin, yseg, sf, feat_mode)
        return Xf, yf


    # --- combined_all: try load each component, compute only missing, then concat ---
    if preproc is None or patient is None or fname is None:
        raise ValueError("combined_all requires preproc, patient, fname for caching.")

    parts = []
    for mode in COMPONENT_MODES:
        X_part, y_part = _try_load_feature_file(mode, preproc, patient, fname)

        if X_part is not None:
            # basic safety: if mismatch, recompute
            if len(X_part) != len(ywin):
                print(f"⚠️ Cached {mode} has different #windows. Recomputing {mode}...")
                X_part, _ = _compute_features_from_windows(Xwin, ywin, yseg, sf, mode)
        else:
            print(f"➤ {mode} not found for {fname}. Computing it now...")
            X_part, _ = _compute_features_from_windows(Xwin, ywin, yseg, sf, mode)

        parts.append(X_part)

    X_combined = np.concatenate(parts, axis=1)
    return X_combined.astype(np.float32), ywin.astype(np.int8)



# ================================================================
#  PROCESS ALL MODES
# ================================================================

def process_all_modes():
    """Extract features for every:
        - preprocessing mode
        - patient
        - recording
        - feature mode
    """

    for feat_mode in FEAT_MODES:
        print("\n====================================================")
        print(f"FEATURE EXTRACTION MODE = {feat_mode}")
        print("====================================================\n")

        mode_out_dir = OUT_DIR / feat_mode
        mode_out_dir.mkdir(parents=True, exist_ok=True)

        for preproc in sorted(os.listdir(PROCESSED_DIR)):
            preproc_dir = PROCESSED_DIR / preproc
            if not preproc_dir.is_dir():
                continue

            print(f"\n💬 Preprocessing mode: {preproc}")
            out_preproc_dir = mode_out_dir / preproc
            out_preproc_dir.mkdir(parents=True, exist_ok=True)

            for patient in sorted(os.listdir(preproc_dir)):
                patient_dir = preproc_dir / patient
                if not patient_dir.is_dir():
                    continue

                out_patient_dir = out_preproc_dir / patient
                out_patient_dir.mkdir(parents=True, exist_ok=True)

                for f in sorted(os.listdir(patient_dir)):
                    npz_path = patient_dir / f
                    print(f"    → Extracting features from {f}")

                    Xf, yf = extract_features_from_npz(npz_path, feat_mode, preproc=preproc, patient=patient, fname=f)

                    # SAVE COMPRESSED
                    np.savez_compressed(
                        out_patient_dir / f,
                        X=Xf.astype(np.float32),
                        y=yf.astype(np.int8),
                    )


# ================================================================
if __name__ == "__main__":
    process_all_modes()
