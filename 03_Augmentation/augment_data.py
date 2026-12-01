# augment_data.py
# PHASE 4 - DATA AUGMENTATION (Signal-level / Window-level)
# Saves ONE augmented version per original file into:
#   data_processed_aug/<preproc>/<patient>/<record>__aug.npz
# Also appends a TXT log after EACH record.
#
# Faster skipping: we build a set of existing augmented filenames ONCE per patient folder.

import numpy as np
import os
from pathlib import Path

import sys

# Keep the original numbered folder layout while allowing direct script execution.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01_Preprocessing"))

from preprocess_data import PROCESSED_DIR, make_sliding_windows

# =========================================================
# OUTPUT FOLDER
# =========================================================
BASE_DIR = Path(os.environ.get("EEG_DATA_ROOT", Path(__file__).resolve().parent.parent)).expanduser().resolve()
AUG_PROCESSED_DIR = BASE_DIR / "data_processed_aug"
AUG_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

LOG_PATH = AUG_PROCESSED_DIR / "augmentation_log.txt"

# =========================================================
# AUGMENT CONFIG (safe defaults)
# =========================================================

#Gaussian noise: adds small random noise to simulate sensor/background noise.
#Amplitude scaling: multiplies the signal by a random factor to simulate gain/impedance changes.
#Time shift: circularly shifts the window in time to simulate timing misalignment.
#Time mask: zeros out a random time segment to simulate brief signal loss/artifacts.
#Channel dropout: zeros out entire channels with a small probability to simulate electrode detachment.

RANDOM_SEED = 42
APPLY_ONLY_IF_HAS_SEIZURE = False  # if True: only augment records with seizures

NOISE_STD = 0.01           # relative multiplier
AMP_SCALE_MIN = 0.9
AMP_SCALE_MAX = 1.1

TIME_SHIFT_MAX_SEC = 0.25  # shift windows up to ±250ms
TIME_MASK_SEC = 0.5        # mask 0.5 sec
CHANNEL_DROPOUT_P = 0.05   # probability to drop each channel


# =========================================================
# Helpers
# =========================================================
def ensure_windows(X, y, sf, win_sec=2.0, stack_sec=6.0):
    """If X is continuous (2D), convert to windows (3D). If already 3D, keep it."""
    if X.ndim == 3:
        return X, y
    Xwin, ywin = make_sliding_windows(X, y, sf, win_sec=win_sec, stack_sec=stack_sec)
    if getattr(Xwin, "ndim", None) != 3:
        raise ValueError("ensure_windows failed: expected 3D windows after conversion.")
    return Xwin, ywin


def _append_log_line(line: str):
    """Append a line to the log (after each saved record)."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")


def aug_gaussian_noise(X, rng):
    base_std = float(np.std(X) + 1e-8)
    std = float(NOISE_STD * base_std)
    noise = rng.normal(0.0, std, size=X.shape).astype(np.float32)
    return (X + noise).astype(np.float32), {"type": "gaussian_noise", "std": std}


def aug_amplitude_scale(X, rng):
    scale = float(rng.uniform(AMP_SCALE_MIN, AMP_SCALE_MAX))
    return (X * scale).astype(np.float32), {"type": "amplitude_scale", "scale": scale}


def aug_time_shift(X, sf, rng):
    max_shift = int(TIME_SHIFT_MAX_SEC * sf)
    if max_shift < 1:
        return X.astype(np.float32), {"type": "time_shift", "shift_samples": 0}

    shift = int(rng.integers(-max_shift, max_shift + 1))
    if shift == 0:
        return X.astype(np.float32), {"type": "time_shift", "shift_samples": 0}

    Xs = np.roll(X, shift=shift, axis=2).astype(np.float32)
    return Xs, {"type": "time_shift", "shift_samples": shift}


def aug_time_mask(X, sf, rng):
    win_len = X.shape[2]
    mask_len = int(TIME_MASK_SEC * sf)

    if mask_len < 1 or mask_len >= win_len:
        return X.astype(np.float32), {"type": "time_mask", "start": None, "mask_len": 0}

    start = int(rng.integers(0, win_len - mask_len))
    X2 = X.copy()
    X2[:, :, start:start + mask_len] = 0.0
    return X2.astype(np.float32), {"type": "time_mask", "start": start, "mask_len": mask_len}


def aug_channel_dropout(X, rng):
    X2 = X.copy()
    n_ch = X.shape[1]
    drop = (rng.random(n_ch) < CHANNEL_DROPOUT_P)
    n_dropped = int(drop.sum())

    if n_dropped > 0:
        X2[:, drop, :] = 0.0

    return X2.astype(np.float32), {
        "type": "channel_dropout",
        "dropped_channels": n_dropped,
        "p": CHANNEL_DROPOUT_P
    }


def apply_augmentations_with_trace(Xwin, sf, rng):
    """Apply augmentations and return (Xaug, trace)."""
    trace = []

    Xaug, info = aug_gaussian_noise(Xwin, rng)
    trace.append(info)

    Xaug, info = aug_amplitude_scale(Xaug, rng)
    trace.append(info)

    Xaug, info = aug_time_shift(Xaug, sf, rng)
    trace.append(info)

    Xaug, info = aug_time_mask(Xaug, sf, rng)
    trace.append(info)

    Xaug, info = aug_channel_dropout(Xaug, rng)
    trace.append(info)

    return Xaug.astype(np.float32), trace


def _format_trace(trace):
    """Readable one-line summary for the TXT log."""
    parts = []
    for t in trace:
        typ = t.get("type", "unknown")
        if typ == "gaussian_noise":
            parts.append(f"random noise(std={t['std']:.6g})")
        elif typ == "amplitude_scale":
            parts.append(f"amplitude scale(scale={t['scale']:.4f})")
        elif typ == "time_shift":
            parts.append(f"time shift(shift_samples={t['shift_samples']})")
        elif typ == "time_mask":
            parts.append(f"time mask(start={t['start']}, len={t['mask_len']})")
        elif typ == "channel_dropout":
            parts.append(f"channel dropout(dropped={t['dropped_channels']}, p={t['p']})")
        else:
            parts.append(typ)
    return ", ".join(parts)


# =========================================================
# Main
# =========================================================
def main():
    rng = np.random.default_rng(RANDOM_SEED)

    preproc_list = sorted([p for p in PROCESSED_DIR.iterdir() if p.is_dir()])
    print(f"Found preprocessing modes: {[p.name for p in preproc_list]}")

    # write header once
    if not LOG_PATH.exists():
        _append_log_line("=== Augmentation Log ===")
        _append_log_line(f"RANDOM_SEED={RANDOM_SEED}")
        _append_log_line("Format: <outfile> : <augmentations summary>")
        _append_log_line("")

    for preproc_dir in preproc_list:
        preproc = preproc_dir.name
        print("\n" + "=" * 70)
        print(f"Augmenting preproc mode: {preproc}")
        print("=" * 70)

        for patient_dir in sorted([p for p in preproc_dir.iterdir() if p.is_dir()]):
            patient = patient_dir.name

            out_patient_dir = AUG_PROCESSED_DIR / preproc / patient
            out_patient_dir.mkdir(parents=True, exist_ok=True)

            # ✅ FAST: list existing augmented files ONCE (Drive metadata hit once)
            existing_aug_files = {p.name for p in out_patient_dir.glob("*.npz")}

            npz_files = sorted(patient_dir.glob("*.npz"))
            if not npz_files:
                continue

            for fpath in npz_files:
                out_name = fpath.stem + "__aug.npz"

                # ✅ FAST skip check (in-memory)
                if out_name in existing_aug_files:
                    # print(f"  [Exists] {patient}/{out_name} (skipping)")
                    continue

                try:
                    d = np.load(fpath, allow_pickle=True)
                    X = d["X"]
                    y = d["y"]
                    sf = float(d["sfreq"])
                except Exception as e:
                    print(f"  [Skip] {patient}/{fpath.name}: load error: {e}")
                    continue

                if APPLY_ONLY_IF_HAS_SEIZURE and (float(np.mean(y)) == 0.0):
                    continue

                try:
                    Xwin, ywin = ensure_windows(X, y, sf)
                except Exception as e:
                    print(f"  [Skip] {patient}/{fpath.name}: {e}")
                    continue

                Xaug, trace = apply_augmentations_with_trace(Xwin, sf, rng)

                out_path = out_patient_dir / out_name
                np.savez_compressed(
                    out_path,
                    X=Xaug.astype(np.float32),
                    y=ywin.astype(np.int8),
                    sfreq=np.array(sf, dtype=np.float32),
                )

                # update in-memory set so next checks are instant
                existing_aug_files.add(out_name)

                summary = _format_trace(trace)
                log_line = f"{preproc}/{patient}/{out_name} : {summary}"
                _append_log_line(log_line)

                print(f"  Saved: {patient}/{out_name}")
                print(f"  Log:   {log_line}")

    print("\n✅ Phase 4 augmentation finished.")
    print(f"Augmented data saved under: {AUG_PROCESSED_DIR}")
    print(f"Log saved at: {LOG_PATH}")


if __name__ == "__main__":
    main()
