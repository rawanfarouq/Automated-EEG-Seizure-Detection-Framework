# ============================================================
# sliding_windows_all_preprocessed.py
#
# Goal:
#   Load ALL already-preprocessed .npz files in:
#       MastersCodeColab/data_processed/<mode>/<patient>/*.npz
#   Apply sliding windows (2s windows + 6s stacking) IF X is 2D
#   If X is already windowed (3D), still SAVE it to output folder.
#   Save outputs to:
#       MastersCodeColab/data_processed_windowed/<mode>/<patient>/*.npz
# ============================================================

import os
from pathlib import Path
import numpy as np


# =========================
# Paths
# =========================
BASE_DIR = Path(os.environ.get("EEG_DATA_ROOT", Path(__file__).resolve().parent.parent)).expanduser().resolve()
IN_DIR = BASE_DIR / "data_processed"
OUT_DIR = BASE_DIR / "data_processed_windowed"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =========================
# Window config
# =========================
WIN_SEC = 2.0
STACK_SEC = 6.0


# =========================
# Sliding windows function
# =========================
def make_sliding_windows(
    X: np.ndarray,
    y: np.ndarray,
    sf: float,
    win_sec: float = 2.0,
    stack_sec: float = 6.0,
):
    """
    Input:
      X: (n_channels, n_times)
      y: (n_times,)

    Output:
      X_win: (n_windows, n_channels, stack_len_samples)
      y_win: (n_windows,) -> 1 if any seizure sample in window, else 0
    """
    if X.ndim != 2:
        raise ValueError(f"Expected X 2D. Got X.ndim={X.ndim}")

    n_channels, n_times = X.shape
    win_len = int(win_sec * sf)
    stack_len = int(stack_sec * sf)

    if win_len <= 0 or stack_len <= 0:
        raise ValueError("win_len/stack_len became <= 0. Check sf, win_sec, stack_sec.")

    if stack_len > n_times:
        # Not enough samples for one stack; return original (no windowing)
        return X, y

    if stack_len % win_len != 0:
        # Requires stack_sec multiple of win_sec
        return X, y

    step = win_len
    n_windows = (n_times - stack_len) // step + 1
    if n_windows <= 0:
        return X, y

    X_win = np.zeros((n_windows, n_channels, stack_len), dtype=X.dtype)
    y_win = np.zeros((n_windows,), dtype=y.dtype)

    for i in range(n_windows):
        start = i * step
        end = start + stack_len
        X_win[i] = X[:, start:end]
        y_win[i] = 1 if np.any(y[start:end] == 1) else 0

    return X_win, y_win


# =========================
# Process one file
# =========================
def process_one_npz(in_path: Path, out_path: Path):
    npz = np.load(in_path, allow_pickle=True)

    X = npz["X"]
    y = npz["y"]

    # sfreq may be stored as scalar or array([256.])
    sf_arr = npz["sfreq"]
    sf = float(sf_arr) if np.isscalar(sf_arr) else float(sf_arr.reshape(-1)[0])

    channels = npz["channels"]
    patient = str(npz["patient"])
    record = str(npz["record"])

    # -------- If X is 2D -> window it --------
    if X.ndim == 2:
        Xw, yw = make_sliding_windows(X, y, sf, win_sec=WIN_SEC, stack_sec=STACK_SEC)
        windows_applied = int(Xw.ndim == 3)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            X=Xw.astype(np.float32),
            y=yw.astype(np.int8),
            channels=np.array(channels),
            sfreq=np.array(sf, dtype=np.float32),
            patient=np.array(patient),
            record=np.array(record),

            windows_applied=np.array(windows_applied, dtype=np.int8),
            win_sec=np.array(WIN_SEC, dtype=np.float32),
            stack_sec=np.array(STACK_SEC, dtype=np.float32),
            source_ndim=np.array(2, dtype=np.int8),
        )

        print(
            f"  SAVED (windowed if possible): {out_path.name} | "
            f"X: {X.shape} -> {Xw.shape} | y: {y.shape} -> {yw.shape} | "
            f"win_applied={windows_applied}"
        )
        return "saved"

    # -------- If X is already 3D -> just copy/save --------
    elif X.ndim == 3:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # keep X,y as-is (already windowed)
        np.savez_compressed(
            out_path,
            X=X.astype(np.float32),
            y=y.astype(np.int8),
            channels=np.array(channels),
            sfreq=np.array(sf, dtype=np.float32),
            patient=np.array(patient),
            record=np.array(record),

            windows_applied=np.array(1, dtype=np.int8),  # already windowed
            win_sec=np.array(WIN_SEC, dtype=np.float32),
            stack_sec=np.array(STACK_SEC, dtype=np.float32),
            source_ndim=np.array(3, dtype=np.int8),
        )

        print(f"  SAVED (already windowed copy): {out_path.name} | X.shape={X.shape}, y.shape={y.shape}")
        return "saved"

    # -------- Unexpected dims --------
    else:
        print(f"  SKIP (unexpected X.ndim={X.ndim}): {in_path.name}")
        return "skipped"


# =========================
# Main
# =========================
def main():
    if not IN_DIR.exists():
        raise FileNotFoundError(f"Input folder not found: {IN_DIR}")

    modes = sorted([p.name for p in IN_DIR.iterdir() if p.is_dir()])
    if not modes:
        raise RuntimeError(f"No modes found under: {IN_DIR}")

    total_files = 0
    saved = 0
    skipped = 0
    failed = 0

    print(f"Found {len(modes)} modes under: {IN_DIR}")

    for mode in modes:
        mode_in = IN_DIR / mode
        mode_out = OUT_DIR / mode

        print("\n" + "=" * 70)
        print(f"MODE: {mode}")
        print("=" * 70)

        patient_dirs = sorted([p for p in mode_in.iterdir() if p.is_dir()])
        for pdir in patient_dirs:
            patient = pdir.name
            npz_files = sorted(pdir.glob("*.npz"))
            if not npz_files:
                continue

            print(f"\nPatient: {patient} | files: {len(npz_files)}")

            for in_path in npz_files:
                total_files += 1
                out_path = mode_out / patient / in_path.name

                # If you want to overwrite always, remove this block.
                if out_path.exists():
                    print(f"  SKIP (output exists): {out_path.name}")
                    skipped += 1
                    continue

                try:
                    status = process_one_npz(in_path, out_path)
                    if status == "saved":
                        saved += 1
                    else:
                        skipped += 1
                except Exception as e:
                    failed += 1
                    print(f"  ERROR on {in_path}: {e}")

    print("\n" + "#" * 70)
    print("DONE")
    print(f"Total input files seen : {total_files}")
    print(f"Saved outputs          : {saved}")
    print(f"Skipped               : {skipped}")
    print(f"Failed                : {failed}")
    print(f"Output folder         : {OUT_DIR}")
    print("#" * 70)


if __name__ == "__main__":
    main()
