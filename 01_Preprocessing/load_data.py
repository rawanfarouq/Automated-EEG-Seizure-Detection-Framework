import os
import re
from pathlib import Path


import mne
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np  # NEW

# Base directory = project root (one level above src)
BASE_DIR = Path(os.environ.get("EEG_DATA_ROOT", Path(__file__).resolve().parent.parent)).expanduser().resolve()

DATA_PATH = BASE_DIR / "data_raw"
OUTPUT_METADATA = BASE_DIR / "metadata" / "records_metadata.csv"

# ---- CONFIG FOR PLOTTING ----
PATIENT_TO_PLOT = "chb01"       # change if you want another patient
CHANNEL_TO_PLOT = None          # e.g. "FP1-F7"; if None → auto-pick seizure channel
NUM_CONTROL_RECORDS = 3         # how many other hours to compare
DUPLICATE_PLOT_DURATION_SEC = 20  # how many seconds to show for duplicate channels


def parse_summary_file(summary_path):
    """
    Parse the CHB-MIT summary file to extract seizure intervals.
    Supports lines like:
      - "Seizure Start Time: 1724 seconds"
      - "Seizure 1 Start Time: 1724 seconds"
    Returns dict: { "chb06_01.edf": [(start, end), ...], ... }
    """
    seizure_dict = {}
    current_record = None
    current_start = None

    # robust open (some files can have weird encoding)
    with open(summary_path, "r", encoding="latin-1", errors="ignore") as f:
        for line in f:
            line = line.strip()

            # File name
            m_file = re.search(r"File Name:\s*(\S+\.edf)", line)
            if m_file:
                current_record = m_file.group(1)
                seizure_dict.setdefault(current_record, [])
                current_start = None
                continue

            # Seizure start (works with or without seizure number)
            m_start = re.search(r"Seizure\s*(?:\d+\s*)?Start Time:\s*(\d+)", line)
            if m_start:
                current_start = int(m_start.group(1))
                continue

            # Seizure end (works with or without seizure number)
            m_end = re.search(r"Seizure\s*(?:\d+\s*)?End Time:\s*(\d+)", line)
            if m_end and current_record is not None and current_start is not None:
                end = int(m_end.group(1))
                seizure_dict[current_record].append((current_start, end))
                current_start = None

    return seizure_dict


def parse_seizures_file(seizure_file_path):
    """
    Parse .edf.seizures file (robust to encoding issues).
    Returns list of (start_sec, end_sec).
    """
    intervals = []

    with open(seizure_file_path, "r", encoding="latin-1", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                try:
                    start, end = map(float, parts)
                    intervals.append((int(start), int(end)))
                except ValueError:
                    continue

    return intervals




def load_all_patients(data_path=DATA_PATH):
    """
    Loads metadata for all patients and EDF files.
    Returns a pandas DataFrame describing all recordings.
    """

    rows = []

    for patient_folder in sorted(os.listdir(data_path)):
        patient_path = os.path.join(data_path, patient_folder)

        if not os.path.isdir(patient_path):
            continue

        print(f"Processing {patient_folder}...")

        # Path to summary file
        summary_path = os.path.join(patient_path, f"{patient_folder}-summary.txt")

        if not os.path.exists(summary_path):
            print(f"No summary file for {patient_folder}, skipping.")
            continue

        # Parse seizures for this patient
        seizure_dict = parse_summary_file(summary_path)

        # Loop over EDF files
        for file in sorted(os.listdir(patient_path)):
            if not file.endswith(".edf"):
                continue

            edf_path = os.path.join(patient_path, file)

            # Load raw briefly to get duration
            try:
                raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
                duration = raw.times[-1]  # seconds
            except Exception as e:
                print(f"Error reading {edf_path}: {e}")
                continue

            # 1️⃣ Try summary file first
            seizures = seizure_dict.get(file, [])

            # 2️⃣ If none found, try .edf.seizures
            if not seizures:
                seizure_file = edf_path + ".seizures"
                if os.path.exists(seizure_file):
                    seizures = parse_seizures_file(seizure_file)


            rows.append({
                "patient": patient_folder,
                "record": file,
                "path": edf_path,
                "duration_sec": duration,
                "num_seizures": len(seizures),
                "seizure_intervals": seizures,
            })

    df = pd.DataFrame(rows)
    return df


def plot_seizure_vs_other_hours(df, patient_id=PATIENT_TO_PLOT,
                                channel_name=CHANNEL_TO_PLOT,
                                num_controls=NUM_CONTROL_RECORDS):
    """
    For a given patient:
    - Find the first record that has a seizure.
    - Take the first seizure interval [start, end].
    - Automatically detect the 'most active' channel during that seizure
      (highest std) if channel_name is None.
    - Plot this interval from that record (ictal) and the same time interval
      from other records of the same patient side-by-side.
    """

    # Filter for this patient
    df_p = df[df["patient"] == patient_id]

    if df_p.empty:
        print(f"No records found for patient {patient_id}")
        return

    # Get the first record with at least one seizure
    df_seiz = df_p[df_p["num_seizures"] > 0]
    if df_seiz.empty:
        print(f"No seizure records found for patient {patient_id}")
        return

    ictal_row = df_seiz.iloc[0]
    ictal_path = ictal_row["path"]
    ictal_record = ictal_row["record"]
    seizure_intervals = ictal_row["seizure_intervals"]

    if not seizure_intervals:
        print(f"No seizure intervals stored for {ictal_record}")
        return

    # Take the first seizure interval
    start_sec, end_sec = seizure_intervals[0]
    print(f"Plotting seizure from {ictal_record}: {start_sec}–{end_sec} sec")

    # Load ictal recording fully (for plotting)
    raw_ictal = mne.io.read_raw_edf(ictal_path, preload=True, verbose=False)
    sfreq = raw_ictal.info["sfreq"]

    # Time → sample indices
    start_samp = int(start_sec * sfreq)
    end_samp = int(end_sec * sfreq)

    # --- AUTO-DETECT CHANNEL WITH STRONGEST SEIZURE ACTIVITY ---
    if channel_name is None:
        # Extract all channels in the seizure interval
        data_all, _times = raw_ictal[:, start_samp:end_samp]   # shape (n_channels, n_times)
        # Compute std per channel
        std_per_channel = data_all.std(axis=1)
        best_idx = std_per_channel.argmax()
        channel_name = raw_ictal.ch_names[best_idx]
        ch_idx = best_idx
        print(f"Auto-selected seizure channel: {channel_name}")
    else:
        # Use user-specified channel if valid, else fallback
        if channel_name in raw_ictal.ch_names:
            ch_idx = raw_ictal.ch_names.index(channel_name)
        else:
            print(f"Requested channel {channel_name} not found. Using first channel instead.")
            ch_idx = 0
            channel_name = raw_ictal.ch_names[0]

    # Extract ictal data segment for the chosen channel
    ictal_data, ictal_times = raw_ictal[ch_idx, start_samp:end_samp]
    ictal_data = ictal_data[0]  # shape (n_times,)
    ictal_times = ictal_times - ictal_times[0]  # make it start at 0

    # Now pick other "control" records from same patient
    df_controls = df_p[df_p["record"] != ictal_record]

    control_segments = []
    control_labels = []

    for _, row in df_controls.iterrows():
        if len(control_segments) >= num_controls:
            break

        # We only use records that are long enough
        if row["duration_sec"] < end_sec:
            continue

        try:
            raw_ctrl = mne.io.read_raw_edf(row["path"], preload=True, verbose=False)
        except Exception as e:
            print(f"Error reading {row['path']}: {e}")
            continue

        if channel_name not in raw_ctrl.ch_names:
            # Skip if this channel doesn't exist in this file
            continue

        ch_idx_ctrl = raw_ctrl.ch_names.index(channel_name)
        ctrl_data, ctrl_times = raw_ctrl[ch_idx_ctrl, start_samp:end_samp]
        ctrl_data = ctrl_data[0]
        ctrl_times = ctrl_times - ctrl_times[0]

        control_segments.append((ctrl_times, ctrl_data))
        control_labels.append(row["record"])

    if not control_segments:
        print("No suitable control records found to compare.")
        return

    # ---- PLOTTING ----
    total_plots = 1 + len(control_segments)
    fig, axes = plt.subplots(1, total_plots, figsize=(4 * total_plots, 4), sharey=True)

    if total_plots == 1:
        axes = [axes]  # make iterable

    # Plot ictal
    axes[0].plot(ictal_times, ictal_data * 1e6)  # convert to µV (MNE is in Volts)
    axes[0].set_title(f"{ictal_record}\nSEIZURE\n{start_sec}-{end_sec}s\nChannel: {channel_name}")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Amplitude (µV)")

    # Plot controls
    for ax, (times, data), label in zip(axes[1:], control_segments, control_labels):
        ax.plot(times, data * 1e6)
        ax.set_title(f"{label}\nNO SEIZURE (same interval)\nChannel: {channel_name}")
        ax.set_xlabel("Time (s)")

    fig.suptitle(
        f"Patient {patient_id} – Auto-detected seizure channel: {channel_name}\n"
        f"Seizure vs same interval in other hours",
        y=1.08,
    )
    plt.tight_layout()
    plt.show()


def find_duplicate_channels(raw):
    """
    Find channels that are duplicates based on their base name
    (e.g. 'T8-P8', 'T8-P8-0', 'T8-P8-1' → base 'T8-P8').
    Returns a dict: {base_name: [indices]} only for base_names with >1 channels.
    """
    base_to_indices = {}

    for idx, ch_name in enumerate(raw.ch_names):
        # Strip trailing "-digit" (e.g. "-0", "-1")
        base_name = re.sub(r"-\d+$", "", ch_name)
        base_to_indices.setdefault(base_name, []).append(idx)

    # Keep only true duplicates
    dup_dict = {b: idxs for b, idxs in base_to_indices.items() if len(idxs) > 1}
    return dup_dict


def print_duplicate_channel_stats(raw, base_name, idx_list, duration_sec, record_name):
    """
    For a group of duplicate channels (same base name), print numeric details:
    - channel index, channel name
    - mean, std, min, max, peak-to-peak, power
    - pairwise correlations between channels
    """
    sfreq = raw.info["sfreq"]
    n_samples = raw.n_times
    max_samples = int(min(duration_sec * sfreq, n_samples))

    # Collect data for all duplicates
    data_matrix = []  # shape (n_channels_dup, n_times)
    channel_names = []

    for ch_idx in idx_list:
        ch_name = raw.ch_names[ch_idx]
        data, times = raw[ch_idx, :max_samples]
        data = data[0]  # (n_times,)
        data_matrix.append(data)
        channel_names.append(ch_name)

    data_matrix = np.array(data_matrix)  # (n_dup, n_times)
    times = times - times[0]

    print("\n============================================")
    print(f"Record: {record_name}")
    print(f"Duplicate base channel: {base_name}")
    print(f"Segment: first {duration_sec} seconds "
          f"({max_samples} samples at {sfreq:.1f} Hz)")
    print("Number of duplicate channels:", len(idx_list))
    print("--------------------------------------------")

    # Per-channel stats
    for i, ch_name in enumerate(channel_names):
        sig = data_matrix[i]
        mean_uv = np.mean(sig) * 1e6
        std_uv = np.std(sig) * 1e6
        min_uv = np.min(sig) * 1e6
        max_uv = np.max(sig) * 1e6
        ptp_uv = (max_uv - min_uv)
        power = np.mean(sig ** 2)

        print(f"Channel {i+1}: index={idx_list[i]}, name={ch_name}")
        print(f"  Mean      : {mean_uv:.3f} µV")
        print(f"  Std       : {std_uv:.3f} µV")
        print(f"  Min / Max : {min_uv:.3f} / {max_uv:.3f} µV")
        print(f"  Peak-to-Peak : {ptp_uv:.3f} µV")
        print(f"  Power (mean(x^2)) : {power:.3e}")
        print("  ---------")

    # Pairwise correlation
    if len(idx_list) > 1:
        corr = np.corrcoef(data_matrix)
        print("Pairwise correlation matrix (rows/cols = duplicate channels in same order):")
        # Small formatting
        with np.printoptions(precision=3, suppress=True):
            print(corr)
    else:
        print("Only one channel in this duplicate group (no correlation matrix).")

    print("============================================\n")


def plot_duplicate_channels_for_patient(df, patient_id=PATIENT_TO_PLOT,
                                        duration_sec=DUPLICATE_PLOT_DURATION_SEC):
    """
    For a given patient:
    - Go through all records.
    - If any record has duplicate channels (same base label),
      1) PRINT numeric details (stats + correlation) for those channels
      2) plot these duplicate channels side-by-side for a short time segment
         in a separate figure (NOT mixed with seizure plotting).
    """
    df_p = df[df["patient"] == patient_id]

    if df_p.empty:
        print(f"No records found for patient {patient_id}")
        return

    print(f"\n--- Searching for duplicate channels for patient {patient_id} ---")

    for _, row in df_p.iterrows():
        edf_path = row["path"]
        record_name = row["record"]

        try:
            raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
        except Exception as e:
            print(f"Error reading {edf_path}: {e}")
            continue

        dup_dict = find_duplicate_channels(raw)

        if not dup_dict:
            continue  # no duplicates here

        sfreq = raw.info["sfreq"]
        n_samples = raw.n_times
        max_samples = int(min(duration_sec * sfreq, n_samples))

        print(f"\nRecord {record_name} has duplicate channels: {list(dup_dict.keys())}")

        # For each group of duplicates (e.g. all 'T8-P8*' channels)
        for base_name, idx_list in dup_dict.items():
            # 1) PRINT STATS
            print_duplicate_channel_stats(raw, base_name, idx_list, duration_sec, record_name)

            # 2) PLOT (if you ever want to visually check; you can comment out this block if not needed)
            fig, axes = plt.subplots(
                1, len(idx_list), figsize=(4 * len(idx_list), 3), sharey=True
            )

            if len(idx_list) == 1:
                axes = [axes]

            for ax, ch_idx in zip(axes, idx_list):
                ch_name = raw.ch_names[ch_idx]
                data, times = raw[ch_idx, :max_samples]
                data = data[0]
                times = times - times[0]

                ax.plot(times, data * 1e6)  # to µV
                ax.set_title(f"{record_name}\n{ch_name}")
                ax.set_xlabel("Time (s)")
                ax.set_ylabel("Amplitude (µV)")

            fig.suptitle(
                f"Patient {patient_id} – Record {record_name}\nDuplicate base channel: {base_name}",
                y=1.05,
            )
            plt.tight_layout()
            plt.show()


def summarize_dataset(df):
    # Per patient
    summary = df.groupby("patient").agg(
        n_records=("record", "count"),
        n_seizure_records=("num_seizures", lambda x: (x > 0).sum()),
        total_duration_h=("duration_sec", lambda x: x.sum() / 3600.0),
    )
    print("\n=== Per-patient summary ===")
    print(summary)

    # Overall seizure vs non-seizure records
    print("\nTotal records:", len(df))
    print("Records with seizures:", (df["num_seizures"] > 0).sum())
    print("Records without seizures:", (df["num_seizures"] == 0).sum())   


def inspect_channels_per_patient(df, patient_id="chb01"):
    df_p = df[df["patient"] == patient_id]
    printed = False
    for _, row in df_p.iterrows():
        raw = mne.io.read_raw_edf(row["path"], preload=False, verbose=False)
        print(f"\nPatient {patient_id}, record {row['record']} channels:")
        print(raw.ch_names)
        printed = True
        break  # just first record
    if not printed:
        print("No records for", patient_id)
    

def check_sampling_rates(df):
    rates = {}
    for _, row in df.iterrows():
        raw = mne.io.read_raw_edf(row["path"], preload=False, verbose=False)
        sf = raw.info["sfreq"]
        rates.setdefault(sf, 0)
        rates[sf] += 1
    print("\nSampling rate distribution (Hz → #records):")
    print(rates)

def view_any_segment(path, ch_name, start_sec, end_sec):
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)
    if ch_name not in raw.ch_names:
        print("Channel not found:", ch_name)
        return

    sf = raw.info["sfreq"]
    s0 = int(start_sec * sf)
    s1 = int(end_sec * sf)

    data, times = raw[raw.ch_names.index(ch_name), s0:s1]
    data = data[0]
    times = times - times[0]

    plt.figure(figsize=(8, 3))
    plt.plot(times, data * 1e6)
    plt.title(f"{os.path.basename(path)}\n{ch_name}: {start_sec}-{end_sec}s")
    plt.xlabel("Time (s)")
    plt.ylabel("Amplitude (µV)")
    plt.tight_layout()
    plt.show()




if __name__ == "__main__":
    # Load metadata
    df = load_all_patients(str(DATA_PATH))

    # Make sure metadata folder exists
    output_dir = OUTPUT_METADATA.parent
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV
    df.to_csv(OUTPUT_METADATA, index=False)
    print(f"\nMetadata saved to {OUTPUT_METADATA}")
    print(df.head())

    # Plot seizure vs same interval in other hours for one patient
    plot_seizure_vs_other_hours(df)

    # Print & plot duplicate channels (separate from seizure)
    #plot_duplicate_channels_for_patient(df)

    summarize_dataset(df)

    #inspect_channels_per_patient(df, patient_id="chb01")

    check_sampling_rates(df)

    # Example: view_any_segment(str(DATA_PATH / "chb01" / "chb01_04.edf"), "FP1-F7", 3000, 3020)