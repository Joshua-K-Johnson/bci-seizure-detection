from pathlib import Path
import re
import mne


def load_edf(edf_path: str):
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    return raw


def parse_summary_for_file(summary_path: str, edf_filename: str):
    """
    Parse seizure intervals for a specific EDF file from CHB-MIT summary text.

    Returns:
        seizure_intervals: list of (start_sec, end_sec)
    """
    with open(summary_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    # Split into blocks per file
    blocks = re.split(r"\n(?=File Name:)", text)

    seizure_intervals = []

    for block in blocks:
        if edf_filename not in block:
            continue

        # Example lines often look like:
        # Seizure Start Time: 2996 seconds
        # Seizure End Time: 3036 seconds
        starts = re.findall(r"Seizure Start Time:\s*(\d+)\s*seconds", block)
        ends = re.findall(r"Seizure End Time:\s*(\d+)\s*seconds", block)

        seizure_intervals = [(int(s), int(e)) for s, e in zip(starts, ends)]
        break

    return seizure_intervals


if __name__ == "__main__":
    edf_path = r"data/chbmit/chb01/chb01_03.edf"
    summary_path = r"data/chbmit/chb01/chb01-summary.txt"

    raw = load_edf(edf_path)
    print(raw)
    print("Channels:", raw.ch_names)
    print("Sampling rate:", raw.info["sfreq"])
    print("Duration (sec):", raw.n_times / raw.info["sfreq"])

    seizure_intervals = parse_summary_for_file(summary_path, "chb01_03.edf")
    print("Seizure intervals:", seizure_intervals)