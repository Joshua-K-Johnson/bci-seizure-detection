from utils.chbmit_loader import load_edf, parse_summary_for_file
from utils.preprocessing import (
    preprocess_raw,
    raw_to_array,
    zscore_per_channel,
    segment_windows,
    label_windows,
)

edf_path = r"data/chbmit/chb01/chb01_03.edf"
summary_path = r"data/chbmit/chb01/chb01-summary.txt"
edf_filename = "chb01_03.edf"

# 1. Load and preprocess
raw = load_edf(edf_path)
raw = preprocess_raw(raw, l_freq=1.0, h_freq=60.0, notch_freq=60.0)

data, sfreq, ch_names = raw_to_array(raw)
data = zscore_per_channel(data)

# 2. Segment into 10-second windows
window_sec = 10.0
windows, starts_sec = segment_windows(data, sfreq, window_sec=window_sec, step_sec=10.0)

# 3. Parse seizure intervals
seizure_intervals = parse_summary_for_file(summary_path, edf_filename)

# 4. Label windows
labels = label_windows(starts_sec, window_sec, seizure_intervals)

print("Sampling rate:", sfreq)
print("Num channels:", len(ch_names))
print("Num windows:", len(windows))
print("Seizure intervals:", seizure_intervals)
print("Num seizure windows:", sum(labels))
print("Num non-seizure windows:", len(labels) - sum(labels))

# show first 20 labels with start times
for i in range(min(20, len(labels))):
    print(f"Window {i:03d} | start={starts_sec[i]:6.1f}s | label={labels[i]}")