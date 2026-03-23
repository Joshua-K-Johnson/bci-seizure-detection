from utils.chbmit_loader import load_edf
from utils.preprocessing import preprocess_raw, raw_to_array, zscore_per_channel, segment_windows

edf_path = r"data/chbmit/chb01/chb01_03.edf"   # change this

raw = load_edf(edf_path)
print("Original raw loaded.")
print("Sampling rate:", raw.info["sfreq"])
print("Num channels:", len(raw.ch_names))

raw = preprocess_raw(raw, l_freq=1.0, h_freq=60.0, notch_freq=60.0)
data, sfreq, ch_names = raw_to_array(raw)
data = zscore_per_channel(data)

windows, starts_sec = segment_windows(data, sfreq, window_sec=10.0, step_sec=10.0)

print("Array shape:", data.shape)
print("Number of windows:", len(windows))
print("One window shape:", windows[0].shape if len(windows) > 0 else None)
print("First 5 start times:", starts_sec[:5])
print("First 5 channel names:", ch_names[:5])