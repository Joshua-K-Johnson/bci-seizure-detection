import numpy as np


def preprocess_raw(raw, l_freq=1.0, h_freq=60.0, notch_freq=60.0):
    """
    Apply bandpass + notch filtering to MNE Raw object.
    Note:
        CHB-MIT is usually from the US, so 60 Hz notch is more appropriate than 50 Hz.
    """
    raw = raw.copy()
    raw.filter(l_freq=l_freq, h_freq=h_freq, verbose=False)
    raw.notch_filter(freqs=[notch_freq], verbose=False)
    return raw


def raw_to_array(raw):
    """
    Convert MNE Raw to numpy array.
    Returns:
        data: shape (channels, time)
        sfreq: sampling frequency
        ch_names: list of channel names
    """
    data = raw.get_data()
    sfreq = raw.info["sfreq"]
    ch_names = raw.ch_names
    return data, sfreq, ch_names


def zscore_per_channel(data: np.ndarray):
    """
    data: (channels, time)
    """
    mean = data.mean(axis=1, keepdims=True)
    std = data.std(axis=1, keepdims=True) + 1e-8
    return (data - mean) / std


def segment_windows(data: np.ndarray, sfreq: float, window_sec: float = 10.0, step_sec: float = 10.0):
    """
    Segment continuous EEG into windows.

    Args:
        data: (channels, time)
    Returns:
        windows: list of arrays, each shape (channels, samples_per_window)
        starts_sec: list of window start times in seconds
    """
    win_len = int(window_sec * sfreq)
    step_len = int(step_sec * sfreq)

    windows = []
    starts_sec = []

    total_len = data.shape[1]

    for start in range(0, total_len - win_len + 1, step_len):
        end = start + win_len
        windows.append(data[:, start:end])
        starts_sec.append(start / sfreq)

    return windows, starts_sec

"""
The following section is for labelling

"""
def intervals_overlap(start1, end1, start2, end2):
    """
    Returns True if [start1, end1) overlaps [start2, end2)
    """
    return max(start1, start2) < min(end1, end2)


def label_windows(starts_sec, window_sec, seizure_intervals):
    """
    Label each window as seizure/non-seizure based on overlap.

    Args:
        starts_sec: list of window start times
        window_sec: length of each window in seconds
        seizure_intervals: list of (start_sec, end_sec)

    Returns:
        labels: list of int (0 or 1)
    """
    labels = []

    for ws in starts_sec:
        we = ws + window_sec
        label = 0

        for ss, se in seizure_intervals:
            if intervals_overlap(ws, we, ss, se):
                label = 1
                break

        labels.append(label)

    return labels