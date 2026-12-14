"""Time-domain EMG features (Hudgins set). Mirrors firmware/emg_classifier/features.h exactly,
so the model sees the same numbers on the laptop and on the microcontroller.

Per channel, on a window with its mean removed:
  MAV  mean absolute value          - overall muscle activation
  RMS  root mean square             - signal power
  WL   waveform length              - complexity / frequency content
  ZC   zero crossings (thresholded) - rough frequency estimate
  SSC  slope sign changes (thresh.) - another frequency proxy
"""
import numpy as np

FEATURES = ["mav", "rms", "wl", "zc", "ssc"]
DEFAULT_THRESH = 10.0  # ADC counts; ignores tiny wiggles from noise


def window_features(w, thresh=DEFAULT_THRESH):
    """w: (n_samples, n_channels) raw ADC counts -> (n_channels * 5,) float32."""
    w = w.astype(np.float32)
    w = w - w.mean(axis=0, dtype=np.float32)
    out = []
    for c in range(w.shape[1]):
        x = w[:, c]
        d = np.diff(x)
        mav = np.mean(np.abs(x), dtype=np.float32)
        rms = np.sqrt(np.mean(x * x, dtype=np.float32))
        wl = np.sum(np.abs(d), dtype=np.float32)
        zc = np.sum((x[:-1] * x[1:] < 0) & (np.abs(d) >= thresh))
        ssc = np.sum((d[:-1] * d[1:] < 0) & ((np.abs(d[:-1]) >= thresh) | (np.abs(d[1:]) >= thresh)))
        out += [mav, rms, wl, zc, ssc]
    return np.array(out, dtype=np.float32)


def sliding_windows(x, win, step):
    """Yield (start, window) over a (n_samples, n_channels) array."""
    for s in range(0, len(x) - win + 1, step):
        yield s, x[s:s + win]


def feature_names(n_channels):
    return [f"ch{c}_{f}" for c in range(n_channels) for f in FEATURES]
