"""Generate SYNTHETIC EMG recordings so the pipeline can be tested before real data exists.

This is not real muscle data. Each gesture gets its own activation pattern per channel;
the signal is band-limited noise (roughly 20-450 Hz, like surface EMG) scaled by that
activation, plus sensor noise and per-repetition variation. Output has the same format
as python/record.py, so swapping in real recordings needs no code changes.
"""
import argparse
from pathlib import Path

import numpy as np

import config

# Rough activation level (0..1) per gesture for up to 4 channels:
# ch0 ~ forearm flexors, ch1 ~ extensors, ch2/ch3 extra sites if your board has them.
PATTERNS = {
    "rest":       [0.03, 0.03, 0.03, 0.03],
    "fist":       [0.80, 0.55, 0.50, 0.30],
    "open":       [0.25, 0.85, 0.20, 0.60],
    "wrist_flex": [0.90, 0.15, 0.60, 0.10],
    "wrist_ext":  [0.15, 0.95, 0.10, 0.70],
}


def bandlimited_noise(n, fs, rng, lo=20, hi=450):
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / fs)
    spec[(f < lo) | (f > hi)] = 0
    x = np.fft.irfft(spec, n)
    return x / x.std()


def make_rep(gesture, seconds, rng):
    n = int(seconds * config.FS)
    pattern = np.array(PATTERNS[gesture][:config.N_CHANNELS])
    pattern = pattern * rng.uniform(0.75, 1.25, size=pattern.shape)       # effort varies per rep
    ramp = np.clip(np.arange(n) / (0.3 * config.FS), 0, 1)                # 300 ms onset
    ramp = ramp * (1 + 0.15 * np.sin(2 * np.pi * rng.uniform(0.5, 2) * np.arange(n) / config.FS))
    out = np.empty((n, config.N_CHANNELS))
    for c in range(config.N_CHANNELS):
        emg = bandlimited_noise(n, config.FS, rng) * pattern[c] * ramp * 400  # up to ~400 counts
        noise = rng.normal(0, 4, n)                                          # sensor noise
        out[:, c] = 2048 + emg + noise                                       # 12-bit ADC, mid-rail
    return np.clip(np.round(out), 0, 4095).astype(np.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for g in config.GESTURES:
        for r in range(args.reps):
            x = make_rep(g, args.seconds, rng)
            header = ",".join(f"ch{c}" for c in range(config.N_CHANNELS))
            np.savetxt(out / f"{g}_rep{r}.csv", x, fmt="%d", delimiter=",", header=header, comments="")
    print(f"wrote {len(config.GESTURES) * args.reps} synthetic recordings to {out}/")


if __name__ == "__main__":
    main()
