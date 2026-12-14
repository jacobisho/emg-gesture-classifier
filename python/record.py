"""Record labeled EMG from the board over USB serial.

Flash the firmware with MODE_STREAM, then:
    python python/record.py --port /dev/cu.usbserial-XXXX --reps 8 --seconds 3

For each gesture and repetition it asks you to hold the gesture, records, and saves
data/<session>/<gesture>_rep<k>.csv in the same format as synth_data.py.
Tips: relax between reps, and re-seat the electrodes between sessions. Testing on a
different session than you trained on is the honest number.
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import serial  # pip install pyserial

import config


def read_samples(ser, seconds):
    rows, t_end = [], time.time() + seconds
    ser.reset_input_buffer()
    while time.time() < t_end:
        line = ser.readline().decode(errors="ignore").strip()
        parts = line.split(",")
        if len(parts) == config.N_CHANNELS and all(p.isdigit() for p in parts):
            rows.append(parts)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", required=True)
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--session", default=datetime.now().strftime("%Y%m%d_%H%M"))
    args = ap.parse_args()

    out = Path("data") / args.session
    out.mkdir(parents=True, exist_ok=True)
    with serial.Serial(args.port, args.baud, timeout=1) as ser:
        time.sleep(2)  # board resets when the port opens
        for r in range(args.reps):
            for g in config.GESTURES:
                input(f"[rep {r + 1}/{args.reps}] Get ready: {g.upper()}, then press Enter...")
                print("  recording...", end="", flush=True)
                rows = read_samples(ser, args.seconds)
                rate = len(rows) / args.seconds
                path = out / f"{g}_rep{r}.csv"
                with open(path, "w") as f:
                    f.write(",".join(f"ch{c}" for c in range(config.N_CHANNELS)) + "\n")
                    f.writelines(",".join(row) + "\n" for row in rows)
                warn = "  <-- check FS/baud" if abs(rate - config.FS) > 0.05 * config.FS else ""
                print(f" {len(rows)} samples ({rate:.0f} Hz) -> {path}{warn}")


if __name__ == "__main__":
    main()
