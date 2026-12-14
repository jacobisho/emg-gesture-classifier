# EMG Gesture Classifier

Reads muscle signals from forearm electrodes on my own EMG board, extracts features on the microcontroller, and runs a small neural network **on the MCU itself** to recognize hand gestures in real time. No laptop is needed once it's trained.

> **Status:** the pipeline runs end to end, the firmware compiles for ESP32, and the C feature code matches Python to within 1e-6.
> The numbers below come from **synthetic** test signals until I record real sessions. TODO: replace them with real data.

<!-- TODO: GIF of the board + serial output switching between gestures -->

## How it works

```mermaid
flowchart LR
    E["Electrodes\n(forearm)"] --> B["My EMG board\namplify + filter"]
    B --> ADC["ESP32 ADC\n1 kHz × N channels\n(hardware timer)"]
    ADC --> R["Ring buffer\n200 ms window"]
    R -->|every 50 ms| F["Features per channel\nMAV · RMS · WL · ZC · SSC"]
    F --> N["Standardize →\nMLP 10→16→5"]
    N --> V["Majority vote\n(last 5)"] --> OUT["Gesture over serial"]

    ADC -. MODE_STREAM .-> REC["record.py\nlabeled CSVs"] --> T["train.py\nGroupKFold eval"] -->|model.h| N
```

| | |
|---|---|
| Gestures | rest, fist, open, wrist flex, wrist extend |
| Window / update | 200 ms window, new prediction every 50 ms |
| Model | 10 features → 16 ReLU → 5 classes, ~300 floats (~1.2 KB) |
| Firmware size | 298 KB flash (22%), 24 KB RAM (7%) on ESP32 |

## Results

| Evaluation | Synthetic | Real (TODO) |
|---|---:|---:|
| Random window split (leaky, don't trust it) | 100.0% | |
| Held-out repetitions (GroupKFold) | 99.1% | |
| Train on session 1, test on session 2 | 96.7% | |
| On-device inference time | — | _µs, printed by firmware_ |

**Why three numbers.** Windows overlap by 75%, so neighbouring windows are near-duplicates. A random split puts near-copies of test windows in the training set and inflates accuracy. Holding out whole repetitions is honest. Testing on a different session, after re-seating the electrodes, is the closest to real use.

## Run it

```bash
pip install -r python/requirements.txt

# 1. Try the pipeline on synthetic data
python python/synth_data.py
python python/train.py data/synthetic

# 2. Real data: flash firmware with MODE_STREAM, then record
python python/record.py --port /dev/cu.usbserial-XXXX --reps 8
python python/train.py data/<session> --test data/<other session>

# 3. Check the C port matches Python, then flash with MODE_CLASSIFY
cd tests && cc -O2 -I../firmware/emg_classifier -o test_host test_host.c -lm && ./test_host
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/emg_classifier
```

Set your channel count, sample rate and gestures in `python/config.py`, and your analog pins in `EMG_PINS` in the sketch.

## Layout

```
python/config.py        sample rate, window, channels, gesture list
python/features.py      MAV / RMS / WL / ZC / SSC (reference)
python/record.py        labeled recording over serial
python/train.py         windowing, honest evaluation, export to model.h
python/synth_data.py    synthetic EMG for testing the pipeline
firmware/emg_classifier sketch + features.h (C port) + model.h (generated)
tests/test_host.c       runs the firmware C code on a laptop and diffs it against Python
hardware/               TODO: board schematic, photos
```

## What I learned

<!-- Your words. Prompts: -->
- _Board design: gain, filtering and electrode placement, and what the raw signal looked like the first time_
- _Why classic time-domain features + a tiny MLP instead of a CNN on raw samples, for an MCU_
- _How the leaky window split fooled me (or would have)_
- _Session-to-session drift, and what helped (more reps? normalization? re-calibrating at startup?)_
