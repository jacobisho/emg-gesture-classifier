"""Settings shared by recording, training and the firmware export. Change these to match your board."""
FS = 1000            # sample rate, Hz (per channel)
N_CHANNELS = 2       # EMG channels on your board
WIN_MS = 200         # classification window
STEP_MS = 50         # a new prediction every STEP_MS
GESTURES = ["rest", "fist", "open", "wrist_flex", "wrist_ext"]

WIN = FS * WIN_MS // 1000
STEP = FS * STEP_MS // 1000
