// emg_classifier.ino: real-time EMG gesture recognition on the microcontroller.
//
// MODE_STREAM   prints raw samples "ch0,ch1" at FS_HZ for python/record.py
// MODE_CLASSIFY every STEP samples, classifies the last WIN samples and prints the gesture
//
// Written for an ESP32 (12-bit ADC, hardware FPU). On another board, change EMG_PINS and
// the ADC setup. Sampling uses a hardware timer so the rate stays exact.
#include "features.h"

#define MODE_CLASSIFY        // or MODE_STREAM

static const int EMG_PINS[N_CHANNELS] = {34, 35};   // TODO: your EMG board's analog outputs
static const int VOTE = 5;                          // majority vote over the last 5 predictions

static int16_t ring[WIN * N_CHANNELS];
static volatile uint32_t write_idx = 0;    // total samples taken (never wraps in practice)
static volatile bool sample_due = false;
static hw_timer_t *timer = nullptr;

void IRAM_ATTR on_timer() { sample_due = true; }

void setup() {
  Serial.begin(921600);
  analogReadResolution(12);
  timer = timerBegin(1000000);                       // 1 MHz tick (ESP32 Arduino core 3.x)
  timerAttachInterrupt(timer, &on_timer);
  timerAlarm(timer, 1000000 / FS_HZ, true, 0);
}

void loop() {
  if (!sample_due) return;
  sample_due = false;

  uint32_t slot = write_idx % WIN;
  for (int c = 0; c < N_CHANNELS; c++) ring[slot * N_CHANNELS + c] = analogRead(EMG_PINS[c]);
  write_idx++;

#ifdef MODE_STREAM
  for (int c = 0; c < N_CHANNELS; c++) {
    Serial.print(ring[slot * N_CHANNELS + c]);
    Serial.print(c < N_CHANNELS - 1 ? ',' : '\n');
  }
#else
  if (write_idx < WIN || write_idx % STEP != 0) return;

  // Unroll the ring buffer into time order, oldest first
  static int16_t win[WIN * N_CHANNELS];
  for (int i = 0; i < WIN; i++) {
    uint32_t s = (write_idx + i) % WIN;
    for (int c = 0; c < N_CHANNELS; c++) win[i * N_CHANNELS + c] = ring[s * N_CHANNELS + c];
  }

  uint32_t t0 = micros();
  float feat[N_FEAT];
  emg_features(win, feat);
  int k = emg_classify(feat, nullptr);
  uint32_t dt = micros() - t0;

  // Majority vote smooths out single-window flickers
  static int history[VOTE];
  static int h = 0;
  history[h++ % VOTE] = k;
  int counts[N_CLASSES] = {0}, best = 0;
  for (int i = 0; i < VOTE; i++) counts[history[i]]++;
  for (int i = 1; i < N_CLASSES; i++) if (counts[i] > counts[best]) best = i;

  Serial.printf("%s  (raw %s, %lu us)\n", GESTURE_NAMES[best], GESTURE_NAMES[k], (unsigned long)dt);
#endif
}
