// features.h: EMG feature extraction + MLP inference in plain C (no heap, no libraries).
// Must match python/features.py; tests/test_host.c checks that on a laptop.
#pragma once
#include <math.h>
#include <stdint.h>
#include "model.h"

#define FEAT_THRESH 10.0f   // same as features.DEFAULT_THRESH

// w: WIN samples, interleaved by channel (w[i*N_CHANNELS + c]). out: N_FEAT floats.
static void emg_features(const int16_t *w, float *out) {
    for (int c = 0; c < N_CHANNELS; c++) {
        float mean = 0;
        for (int i = 0; i < WIN; i++) mean += w[i * N_CHANNELS + c];
        mean /= WIN;

        float mav = 0, sq = 0, wl = 0, prev = 0, prev_d = 0;
        int zc = 0, ssc = 0;
        for (int i = 0; i < WIN; i++) {
            float x = w[i * N_CHANNELS + c] - mean;
            mav += fabsf(x);
            sq += x * x;
            if (i > 0) {
                float d = x - prev;
                wl += fabsf(d);
                if (prev * x < 0 && fabsf(d) >= FEAT_THRESH) zc++;
                if (i > 1 && prev_d * d < 0 && (fabsf(prev_d) >= FEAT_THRESH || fabsf(d) >= FEAT_THRESH)) ssc++;
                prev_d = d;
            }
            prev = x;
        }
        float *o = &out[c * 5];
        o[0] = mav / WIN;
        o[1] = sqrtf(sq / WIN);
        o[2] = wl;
        o[3] = (float)zc;
        o[4] = (float)ssc;
    }
}

// Standardize, then 1-hidden-layer MLP. Returns the class index; scores optional.
static int emg_classify(const float *feat, float *scores) {
    float z[N_FEAT], h[N_HIDDEN], s[N_CLASSES];
    for (int i = 0; i < N_FEAT; i++) z[i] = (feat[i] - FEAT_MEAN[i]) / FEAT_SCALE[i];
    for (int j = 0; j < N_HIDDEN; j++) {
        float a = MLP_B1[j];
        for (int i = 0; i < N_FEAT; i++) a += MLP_W1[j * N_FEAT + i] * z[i];
        h[j] = a > 0 ? a : 0;
    }
    int best = 0;
    for (int k = 0; k < N_CLASSES; k++) {
        float a = MLP_B2[k];
        for (int j = 0; j < N_HIDDEN; j++) a += MLP_W2[k * N_HIDDEN + j] * h[j];
        s[k] = a;
        if (scores) scores[k] = a;
        if (a > s[best]) best = k;
    }
    return best;
}
