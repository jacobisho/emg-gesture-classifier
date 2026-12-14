// test_host.c: runs the firmware's C feature extraction + classifier on a laptop and
// checks them against Python (tests/vectors.txt, written by python/train.py).
// Build + run:  cc -O2 -I../firmware/emg_classifier -o test_host test_host.c -lm && ./test_host
#include <stdio.h>
#include "features.h"

int main(void) {
    FILE *f = fopen("vectors.txt", "r");
    if (!f) { perror("vectors.txt"); return 1; }
    int n, fails = 0;
    double worst = 0;
    if (fscanf(f, "%d", &n) != 1) return 1;
    for (int t = 0; t < n; t++) {
        int16_t w[WIN * N_CHANNELS];
        float expect[N_FEAT], got[N_FEAT];
        int v, expect_class;
        for (int i = 0; i < WIN * N_CHANNELS; i++) { fscanf(f, "%d", &v); w[i] = (int16_t)v; }
        for (int i = 0; i < N_FEAT; i++) fscanf(f, "%f", &expect[i]);
        fscanf(f, "%d", &expect_class);

        emg_features(w, got);
        for (int i = 0; i < N_FEAT; i++) {
            double err = fabs(got[i] - expect[i]) / (fabs(expect[i]) + 1e-3);
            if (err > worst) worst = err;
            if (err > 1e-4) { printf("window %d feature %d: C %g vs Python %g\n", t, i, got[i], expect[i]); fails++; }
        }
        int k = emg_classify(got, NULL);
        if (k != expect_class) { printf("window %d: C class %d vs Python %d\n", t, k, expect_class); fails++; }
    }
    printf("%d windows, worst relative feature error %.2e, %d failures\n", n, worst, fails);
    return fails != 0;
}
