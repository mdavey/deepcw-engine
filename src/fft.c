#include "fft.h"
#include "util.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

int dc_fft_init(DcFft *fft, int n, char *err, size_t err_len) {
    memset(fft, 0, sizeof(*fft));
    if (n < 2 || (n & (n - 1)) != 0) {
        dc_set_error(err, err_len, "FFT length must be a power of two");
        return -1;
    }
    fft->n = n;
    fft->rev = (int *)dc_malloc((size_t)n * sizeof(int), err, err_len);
    fft->cos_table = (double *)dc_malloc((size_t)n * sizeof(double), err, err_len);
    fft->sin_table = (double *)dc_malloc((size_t)n * sizeof(double), err, err_len);
    if (fft->rev == NULL || fft->cos_table == NULL || fft->sin_table == NULL) {
        dc_fft_free(fft);
        return -1;
    }
    int bits = 0;
    while ((1 << bits) < n) {
        bits++;
    }
    for (int i = 0; i < n; i++) {
        int x = i;
        int r = 0;
        for (int b = 0; b < bits; b++) {
            r = (r << 1) | (x & 1);
            x >>= 1;
        }
        fft->rev[i] = r;
    }
    for (int i = 0; i < n; i++) {
        double angle = 2.0 * M_PI * (double)i / (double)n;
        fft->cos_table[i] = cos(angle);
        fft->sin_table[i] = sin(angle);
    }
    return 0;
}

void dc_fft_free(DcFft *fft) {
    free(fft->rev);
    free(fft->cos_table);
    free(fft->sin_table);
    memset(fft, 0, sizeof(*fft));
}

void dc_fft_forward(const DcFft *fft, double *re, double *im) {
    int n = fft->n;
    for (int i = 0; i < n; i++) {
        int j = fft->rev[i];
        if (j > i) {
            double tr = re[i];
            double ti = im[i];
            re[i] = re[j];
            im[i] = im[j];
            re[j] = tr;
            im[j] = ti;
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        int half = len >> 1;
        int step = n / len;
        for (int i = 0; i < n; i += len) {
            for (int j = 0; j < half; j++) {
                int k = j * step;
                double wr = fft->cos_table[k];
                double wi = -fft->sin_table[k];
                int a = i + j;
                int b = a + half;
                double vr = re[b] * wr - im[b] * wi;
                double vi = re[b] * wi + im[b] * wr;
                double ur = re[a];
                double ui = im[a];
                re[a] = ur + vr;
                im[a] = ui + vi;
                re[b] = ur - vr;
                im[b] = ui - vi;
            }
        }
    }
}
