#include "spectrogram.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    if (fa < fb) return -1;
    if (fa > fb) return 1;
    return 0;
}

int dc_spectrogram_init(DcSpectrogram *s, const DcMetadata *meta,
                        char *err, size_t err_len) {
    memset(s, 0, sizeof(*s));
    s->fft_length = meta->fft_length;
    s->hop_length = meta->hop_length;
    if (s->fft_length <= 0 || s->hop_length <= 0) {
        dc_set_error(err, err_len, "invalid spectrogram parameters");
        return -1;
    }
    if (dc_fft_init(&s->fft, s->fft_length, err, err_len) != 0) {
        return -1;
    }
    double bin_hz = (double)meta->sample_rate / (double)s->fft_length;
    s->start_bin = (int)ceil(meta->min_hz / bin_hz);
    s->stop_bin = (int)floor(meta->max_hz / bin_hz) + 1;
    s->bins = s->stop_bin - s->start_bin;
    if (s->bins != meta->frequency_bins) {
        dc_set_error(err, err_len,
                     "frequency bin range gives %d bins, metadata expects %d",
                     s->bins, meta->frequency_bins);
        dc_spectrogram_free(s);
        return -1;
    }
    if (s->start_bin < 0 || s->stop_bin > s->fft_length / 2 + 1) {
        dc_set_error(err, err_len, "frequency bin range is outside the FFT");
        dc_spectrogram_free(s);
        return -1;
    }
    s->window = (double *)dc_malloc((size_t)s->fft_length * sizeof(double),
                                    err, err_len);
    if (s->window == NULL) {
        dc_spectrogram_free(s);
        return -1;
    }
    for (int i = 0; i < s->fft_length; i++) {
        s->window[i] = 0.5 - 0.5 * cos(2.0 * M_PI * (double)i /
                                      (double)s->fft_length);
    }
    return 0;
}

void dc_spectrogram_free(DcSpectrogram *s) {
    dc_fft_free(&s->fft);
    free(s->window);
    memset(s, 0, sizeof(*s));
}

int dc_spectrogram_compute(DcSpectrogram *s, const DcMetadata *meta,
                           const float *audio, size_t n_samples,
                           DcFloats *spec, int *frames,
                           char *err, size_t err_len) {
    spec->n = 0;
    if (n_samples < (size_t)s->fft_length) {
        dc_set_error(err, err_len, "audio is too short for fft_length=%d",
                     s->fft_length);
        return -1;
    }
    int pad = s->fft_length / 2;
    size_t padded_len = n_samples + (size_t)pad * 2u;
    double *padded = (double *)dc_malloc(padded_len * sizeof(double),
                                         err, err_len);
    double *re = (double *)dc_malloc((size_t)s->fft_length * sizeof(double),
                                     err, err_len);
    double *im = (double *)dc_malloc((size_t)s->fft_length * sizeof(double),
                                     err, err_len);
    if (padded == NULL || re == NULL || im == NULL) {
        free(padded);
        free(re);
        free(im);
        return -1;
    }
    for (int i = 0; i < pad; i++) {
        padded[i] = audio[pad - i];
        padded[pad + n_samples + (size_t)i] = audio[n_samples - 2u - (size_t)i];
    }
    for (size_t i = 0; i < n_samples; i++) {
        padded[pad + i] = audio[i];
    }

    size_t frame_count = 1u + n_samples / (size_t)s->hop_length;
    if (dc_floats_reserve(spec, frame_count * (size_t)s->bins,
                          err, err_len) != 0) {
        free(padded);
        free(re);
        free(im);
        return -1;
    }
    for (size_t f = 0; f < frame_count; f++) {
        size_t start = f * (size_t)s->hop_length;
        for (int i = 0; i < s->fft_length; i++) {
            re[i] = padded[start + (size_t)i] * s->window[i];
            im[i] = 0.0;
        }
        dc_fft_forward(&s->fft, re, im);
        for (int b = s->start_bin; b < s->stop_bin; b++) {
            double mag = sqrt(re[b] * re[b] + im[b] * im[b]);
            spec->v[spec->n++] = (float)mag;
        }
    }
    free(padded);
    free(re);
    free(im);

    if (spec->n == 0) {
        *frames = 0;
        return 0;
    }
    float *sorted = (float *)dc_malloc(spec->n * sizeof(float), err, err_len);
    if (sorted == NULL) {
        return -1;
    }
    memcpy(sorted, spec->v, spec->n * sizeof(float));
    qsort(sorted, spec->n, sizeof(float), cmp_float);
    double q = meta->noise_quantile;
    if (q <= 0.0 || q >= 1.0) {
        q = 0.9;
    }
    size_t idx = (size_t)floor(q * (double)(spec->n - 1u));
    double rayleigh = sqrt(-2.0 * log(1.0 - q));
    double noise = (double)sorted[idx] / rayleigh;
    double peak = (double)sorted[spec->n - 1u] * 1e-3;
    if (peak > noise) noise = peak;
    if (noise < 1e-5) noise = 1e-5;
    free(sorted);
    for (size_t i = 0; i < spec->n; i++) {
        spec->v[i] = log1pf(spec->v[i] / (float)noise);
    }
    *frames = (int)frame_count;
    return 0;
}
