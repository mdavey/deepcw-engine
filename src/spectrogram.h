#ifndef DC_SPECTROGRAM_H
#define DC_SPECTROGRAM_H

#include "fft.h"
#include "json.h"
#include "util.h"

typedef struct {
    int fft_length;
    int hop_length;
    int start_bin;
    int stop_bin;
    int bins;
    DcFft fft;
    double *window;
} DcSpectrogram;

int dc_spectrogram_init(DcSpectrogram *s, const DcMetadata *meta,
                        char *err, size_t err_len);
void dc_spectrogram_free(DcSpectrogram *s);

/*
 * Compute the normalized [frames][bins] spectrogram for one audio slice.
 * The output vector is reset first.
 */
int dc_spectrogram_compute(DcSpectrogram *s, const DcMetadata *meta,
                           const float *audio, size_t n_samples,
                           DcFloats *spec, int *frames,
                           char *err, size_t err_len);

#endif
