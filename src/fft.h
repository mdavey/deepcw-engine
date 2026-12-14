#ifndef DC_FFT_H
#define DC_FFT_H

#include <stddef.h>

typedef struct {
    int n;
    int *rev;
    double *cos_table;
    double *sin_table;
} DcFft;

int dc_fft_init(DcFft *fft, int n, char *err, size_t err_len);
void dc_fft_free(DcFft *fft);

/* Complex FFT of n samples. re/im hold input and receive output. */
void dc_fft_forward(const DcFft *fft, double *re, double *im);

#endif
