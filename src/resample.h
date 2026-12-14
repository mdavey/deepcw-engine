#ifndef DC_RESAMPLE_H
#define DC_RESAMPLE_H

#include "util.h"

#include <stddef.h>

typedef struct {
    int src_rate;
    int dst_rate;
    size_t total_in;
    size_t produced;
    float *buf;
    size_t buf_start;
    size_t buf_n;
    size_t buf_cap;
} DcResampler;

void dc_resampler_init(DcResampler *r, int src_rate, int dst_rate);
void dc_resampler_free(DcResampler *r);

/*
 * Push interleaved? No: mono input samples. Appends resampled output to out.
 * final should be nonzero on the last chunk.
 */
int dc_resampler_push(DcResampler *r, const float *in, size_t n, int final,
                      DcFloats *out, char *err, size_t err_len);

#endif
