#include "resample.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void dc_resampler_init(DcResampler *r, int src_rate, int dst_rate) {
    memset(r, 0, sizeof(*r));
    r->src_rate = src_rate;
    r->dst_rate = dst_rate;
}

void dc_resampler_free(DcResampler *r) {
    free(r->buf);
    memset(r, 0, sizeof(*r));
}

static int ensure_buf(DcResampler *r, size_t need, char *err, size_t err_len) {
    if (need <= r->buf_cap) {
        return 0;
    }
    size_t cap = r->buf_cap ? r->buf_cap : 1024;
    while (cap < need) {
        cap *= 2;
    }
    float *p = (float *)dc_realloc(r->buf, cap * sizeof(float), err, err_len);
    if (p == NULL) {
        return -1;
    }
    r->buf = p;
    r->buf_cap = cap;
    return 0;
}

int dc_resampler_push(DcResampler *r, const float *in, size_t n, int final,
                      DcFloats *out, char *err, size_t err_len) {
    if (r->src_rate <= 0 || r->dst_rate <= 0) {
        dc_set_error(err, err_len, "invalid resampler rates");
        return -1;
    }
    if (r->src_rate == r->dst_rate) {
        if (dc_floats_append(out, in, n, err, err_len) != 0) {
            return -1;
        }
        r->total_in += n;
        r->produced += n;
        return 0;
    }

    if (ensure_buf(r, r->buf_n + n, err, err_len) != 0) {
        return -1;
    }
    if (n != 0) {
        memcpy(r->buf + r->buf_n, in, n * sizeof(float));
        r->buf_n += n;
    }
    r->total_in += n;

    size_t target = SIZE_MAX;
    if (final) {
        double value = (double)r->total_in * (double)r->dst_rate / (double)r->src_rate;
        target = (size_t)llround(value);
    }

    while (r->produced < target) {
        double pos = (double)r->produced * (double)r->src_rate / (double)r->dst_rate;
        size_t left = (size_t)floor(pos);
        double frac = pos - (double)left;
        if (left < r->buf_start) {
            dc_set_error(err, err_len, "resampler lost input history");
            return -1;
        }
        size_t buf_end = r->buf_start + r->buf_n;
        if (left >= buf_end) {
            break;
        }
        size_t right = left + 1;
        if (right >= buf_end) {
            if (!final) {
                break;
            }
            right = left;
        }
        float a = r->buf[left - r->buf_start];
        float b = r->buf[right - r->buf_start];
        float value = (float)((double)a * (1.0 - frac) + (double)b * frac);
        if (dc_floats_push(out, value, err, err_len) != 0) {
            return -1;
        }
        r->produced++;
    }

    double next_pos = (double)r->produced * (double)r->src_rate / (double)r->dst_rate;
    size_t drop_to = (size_t)floor(next_pos);
    if (drop_to > r->buf_start) {
        size_t drop = drop_to - r->buf_start;
        if (drop > r->buf_n) {
            drop = r->buf_n;
        }
        if (drop > 0) {
            memmove(r->buf, r->buf + drop, (r->buf_n - drop) * sizeof(float));
            r->buf_n -= drop;
            r->buf_start += drop;
        }
    }
    return 0;
}
