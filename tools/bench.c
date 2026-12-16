#define _POSIX_C_SOURCE 200809L

#include "deepcw.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef DC_BENCH
extern double dc_bench_spec_s;
extern double dc_bench_model_s;
extern double dc_bench_stitch_s;
extern unsigned long dc_bench_windows;
#endif

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a;
    double y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *v, int n) {
    qsort(v, (size_t)n, sizeof(double), cmp_double);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double minimum(double *v, int n) {
    double m = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] < m) m = v[i];
    }
    return m;
}

static void usage(FILE *out, const char *argv0) {
    fprintf(out,
            "usage: %s [--model FILE] [--metadata FILE] [--wav FILE]\n"
            "          [--runs N]\n",
            argv0);
}

int main(int argc, char **argv) {
    const char *model = "model.onnx";
    const char *metadata = "model.onnx.json";
    const char *wav = "tests/fixtures/message_700_3200_mono16.wav";
    int runs = 10;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            usage(stdout, argv[0]);
            return 0;
        }
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model = argv[++i];
        } else if (strcmp(argv[i], "--metadata") == 0 && i + 1 < argc) {
            metadata = argv[++i];
        } else if (strcmp(argv[i], "--wav") == 0 && i + 1 < argc) {
            wav = argv[++i];
        } else if (strcmp(argv[i], "--runs") == 0 && i + 1 < argc) {
            runs = atoi(argv[++i]);
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            usage(stderr, argv[0]);
            return 2;
        }
    }
    if (runs < 1 || runs > 1000) {
        fprintf(stderr, "--runs must be between 1 and 1000\n");
        return 2;
    }

    double *load = malloc((size_t)runs * sizeof(double));
    double *decode = malloc((size_t)runs * sizeof(double));
    double *spec = malloc((size_t)runs * sizeof(double));
    double *fwd = malloc((size_t)runs * sizeof(double));
    double *stitch = malloc((size_t)runs * sizeof(double));
    if (load == NULL || decode == NULL || spec == NULL || fwd == NULL ||
        stitch == NULL) {
        fprintf(stderr, "out of memory\n");
        return 1;
    }

    char err[1024] = {0};
    for (int i = 0; i < runs; i++) {
        double t0 = now_s();
        deepcw_decoder *dec = deepcw_decoder_create(model, metadata, err,
                                                    sizeof(err));
        load[i] = now_s() - t0;
        if (dec == NULL) {
            fprintf(stderr, "create failed: %s\n", err);
            return 1;
        }
        deepcw_decoder_destroy(dec);
    }

    deepcw_decoder *dec = deepcw_decoder_create(model, metadata, err,
                                                sizeof(err));
    if (dec == NULL) {
        fprintf(stderr, "create failed: %s\n", err);
        return 1;
    }

    char *first_transcript = NULL;
    int rc = 0;
    for (int i = 0; i < runs; i++) {
        deepcw_decoder_reset(dec);
#ifdef DC_BENCH
        dc_bench_spec_s = 0.0;
        dc_bench_model_s = 0.0;
        dc_bench_stitch_s = 0.0;
        dc_bench_windows = 0;
#endif
        double t0 = now_s();
        rc = deepcw_decode_wav(dec, wav, NULL, NULL, err, sizeof(err));
        double t1 = now_s();
        if (rc != 0) {
            fprintf(stderr, "decode failed: %s\n", err);
            break;
        }
        decode[i] = t1 - t0;
#ifdef DC_BENCH
        spec[i] = dc_bench_spec_s;
        fwd[i] = dc_bench_model_s;
        stitch[i] = dc_bench_stitch_s;
#else
        spec[i] = fwd[i] = stitch[i] = 0.0;
#endif
        const char *text = deepcw_transcript(dec);
        if (first_transcript == NULL) {
            first_transcript = strdup(text);
            if (first_transcript == NULL) {
                fprintf(stderr, "out of memory\n");
                return 1;
            }
        } else if (strcmp(first_transcript, text) != 0) {
            fprintf(stderr, "transcript changed between runs\n");
            return 1;
        }
    }
    deepcw_decoder_destroy(dec);
    if (rc != 0) {
        return 1;
    }

    double load_med = median(load, runs);
    double decode_med = median(decode, runs);
    double spec_med = median(spec, runs);
    double fwd_med = median(fwd, runs);
    double stitch_med = median(stitch, runs);
    double other_med = decode_med - spec_med - fwd_med - stitch_med;

    printf("model:  %s\n", model);
    printf("wav:    %s\n", wav);
    printf("runs:   %d (median; min in parentheses)\n", runs);
    printf("load:   %8.2f ms (%.2f)\n", load_med * 1e3,
           minimum(load, runs) * 1e3);
    printf("decode: %8.2f ms (%.2f)\n", decode_med * 1e3,
           minimum(decode, runs) * 1e3);
#ifdef DC_BENCH
    printf("  spectrogram %8.2f ms\n", spec_med * 1e3);
    printf("  model       %8.2f ms\n", fwd_med * 1e3);
    printf("  stitcher    %8.2f ms\n", stitch_med * 1e3);
    printf("  other       %8.2f ms\n", other_med * 1e3);
    printf("  windows/run %lu\n", dc_bench_windows);
#endif
    printf("transcript: %s\n", first_transcript);
    free(first_transcript);
    free(load);
    free(decode);
    free(spec);
    free(fwd);
    free(stitch);
    return 0;
}
