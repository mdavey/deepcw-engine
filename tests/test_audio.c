#include "test.h"

#include "fft.h"
#include "json.h"
#include "resample.h"
#include "spectrogram.h"
#include "util.h"
#include "wav.h"

#include <math.h>

static void test_fft(void) {
    DcFft fft;
    char err[256] = {0};
    CHECK(dc_fft_init(&fft, 16, err, sizeof(err)) == 0);
    double re[16];
    double im[16];
    for (int i = 0; i < 16; i++) {
        re[i] = cos(2.0 * M_PI * 2.0 * (double)i / 16.0);
        im[i] = 0.0;
    }
    dc_fft_forward(&fft, re, im);
    CHECK_NEAR(sqrt(re[2] * re[2] + im[2] * im[2]), 8.0, 1e-9);
    CHECK_NEAR(sqrt(re[14] * re[14] + im[14] * im[14]), 8.0, 1e-9);
    CHECK_NEAR(sqrt(re[1] * re[1] + im[1] * im[1]), 0.0, 1e-9);
    dc_fft_free(&fft);
}

static void test_spectrogram(void) {
    char err[512] = {0};
    DcMetadata meta;
    CHECK(dc_metadata_load("model.onnx.json", &meta, err, sizeof(err)) == 0);

    size_t audio_n = 0;
    size_t ref_n = 0;
    float *audio = test_read_f32("tests/fixtures/audio_ref.bin", &audio_n);
    float *ref = test_read_f32("tests/fixtures/spec_ref.bin", &ref_n);
    CHECK(audio != NULL);
    CHECK(ref != NULL);
    if (audio == NULL || ref == NULL) {
        free(audio);
        free(ref);
        return;
    }

    DcSpectrogram spec;
    CHECK(dc_spectrogram_init(&spec, &meta, err, sizeof(err)) == 0);
    DcFloats out = {0};
    int frames = 0;
    CHECK(dc_spectrogram_compute(&spec, &meta, audio, audio_n, &out, &frames,
                                 err, sizeof(err)) == 0);
    CHECK(frames == 126);
    CHECK(out.n == ref_n);
    double max_err = 0.0;
    size_t n = out.n < ref_n ? out.n : ref_n;
    for (size_t i = 0; i < n; i++) {
        double e = fabs((double)out.v[i] - (double)ref[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-5);

    dc_floats_free(&out);
    dc_spectrogram_free(&spec);
    free(audio);
    free(ref);
}

static void test_wav_reader(void) {
    char err[512] = {0};
    DcWavReader reader;
    CHECK(dc_wav_open("tests/fixtures/audio_ref.wav", &reader, err, sizeof(err)) == 0);
    size_t ref_n = 0;
    float *ref = test_read_f32("tests/fixtures/wav_ref_float.bin", &ref_n);
    CHECK(ref != NULL);
    if (ref == NULL) {
        dc_wav_close(&reader);
        return;
    }
    float *got = (float *)malloc(ref_n * sizeof(float));
    CHECK(got != NULL);
    if (got == NULL) {
        free(ref);
        dc_wav_close(&reader);
        return;
    }
    size_t off = 0;
    for (;;) {
        size_t n = 0;
        CHECK(dc_wav_read_frames(&reader, got + off, 777, &n, err, sizeof(err)) == 0);
        if (n == 0) break;
        off += n;
    }
    CHECK(off == ref_n);
    double max_err = 0.0;
    for (size_t i = 0; i < off && i < ref_n; i++) {
        double e = fabs((double)got[i] - (double)ref[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-7);
    free(got);
    free(ref);
    dc_wav_close(&reader);

    const char *formats[] = {
        "tests/fixtures/cq_700_3200_mono8.wav",
        "tests/fixtures/cq_700_3200_mono32.wav"
    };
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); i++) {
        DcWavReader r;
        CHECK(dc_wav_open(formats[i], &r, err, sizeof(err)) == 0);
        size_t total = 0;
        float peak = 0.0f;
        float buf[1024];
        for (;;) {
            size_t n = 0;
            CHECK(dc_wav_read_frames(&r, buf, 1024, &n, err, sizeof(err)) == 0);
            if (n == 0) break;
            total += n;
            for (size_t j = 0; j < n; j++) {
                float a = fabsf(buf[j]);
                if (a > peak) peak = a;
            }
        }
        CHECK(total > 1000);
        CHECK(peak > 0.1f);
        dc_wav_close(&r);
    }
}

static void resampler_case(const char *src_path, const char *ref_path, int rate) {
    char err[512] = {0};
    size_t in_n = 0;
    size_t ref_n = 0;
    float *in = test_read_f32(src_path, &in_n);
    float *ref = test_read_f32(ref_path, &ref_n);
    CHECK(in != NULL);
    CHECK(ref != NULL);
    if (in == NULL || ref == NULL) {
        free(in);
        free(ref);
        return;
    }

    DcResampler whole;
    dc_resampler_init(&whole, rate, 3200);
    DcFloats out = {0};
    CHECK(dc_resampler_push(&whole, in, in_n, 1, &out, err, sizeof(err)) == 0);
    CHECK(out.n == ref_n);
    double max_err = 0.0;
    for (size_t i = 0; i < out.n && i < ref_n; i++) {
        double e = fabs((double)out.v[i] - (double)ref[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-6);
    dc_floats_free(&out);
    dc_resampler_free(&whole);

    DcResampler chunked;
    dc_resampler_init(&chunked, rate, 3200);
    DcFloats out2 = {0};
    size_t sizes[] = {1, 7, 333, 1000, 4096, 17};
    size_t off = 0;
    int si = 0;
    while (off < in_n) {
        size_t n = sizes[si++ % (sizeof(sizes) / sizeof(sizes[0]))];
        if (n > in_n - off) n = in_n - off;
        CHECK(dc_resampler_push(&chunked, in + off, n, 0, &out2,
                                err, sizeof(err)) == 0);
        off += n;
    }
    CHECK(dc_resampler_push(&chunked, NULL, 0, 1, &out2, err, sizeof(err)) == 0);
    CHECK(out2.n == ref_n);
    max_err = 0.0;
    for (size_t i = 0; i < out2.n && i < ref_n; i++) {
        double e = fabs((double)out2.v[i] - (double)ref[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-6);
    dc_floats_free(&out2);
    dc_resampler_free(&chunked);
    free(in);
    free(ref);
}

static void test_resampler_upsample(void) {
    char err[512] = {0};
    size_t n = 1000;
    float *src = (float *)malloc(n * sizeof(float));
    CHECK(src != NULL);
    if (src == NULL) return;
    for (size_t i = 0; i < n; i++) {
        src[i] = (float)sin(2.0 * M_PI * 150.0 * (double)i / 1600.0);
    }
    DcResampler a;
    dc_resampler_init(&a, 1600, 3200);
    DcFloats whole = {0};
    CHECK(dc_resampler_push(&a, src, n, 1, &whole, err, sizeof(err)) == 0);
    CHECK(whole.n == 2000);
    dc_resampler_free(&a);

    DcResampler b;
    dc_resampler_init(&b, 1600, 3200);
    DcFloats chunked = {0};
    size_t off = 0;
    while (off < n) {
        size_t take = 37;
        if (take > n - off) take = n - off;
        CHECK(dc_resampler_push(&b, src + off, take, 0, &chunked,
                                err, sizeof(err)) == 0);
        off += take;
    }
    CHECK(dc_resampler_push(&b, NULL, 0, 1, &chunked, err, sizeof(err)) == 0);
    CHECK(chunked.n == whole.n);
    double max_err = 0.0;
    for (size_t i = 0; i < whole.n && i < chunked.n; i++) {
        double e = fabs((double)whole.v[i] - (double)chunked.v[i]);
        if (e > max_err) max_err = e;
    }
    CHECK(max_err < 1e-6);
    dc_floats_free(&whole);
    dc_floats_free(&chunked);
    dc_resampler_free(&b);
    free(src);
}

int main(void) {
    test_fft();
    test_spectrogram();
    test_wav_reader();
    resampler_case("tests/fixtures/audio_8k.bin",
                   "tests/fixtures/res_8k_to_3200.bin", 8000);
    test_resampler_upsample();
    return test_summary("test_audio");
}
