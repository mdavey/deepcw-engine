#include "test.h"

#include "deepcw.h"
#include "util.h"
#include "wav.h"

#include <stdint.h>

typedef struct {
    char text[4096];
    size_t n;
} TextBuffer;

static void append_text(const char *text, void *user) {
    TextBuffer *buf = (TextBuffer *)user;
    size_t n = strlen(text);
    if (buf->n + n >= sizeof(buf->text)) {
        n = sizeof(buf->text) - 1 - buf->n;
    }
    memcpy(buf->text + buf->n, text, n);
    buf->n += n;
    buf->text[buf->n] = '\0';
}

static int load_wav_mono(const char *path, float **out, size_t *out_n,
                         int *rate) {
    char err[512] = {0};
    DcWavReader reader;
    if (dc_wav_open(path, &reader, err, sizeof(err)) != 0) {
        fprintf(stderr, "open %s: %s\n", path, err);
        return -1;
    }
    *rate = reader.sample_rate;
    size_t cap = reader.remaining_frames ? reader.remaining_frames : 1;
    float *data = (float *)malloc(cap * sizeof(float));
    if (data == NULL) {
        dc_wav_close(&reader);
        return -1;
    }
    size_t n = 0;
    for (;;) {
        size_t got = 0;
        if (dc_wav_read_frames(&reader, data + n, 4096, &got,
                               err, sizeof(err)) != 0) {
            free(data);
            dc_wav_close(&reader);
            return -1;
        }
        if (got == 0) break;
        n += got;
    }
    dc_wav_close(&reader);
    *out = data;
    *out_n = n;
    return 0;
}

static void feed_chunks(const char *model, const char *meta,
                        const float *samples, size_t n, int rate,
                        int channels, const char *expected) {
    char err[512] = {0};
    deepcw_decoder *dec = deepcw_decoder_create(model, meta, err, sizeof(err));
    CHECK(dec != NULL);
    if (dec == NULL) return;
    TextBuffer buf = {{0}, 0};
    size_t sizes[] = {1, 7, 333, 4096, 17};
    size_t off = 0;
    int si = 0;
    while (off < n) {
        size_t take = sizes[si++ % (sizeof(sizes) / sizeof(sizes[0]))];
        if (take > n - off) take = n - off;
        CHECK(deepcw_feed(dec, samples + off * (size_t)channels, take,
                          rate, channels, 0, append_text, &buf,
                          err, sizeof(err)) == 0);
        off += take;
    }
    CHECK(deepcw_feed(dec, NULL, 0, rate, channels, 1, append_text, &buf,
                      err, sizeof(err)) == 0);
    CHECK_STR(buf.text, expected);
    deepcw_decoder_destroy(dec);
}

static void test_stereo_float(void) {
    float *mono = NULL;
    size_t n = 0;
    int rate = 0;
    CHECK(load_wav_mono("tests/fixtures/cq_700_3200_mono16.wav",
                        &mono, &n, &rate) == 0);
    if (mono == NULL) return;
    float *stereo = (float *)malloc(n * 2 * sizeof(float));
    CHECK(stereo != NULL);
    if (stereo != NULL) {
        for (size_t i = 0; i < n; i++) {
            stereo[i * 2] = mono[i];
            stereo[i * 2 + 1] = mono[i];
        }
        feed_chunks("model.onnx", "model.onnx.json", stereo, n, rate, 2, "CQ CQ");
        free(stereo);
    }
    free(mono);
}

static void test_pcm16(void) {
    float *mono = NULL;
    size_t n = 0;
    int rate = 0;
    CHECK(load_wav_mono("tests/fixtures/cq_700_3200_mono16.wav",
                        &mono, &n, &rate) == 0);
    if (mono == NULL) return;
    int16_t *pcm = (int16_t *)malloc(n * sizeof(int16_t));
    CHECK(pcm != NULL);
    if (pcm != NULL) {
        for (size_t i = 0; i < n; i++) {
            float v = mono[i];
            if (v > 1.0f) v = 1.0f;
            if (v < -1.0f) v = -1.0f;
            pcm[i] = (int16_t)lrintf(v * 32767.0f);
        }
        char err[512] = {0};
        deepcw_decoder *dec = deepcw_decoder_create("model.onnx", "model.onnx.json",
                                                    err, sizeof(err));
        CHECK(dec != NULL);
        if (dec != NULL) {
            TextBuffer buf = {{0}, 0};
            size_t off = 0;
            while (off < n) {
                size_t take = 512;
                if (take > n - off) take = n - off;
                CHECK(deepcw_feed_pcm16(dec, pcm + off, take, rate, 1, 0,
                                        append_text, &buf, err, sizeof(err)) == 0);
                off += take;
            }
            CHECK(deepcw_feed_pcm16(dec, NULL, 0, rate, 1, 1,
                                    append_text, &buf, err, sizeof(err)) == 0);
            CHECK_STR(buf.text, "CQ CQ");
            deepcw_decoder_destroy(dec);
        }
        free(pcm);
    }
    free(mono);
}

static void test_long_stream(void) {
    float *mono = NULL;
    size_t n = 0;
    int rate = 0;
    CHECK(load_wav_mono("tests/fixtures/message_700_3200_mono16.wav",
                        &mono, &n, &rate) == 0);
    if (mono == NULL) return;
    feed_chunks("model.onnx", "model.onnx.json", mono, n, rate, 1,
                "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG");
    free(mono);
}

static void test_48k_stereo_pcm16(void) {    char err[512] = {0};
    DcWavReader reader;
    CHECK(dc_wav_open("tests/fixtures/cq_700_48k_stereo16.wav", &reader,
                      err, sizeof(err)) == 0);
    if (reader.file == NULL) return;
    size_t frames = reader.remaining_frames;
    int channels = reader.channels;
    size_t samples = frames * (size_t)channels;
    int16_t *pcm = (int16_t *)malloc(samples * sizeof(int16_t));
    CHECK(pcm != NULL);
    if (pcm != NULL) {
        CHECK(fread(pcm, sizeof(int16_t), samples, reader.file) == samples);
        int rate = reader.sample_rate;
        dc_wav_close(&reader);

        deepcw_decoder *dec = deepcw_decoder_create("model.onnx", "model.onnx.json",
                                                    err, sizeof(err));
        CHECK(dec != NULL);
        if (dec != NULL) {
            TextBuffer buf = {{0}, 0};
            size_t off = 0;
            while (off < frames) {
                size_t take = 1000;
                if (take > frames - off) take = frames - off;
                CHECK(deepcw_feed_pcm16(dec, pcm + off * (size_t)channels, take,
                                        rate, channels, 0, append_text, &buf,
                                        err, sizeof(err)) == 0);
                off += take;
            }
            CHECK(deepcw_feed_pcm16(dec, NULL, 0, rate, channels, 1,
                                    append_text, &buf, err, sizeof(err)) == 0);
            CHECK_STR(buf.text, "CQ CQ");
            deepcw_decoder_destroy(dec);
        }
        free(pcm);
    } else {
        dc_wav_close(&reader);
    }
}

int main(void) {
    test_stereo_float();
    test_pcm16();
    test_long_stream();
    test_48k_stereo_pcm16();
    return test_summary("test_stream");
}
