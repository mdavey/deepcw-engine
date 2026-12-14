#include "test.h"

#include "deepcw.h"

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

static void decode_case(const char *model, const char *meta, const char *wav,
                        const char *expected) {
    char err[512] = {0};
    deepcw_decoder *dec = deepcw_decoder_create(model, meta, err, sizeof(err));
    CHECK(dec != NULL);
    if (dec == NULL) {
        fprintf(stderr, "create failed: %s\n", err);
        return;
    }
    TextBuffer buf = {{0}, 0};
    int rc = deepcw_decode_wav(dec, wav, append_text, &buf, err, sizeof(err));
    CHECK(rc == 0);
    if (rc != 0) {
        fprintf(stderr, "decode %s failed: %s\n", wav, err);
    }
    CHECK_STR(buf.text, expected);
    CHECK_STR(deepcw_transcript(dec), expected);
    deepcw_decoder_destroy(dec);
}

static void test_reset(void) {
    char err[512] = {0};
    deepcw_decoder *dec = deepcw_decoder_create("model.onnx", "model.onnx.json",
                                                err, sizeof(err));
    CHECK(dec != NULL);
    if (dec == NULL) return;
    for (int i = 0; i < 2; i++) {
        TextBuffer buf = {{0}, 0};
        CHECK(deepcw_decode_wav(dec, "tests/fixtures/cq_700_3200_mono16.wav",
                                append_text, &buf, err, sizeof(err)) == 0);
        CHECK_STR(buf.text, "CQ CQ");
        deepcw_decoder_reset(dec);
    }
    deepcw_decoder_destroy(dec);
}

static void test_errors(void) {
    char err[512] = {0};
    deepcw_decoder *dec = deepcw_decoder_create("model.onnx", "model.onnx.json",
                                                err, sizeof(err));
    CHECK(dec != NULL);
    if (dec == NULL) return;

    err[0] = '\0';
    CHECK(deepcw_decode_wav(dec, "tests/fixtures/short.wav", NULL, NULL,
                            err, sizeof(err)) != 0);
    CHECK(err[0] != '\0');

    deepcw_decoder_reset(dec);
    err[0] = '\0';
    CHECK(deepcw_decode_wav(dec, "tests/fixtures/bad.wav", NULL, NULL,
                            err, sizeof(err)) != 0);
    CHECK(err[0] != '\0');

    deepcw_decoder_reset(dec);
    err[0] = '\0';
    CHECK(deepcw_decode_wav(dec, "tests/fixtures/empty.wav", NULL, NULL,
                            err, sizeof(err)) != 0);
    CHECK(err[0] != '\0');

    deepcw_decoder_reset(dec);
    err[0] = '\0';
    CHECK(deepcw_decode_wav(dec, "tests/fixtures/does-not-exist.wav", NULL, NULL,
                            err, sizeof(err)) != 0);
    CHECK(err[0] != '\0');

    deepcw_decoder_destroy(dec);

    err[0] = '\0';
    deepcw_decoder *bad = deepcw_decoder_create("model.onnx",
                                                "tests/fixtures/bad.json",
                                                err, sizeof(err));
    CHECK(bad == NULL);
    CHECK(err[0] != '\0');
}

int main(void) {
    const char *full = "model.onnx";
    const char *full_meta = "model.onnx.json";
    const char *narrow = "model_narrow.onnx";
    const char *narrow_meta = "model_narrow.onnx.json";
    const char *long_text =
        "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG";

    decode_case(full, full_meta, "tests/fixtures/cq_700_3200_mono16.wav", "CQ CQ");
    decode_case(full, full_meta, "tests/fixtures/cq_700_3200_mono8.wav", "CQ CQ");
    decode_case(full, full_meta, "tests/fixtures/cq_700_3200_mono32.wav", "CQ CQ");
    decode_case(full, full_meta, "tests/fixtures/cq_700_8k_mono16.wav", "CQ CQ");
    decode_case(full, full_meta, "tests/fixtures/cq_700_44k_mono16.wav", "CQ CQ");
    decode_case(full, full_meta, "tests/fixtures/cq_700_48k_stereo16.wav", "CQ CQ");
    decode_case(narrow, narrow_meta, "tests/fixtures/cq_800_3200_mono16.wav", "CQ CQ");
    decode_case(narrow, narrow_meta, "tests/fixtures/cq_800_48k_stereo16.wav", "CQ CQ");

    /* Long messages cross several 12 s windows, so these cover posterior
       stitching and its row recycling (a stale-row bug used to drop text
       after the first committed characters). */
    decode_case(full, full_meta, "tests/fixtures/message_700_3200_mono16.wav",
                long_text);
    decode_case(full, full_meta, "tests/fixtures/message_700_8k_mono16.wav",
                long_text);
    decode_case(full, full_meta, "tests/fixtures/message_700_3200_noisy16.wav",
                long_text);
    decode_case(narrow, narrow_meta,
                "tests/fixtures/message_800_3200_narrow16.wav",
                "CQ CQ DE N0CALL K");

    test_reset();
    test_errors();
    return test_summary("test_decode");
}
