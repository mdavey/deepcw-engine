#include "test.h"

#include "json.h"
#include "model.h"

static void check_arch(const char *model_path, const char *meta_path,
                       int hidden, int blocks, int heads, int head_dim,
                       int ffn_hidden, int input_bins, int flat,
                       int n_frontend, int dw_kernel) {
    char err[512] = {0};
    DcMetadata meta;
    CHECK(dc_metadata_load(meta_path, &meta, err, sizeof(err)) == 0);
    DcModel model;
    CHECK(dc_model_load(model_path, &meta, &model, err, sizeof(err)) == 0);
    CHECK(model.hidden == hidden);
    CHECK(model.blocks == blocks);
    CHECK(model.heads == heads);
    CHECK(model.head_dim == head_dim);
    CHECK(model.ffn_hidden == ffn_hidden);
    CHECK(model.input_bins == input_bins);
    CHECK(model.flat == flat);
    CHECK(model.classes == 42);
    CHECK(model.blank_index == 41);
    CHECK(model.space_index == 40);
    CHECK(model.n_frontend == n_frontend);
    CHECK(model.block_data[0].dw_kernel == dw_kernel);

    FILE *info = tmpfile();
    CHECK(info != NULL);
    if (info != NULL) {
        dc_model_info(&model, info);
        rewind(info);
        char buf[4096];
        size_t n = fread(buf, 1, sizeof(buf) - 1, info);
        buf[n] = '\0';
        CHECK(strstr(buf, "blocks=") != NULL);
        CHECK(strstr(buf, "weights_fnv=") != NULL);
        fclose(info);
    }
    dc_model_free(&model);
}

static void forward_case(const char *model_path, const char *meta_path,
                         const char *spec_path, const char *logp_path,
                         int T_in, int bins) {
    char err[512] = {0};
    DcMetadata meta;
    CHECK(dc_metadata_load(meta_path, &meta, err, sizeof(err)) == 0);
    DcModel model;
    CHECK(dc_model_load(model_path, &meta, &model, err, sizeof(err)) == 0);

    size_t spec_n = 0;
    size_t ref_n = 0;
    float *spec = test_read_f32(spec_path, &spec_n);
    float *ref = test_read_f32(logp_path, &ref_n);
    CHECK(spec != NULL);
    CHECK(ref != NULL);
    CHECK(spec_n == (size_t)T_in * (size_t)bins);
    if (spec == NULL || ref == NULL) {
        free(spec);
        free(ref);
        dc_model_free(&model);
        return;
    }

    int T_out = 0;
    float *logits = dc_model_forward(&model, spec, T_in, bins, &T_out,
                                     err, sizeof(err));
    CHECK(logits != NULL);
    if (logits != NULL) {
        CHECK(ref_n == (size_t)T_out * 42);
        double max_err = 0.0;
        int argmax_mismatch = 0;
        for (int t = 0; t < T_out; t++) {
            const float *row = logits + (size_t)t * 42;
            float maxv = row[0];
            for (int c = 1; c < 42; c++) {
                if (row[c] > maxv) maxv = row[c];
            }
            double sum = 0.0;
            for (int c = 0; c < 42; c++) {
                sum += exp((double)row[c] - (double)maxv);
            }
            double lse = log(sum) + (double)maxv;
            int got_best = 0;
            int want_best = 0;
            for (int c = 0; c < 42; c++) {
                double got = (double)row[c] - lse;
                double want = (double)ref[(size_t)t * 42 + c];
                double e = fabs(got - want);
                if (e > max_err) max_err = e;
                if (got > (double)row[got_best] - lse) got_best = c;
                if (want > (double)ref[(size_t)t * 42 + want_best]) want_best = c;
            }
            if (got_best != want_best) argmax_mismatch++;
        }
        CHECK(max_err < 1e-3);
        CHECK(argmax_mismatch == 0);
        free(logits);
    }
    free(spec);
    free(ref);
    dc_model_free(&model);
}

static void test_bad_model(void) {
    char err[512] = {0};
    DcMetadata meta;
    CHECK(dc_metadata_load("model.onnx.json", &meta, err, sizeof(err)) == 0);
    DcModel model;
    err[0] = '\0';
    CHECK(dc_model_load("tests/fixtures/bad.onnx", &meta, &model,
                        err, sizeof(err)) != 0);
    CHECK(err[0] != '\0');
}

static void test_bad_meta(void) {
    char err[512] = {0};
    DcMetadata meta;
    CHECK(dc_metadata_load("tests/fixtures/bad.json", &meta, err, sizeof(err)) != 0);
    CHECK(err[0] != '\0');
}

static void test_external_model(void) {
    char err[512] = {0};
    DcMetadata meta;
    CHECK(dc_metadata_load("model.onnx.json", &meta, err, sizeof(err)) == 0);
    DcModel model;
    err[0] = '\0';
    CHECK(dc_model_load("tests/fixtures/external.onnx", &meta, &model,
                        err, sizeof(err)) != 0);
    CHECK(strstr(err, "external") != NULL);
}

int main(void) {
    check_arch("model.onnx", "model.onnx.json", 192, 6, 6, 32, 384, 65, 864, 3, 17);
    check_arch("model_narrow.onnx", "model_narrow.onnx.json",
               64, 3, 4, 16, 128, 3, 24, 2, 15);
    forward_case("model.onnx", "model.onnx.json",
                 "tests/fixtures/spec_random_full.bin",
                 "tests/fixtures/logp_random_full.bin", 17, 65);
    forward_case("model_narrow.onnx", "model_narrow.onnx.json",
                 "tests/fixtures/spec_random_narrow.bin",
                 "tests/fixtures/logp_random_narrow.bin", 17, 3);
    test_bad_model();
    test_bad_meta();
    test_external_model();
    return test_summary("test_model");
}
