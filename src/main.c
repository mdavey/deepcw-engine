#include "decoder.h"
#include "deepcw.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void print_text(const char *text, void *user) {
    (void)user;
    fputs(text, stdout);
    fflush(stdout);
}

static void usage(FILE *out, const char *argv0) {
    fprintf(out,
            "usage: %s --wav FILE [--model FILE] [--metadata FILE]\n"
            "       %s --model-info [--model FILE] [--metadata FILE]\n"
            "\n"
            "Decode Morse code from a PCM WAV file with the DeepCW ONNX model.\n"
            "\n"
            "options:\n"
            "  --model FILE       path to model.onnx (default: model.onnx)\n"
            "  --metadata FILE    path to metadata JSON (default: model.onnx.json)\n"
            "  --wav FILE         input PCM WAV file\n"
            "  --model-info       print model architecture and exit\n"
            "  --help             show this help\n",
            argv0, argv0);
}

static const char *take_value(const char *arg, const char *name,
                              int argc, char **argv, int *index) {
    size_t n = strlen(name);
    if (strncmp(arg, name, n) == 0) {
        if (arg[n] == '=') {
            return arg + n + 1;
        }
        if (arg[n] == '\0') {
            if (*index + 1 >= argc) {
                return NULL;
            }
            (*index)++;
            return argv[*index];
        }
    }
    return NULL;
}

int main(int argc, char **argv) {
    const char *model = "model.onnx";
    const char *metadata = "model.onnx.json";
    const char *wav = NULL;
    int model_info = 0;

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--help") == 0 || strcmp(arg, "-h") == 0) {
            usage(stdout, argv[0]);
            return 0;
        }
        if (strcmp(arg, "--model-info") == 0) {
            model_info = 1;
            continue;
        }
        const char *value = take_value(arg, "--model", argc, argv, &i);
        if (value != NULL) {
            model = value;
            continue;
        }
        value = take_value(arg, "--metadata", argc, argv, &i);
        if (value != NULL) {
            metadata = value;
            continue;
        }
        value = take_value(arg, "--wav", argc, argv, &i);
        if (value != NULL) {
            wav = value;
            continue;
        }
        fprintf(stderr, "unknown argument: %s\n", arg);
        usage(stderr, argv[0]);
        return 2;
    }

    if (!model_info && wav == NULL) {
        fprintf(stderr, "missing required --wav argument\n");
        usage(stderr, argv[0]);
        return 2;
    }

    char err[1024] = {0};
    deepcw_decoder *dec = deepcw_decoder_create(model, metadata, err, sizeof(err));
    if (dec == NULL) {
        fprintf(stderr, "error: %s\n", err);
        return 1;
    }

    if (model_info) {
        dc_decoder_print_model_info(dec, stdout);
        deepcw_decoder_destroy(dec);
        return 0;
    }

    int rc = deepcw_decode_wav(dec, wav, print_text, NULL, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "\nerror: %s\n", err);
        deepcw_decoder_destroy(dec);
        return 1;
    }
    fputc('\n', stdout);
    deepcw_decoder_destroy(dec);
    return 0;
}
