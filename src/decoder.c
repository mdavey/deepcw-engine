#define _POSIX_C_SOURCE 200809L

#include "deepcw.h"
#include "decoder.h"
#include "model.h"
#include "resample.h"
#include "spectrogram.h"
#include "stitcher.h"
#include "util.h"
#include "wav.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef DC_BENCH
#include <time.h>
double dc_bench_spec_s;
double dc_bench_model_s;
double dc_bench_stitch_s;
unsigned long dc_bench_windows;
static double dc_bench_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#define DC_BENCH_DECL(name) double name = dc_bench_now()
#define DC_BENCH_LAP(acc, name) do { \
    double now = dc_bench_now(); \
    (acc) += now - (name); \
    (name) = now; \
} while (0)
#else
#define DC_BENCH_DECL(name) ((void)0)
#define DC_BENCH_LAP(acc, name) ((void)0)
#endif

#define MIN_PENDING_SECONDS 2.0
#define STEP_SECONDS 1.0
#define WAV_CHUNK_FRAMES 4096

struct deepcw_decoder {
    DcMetadata meta;
    DcModel model;
    DcSpectrogram spectrogram;
    DcStitcher stitcher;
    DcResampler resampler;
    int resampler_src_rate;
    int resampler_channels;

    float *ring;
    size_t ring_start;
    size_t ring_n;
    size_t ring_cap;

    size_t total_samples;
    size_t next_step_end;
    size_t step_samples;
    int finalized;

    DcString transcript;
    deepcw_text_fn on_text;
    void *user;
};

static int ring_reserve(deepcw_decoder *dec, size_t need, char *err, size_t err_len) {
    if (need <= dec->ring_cap) {
        return 0;
    }
    size_t cap = dec->ring_cap ? dec->ring_cap : 8192;
    while (cap < need) {
        cap *= 2;
    }
    float *p = (float *)dc_realloc(dec->ring, cap * sizeof(float), err, err_len);
    if (p == NULL) {
        return -1;
    }
    dec->ring = p;
    dec->ring_cap = cap;
    return 0;
}

static int ring_append(deepcw_decoder *dec, const float *samples, size_t n,
                       char *err, size_t err_len) {
    if (n == 0) {
        return 0;
    }
    size_t keep_abs = (size_t)dc_stitcher_context_start_frame(&dec->stitcher) *
                      (size_t)dec->stitcher.hop_length;
    while (dec->ring_n + n > dec->ring_cap) {
        size_t can_drop = 0;
        if (keep_abs > dec->ring_start) {
            can_drop = keep_abs - dec->ring_start;
        }
        if (can_drop > dec->ring_n) {
            can_drop = dec->ring_n;
        }
        if (can_drop > 0) {
            memmove(dec->ring, dec->ring + can_drop,
                    (dec->ring_n - can_drop) * sizeof(float));
            dec->ring_n -= can_drop;
            dec->ring_start += can_drop;
        } else {
            if (ring_reserve(dec, dec->ring_n + n, err, err_len) != 0) {
                return -1;
            }
        }
    }
    memcpy(dec->ring + dec->ring_n, samples, n * sizeof(float));
    dec->ring_n += n;
    return 0;
}

static int ring_read(deepcw_decoder *dec, size_t start, size_t end,
                     float **out, char *err, size_t err_len) {
    if (start < dec->ring_start || end < start ||
        end > dec->ring_start + dec->ring_n) {
        dc_set_error(err, err_len, "internal audio history underrun");
        return -1;
    }
    size_t n = end - start;
    float *p = (float *)dc_malloc(n * sizeof(float), err, err_len);
    if (p == NULL) {
        return -1;
    }
    memcpy(p, dec->ring + (start - dec->ring_start), n * sizeof(float));
    *out = p;
    return 0;
}

static int emit_text(deepcw_decoder *dec, const DcLaneText *committed,
                     char *err, size_t err_len) {
    if (committed->text == NULL || committed->text[0] == '\0') {
        return 0;
    }
    DcString out = {0};
    if (committed->prepend_space && dec->transcript.n > 0) {
        if (dc_string_append_char(&out, ' ', err, err_len) != 0) {
            dc_string_free(&out);
            return -1;
        }
    }
    if (dc_string_append(&out, committed->text, err, err_len) != 0) {
        dc_string_free(&out);
        return -1;
    }
    if (dc_string_append(&dec->transcript, out.s, err, err_len) != 0) {
        dc_string_free(&out);
        return -1;
    }
    if (dec->on_text != NULL) {
        dec->on_text(out.s, dec->user);
    }
    dc_string_free(&out);
    return 0;
}

static int run_window(deepcw_decoder *dec, int start_frame, size_t end_sample,
                      int is_final, char *err, size_t err_len) {
    size_t start_sample = (size_t)start_frame * (size_t)dec->stitcher.hop_length;
    if (end_sample <= start_sample) {
        dc_set_error(err, err_len, "empty audio window");
        return -1;
    }
    float *audio = NULL;
    if (ring_read(dec, start_sample, end_sample, &audio, err, err_len) != 0) {
        return -1;
    }
    size_t n_samples = end_sample - start_sample;
    DcFloats spec = {0};
    int spec_frames = 0;
    DC_BENCH_DECL(bench_t);
    if (dc_spectrogram_compute(&dec->spectrogram, &dec->meta, audio, n_samples,
                               &spec, &spec_frames, err, err_len) != 0) {
        free(audio);
        return -1;
    }
    free(audio);
    DC_BENCH_LAP(dc_bench_spec_s, bench_t);

    int model_frames = 0;
    float *logits = dc_model_forward(&dec->model, spec.v, spec_frames,
                                     dec->meta.frequency_bins, &model_frames,
                                     err, err_len);
    dc_floats_free(&spec);
    if (logits == NULL) {
        return -1;
    }
    DC_BENCH_LAP(dc_bench_model_s, bench_t);

    if (dc_stitcher_add_window(&dec->stitcher, start_frame, logits,
                               model_frames, is_final, err, err_len) != 0) {
        free(logits);
        return -1;
    }
    free(logits);

    DcLaneText committed;
    DcLaneText pending;
    if (dc_stitcher_take(&dec->stitcher, is_final, &committed, &pending,
                         err, err_len) != 0) {
        return -1;
    }
    int rc = emit_text(dec, &committed, err, err_len);
    dc_lane_text_free(&committed);
    dc_lane_text_free(&pending);
    DC_BENCH_LAP(dc_bench_stitch_s, bench_t);
#ifdef DC_BENCH
    dc_bench_windows++;
#endif
    return rc;
}

static int pump(deepcw_decoder *dec, int final, char *err, size_t err_len) {
    while (dec->next_step_end < dec->total_samples) {
        if (run_window(dec, dc_stitcher_window_start_frame(&dec->stitcher,
                                                           (int)dec->next_step_end),
                       dec->next_step_end, 0, err, err_len) != 0) {
            return -1;
        }
        dec->next_step_end += dec->step_samples;
    }
    if (!final) {
        return 0;
    }
    if (dec->finalized) {
        dc_set_error(err, err_len, "stream is already finalized");
        return -1;
    }
    for (;;) {
        int start_frame = dc_stitcher_context_start_frame(&dec->stitcher);
        size_t end_sample = (size_t)start_frame * (size_t)dec->stitcher.hop_length +
                            (size_t)dec->stitcher.max_segment_samples;
        if (end_sample > dec->total_samples) {
            end_sample = dec->total_samples;
        }
        int is_final = end_sample >= dec->total_samples;
        if (run_window(dec, start_frame, end_sample, is_final, err, err_len) != 0) {
            return -1;
        }
        if (is_final) {
            break;
        }
    }
    dec->finalized = 1;
    return 0;
}

deepcw_decoder *deepcw_decoder_create(const char *model_path,
                                      const char *metadata_path,
                                      char *err, size_t err_len) {
    if (err != NULL && err_len > 0) err[0] = '\0';
    deepcw_decoder *dec = (deepcw_decoder *)dc_calloc(1, sizeof(*dec), err, err_len);
    if (dec == NULL) {
        return NULL;
    }
    if (dc_metadata_load(metadata_path, &dec->meta, err, err_len) != 0) {
        free(dec);
        return NULL;
    }
    if (dc_model_load(model_path, &dec->meta, &dec->model, err, err_len) != 0) {
        free(dec);
        return NULL;
    }
    if (dc_spectrogram_init(&dec->spectrogram, &dec->meta, err, err_len) != 0) {
        dc_model_free(&dec->model);
        free(dec);
        return NULL;
    }
    if (dc_stitcher_init(&dec->stitcher, &dec->meta, err, err_len) != 0) {
        dc_spectrogram_free(&dec->spectrogram);
        dc_model_free(&dec->model);
        free(dec);
        return NULL;
    }
    dc_resampler_init(&dec->resampler, 0, dec->meta.sample_rate);
    dec->step_samples = (size_t)llround(STEP_SECONDS * (double)dec->meta.sample_rate);
    dec->next_step_end = (size_t)llround(MIN_PENDING_SECONDS *
                                         (double)dec->meta.sample_rate);
    return dec;
}

void deepcw_decoder_destroy(deepcw_decoder *dec) {
    if (dec == NULL) {
        return;
    }
    dc_resampler_free(&dec->resampler);
    dc_stitcher_free(&dec->stitcher);
    dc_spectrogram_free(&dec->spectrogram);
    dc_model_free(&dec->model);
    free(dec->ring);
    dc_string_free(&dec->transcript);
    free(dec);
}

void deepcw_decoder_reset(deepcw_decoder *dec) {
    if (dec == NULL) {
        return;
    }
    dc_stitcher_reset(&dec->stitcher);
    dc_resampler_free(&dec->resampler);
    dc_resampler_init(&dec->resampler, 0, dec->meta.sample_rate);
    dec->resampler_src_rate = 0;
    dec->resampler_channels = 0;
    dec->ring_start = 0;
    dec->ring_n = 0;
    dec->total_samples = 0;
    dec->next_step_end = (size_t)llround(MIN_PENDING_SECONDS *
                                         (double)dec->meta.sample_rate);
    dec->finalized = 0;
    dec->transcript.n = 0;
    if (dec->transcript.s != NULL) {
        dec->transcript.s[0] = '\0';
    }
}

void dc_decoder_print_model_info(const deepcw_decoder *dec, FILE *out) {
    dc_model_info(&dec->model, out);
}

const char *deepcw_transcript(const deepcw_decoder *dec) {
    if (dec == NULL || dec->transcript.s == NULL) {
        return "";
    }
    return dec->transcript.s;
}

int deepcw_feed(deepcw_decoder *dec, const float *interleaved, size_t frames,
                int source_rate, int channels, int final,
                deepcw_text_fn on_text, void *user,
                char *err, size_t err_len) {
    if (dec == NULL || source_rate <= 0 || channels <= 0) {
        dc_set_error(err, err_len, "invalid feed arguments");
        return -1;
    }
    if (dec->finalized) {
        dc_set_error(err, err_len, "stream is already finalized");
        return -1;
    }
    if (dec->resampler_src_rate == 0) {
        dec->resampler_src_rate = source_rate;
        dec->resampler_channels = channels;
        dc_resampler_free(&dec->resampler);
        dc_resampler_init(&dec->resampler, source_rate, dec->meta.sample_rate);
    } else if (dec->resampler_src_rate != source_rate ||
               dec->resampler_channels != channels) {
        dc_set_error(err, err_len,
                     "source rate and channel count must stay constant");
        return -1;
    }
    if (frames != 0 && interleaved == NULL) {
        dc_set_error(err, err_len, "null sample buffer");
        return -1;
    }
    if (frames > 0 && (size_t)channels > SIZE_MAX / frames) {
        dc_set_error(err, err_len, "sample count overflow");
        return -1;
    }

    float *mono = NULL;
    const float *mono_in = interleaved;
    if (channels == 1) {
        mono_in = interleaved;
    } else {
        mono = (float *)dc_malloc(frames * sizeof(float), err, err_len);
        if (mono == NULL) {
            return -1;
        }
        for (size_t i = 0; i < frames; i++) {
            float sum = 0.0f;
            for (int c = 0; c < channels; c++) {
                sum += interleaved[i * (size_t)channels + (size_t)c];
            }
            mono[i] = sum / (float)channels;
        }
        mono_in = mono;
    }

    DcFloats resampled = {0};
    int rc = dc_resampler_push(&dec->resampler, mono_in, frames, final,
                               &resampled, err, err_len);
    free(mono);
    if (rc != 0) {
        dc_floats_free(&resampled);
        return -1;
    }
    if (ring_append(dec, resampled.v, resampled.n, err, err_len) != 0) {
        dc_floats_free(&resampled);
        return -1;
    }
    dec->total_samples = dec->ring_start + dec->ring_n;
    dc_floats_free(&resampled);

    dec->on_text = on_text;
    dec->user = user;
    return pump(dec, final, err, err_len);
}

int deepcw_feed_pcm16(deepcw_decoder *dec, const int16_t *interleaved,
                      size_t frames, int source_rate, int channels, int final,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len) {
    if (frames != 0 && interleaved == NULL) {
        dc_set_error(err, err_len, "null PCM buffer");
        return -1;
    }
    if (frames > 0 && (size_t)channels > SIZE_MAX / frames) {
        dc_set_error(err, err_len, "sample count overflow");
        return -1;
    }
    size_t n = frames * (size_t)channels;
    float *samples = (float *)dc_malloc((n ? n : 1) * sizeof(float),
                                        err, err_len);
    if (samples == NULL) {
        return -1;
    }
    for (size_t i = 0; i < n; i++) {
        samples[i] = (float)interleaved[i] / 32768.0f;
    }
    int rc = deepcw_feed(dec, samples, frames, source_rate, channels, final,
                         on_text, user, err, err_len);
    free(samples);
    return rc;
}

int deepcw_decode_wav(deepcw_decoder *dec, const char *wav_path,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len) {
    if (dec == NULL) {
        dc_set_error(err, err_len, "null decoder");
        return -1;
    }
    DcWavReader reader;
    if (dc_wav_open(wav_path, &reader, err, err_len) != 0) {
        return -1;
    }
    int sample_rate = reader.sample_rate;
    float *chunk = (float *)dc_malloc(WAV_CHUNK_FRAMES * sizeof(float),
                                      err, err_len);
    if (chunk == NULL) {
        dc_wav_close(&reader);
        return -1;
    }
    for (;;) {
        size_t n = 0;
        if (dc_wav_read_frames(&reader, chunk, WAV_CHUNK_FRAMES, &n,
                               err, err_len) != 0) {
            free(chunk);
            dc_wav_close(&reader);
            return -1;
        }
        if (n == 0) {
            break;
        }
        if (deepcw_feed(dec, chunk, n, reader.sample_rate, 1, 0,
                        on_text, user, err, err_len) != 0) {
            free(chunk);
            dc_wav_close(&reader);
            return -1;
        }
        if (n < WAV_CHUNK_FRAMES) {
            break;
        }
    }
    dc_wav_close(&reader);
    free(chunk);
    return deepcw_feed(dec, NULL, 0, sample_rate, 1, 1,
                       on_text, user, err, err_len);
}
