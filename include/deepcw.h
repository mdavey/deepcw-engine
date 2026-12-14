#ifndef DEEPCW_H
#define DEEPCW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct deepcw_decoder deepcw_decoder;

/* Receives newly committed text. May be called multiple times per decode. */
typedef void (*deepcw_text_fn)(const char *text, void *user);

/*
 * Create a decoder from an ONNX model and its metadata JSON.
 * Returns NULL on failure and writes a message to err (if err_len > 0).
 */
deepcw_decoder *deepcw_decoder_create(const char *model_path,
                                      const char *metadata_path,
                                      char *err, size_t err_len);

void deepcw_decoder_destroy(deepcw_decoder *dec);

/* Reset stream state without reloading the model. */
void deepcw_decoder_reset(deepcw_decoder *dec);

/*
 * Decode a complete PCM WAV file. The file is read incrementally; text is
 * delivered through on_text as it is committed. Returns 0 on success.
 */
int deepcw_decode_wav(deepcw_decoder *dec, const char *wav_path,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len);

/*
 * Streaming input: interleaved float samples in [-1, 1] at source_rate Hz.
 * Feed as many chunks as needed, then call once more with final != 0.
 * channels must stay constant for the lifetime of a stream.
 */
int deepcw_feed(deepcw_decoder *dec,
                const float *interleaved, size_t frames,
                int source_rate, int channels, int final,
                deepcw_text_fn on_text, void *user,
                char *err, size_t err_len);

/* Convenience wrapper for interleaved signed 16-bit PCM. */
int deepcw_feed_pcm16(deepcw_decoder *dec,
                      const int16_t *interleaved, size_t frames,
                      int source_rate, int channels, int final,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len);

/* Accumulated transcript for the current stream. Never NULL. */
const char *deepcw_transcript(const deepcw_decoder *dec);

#ifdef __cplusplus
}
#endif

#endif /* DEEPCW_H */
