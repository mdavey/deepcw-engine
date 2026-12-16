# deepcw-engine

A self-contained C11 decoder for the [DeepCW](https://github.com/e04/web-deep-cw-decoder)
Morse-code model. It reads the ONNX model directly, runs the encoder without ONNX Runtime,
and turns PCM WAV audio into text.

The repository contains:

- `model.onnx` — the full 6-layer encoder (65 frequency bins, ~15 MB).
- `model_narrow.onnx` — a smaller 3-layer narrow-band encoder (~1.2 MB).
- A reusable library (`libdeepcw.a`) and a command-line decoder (`deepcw-decode`).
- Tests and small reference fixtures.

No third-party libraries are required. The C code uses only libc and libm.

## Requirements

- A C11 compiler (`cc`, `gcc`, or `clang`)
- GNU make
- The C standard library and libm

## Build

```bash
make
```

This produces:

```text
build/libdeepcw.a
build/libdeepcw.so
build/deepcw-decode
```

## Decode a WAV file

```bash
./build/deepcw-decode \
  --model model.onnx \
  --metadata model.onnx.json \
  --wav test.wav
```

The decoder prints committed text as it arrives and a final newline at the end.
Use the narrow model with its own metadata:

```bash
./build/deepcw-decode \
  --model model_narrow.onnx \
  --metadata model_narrow.onnx.json \
  --wav test_narrow.wav
```

The narrow model expects a tone near 800 Hz. The full model works well with tones
around 700 Hz.

Other options:

```bash
./build/deepcw-decode --help
./build/deepcw-decode --model-info --model model.onnx --metadata model.onnx.json
```

`--model-info` prints the detected architecture, frontend stages, and weight checksums.

## Audio input

The WAV reader accepts PCM files with 8, 16, or 32 bits per sample and any channel
count. Multi-channel input is downmixed to mono, then linearly resampled to the
metadata `sample_rate` (3200 Hz). Preparing the audio with `ffmpeg` is optional but
makes the input explicit:

```bash
ffmpeg -i input.wav -ac 1 -ar 3200 -sample_fmt s16 target.wav
```

## Live Python/Tk example

`example/` contains a small live decoder: PortAudio input, `libdeepcw.so` loaded
through `ctypes`, and a Tkinter window with a live 0–1600 Hz waterfall. It needs
only Python's standard library plus the PortAudio runtime. Build the engine,
then run it:

```bash
make
python3 example/deepcw_tk.py --list-devices
python3 example/deepcw_tk.py
```

See [`example/README.md`](example/README.md) for options and implementation notes.

## Library API

Include `include/deepcw.h` and link `build/libdeepcw.a` with `-lm`.

```c
#include "deepcw.h"
#include <stdio.h>

static void on_text(const char *text, void *user) {
    (void)user;
    fputs(text, stdout);
    fflush(stdout);
}

int main(void) {
    char err[512];
    deepcw_decoder *dec = deepcw_decoder_create("model.onnx",
                                                "model.onnx.json",
                                                err, sizeof(err));
    if (dec == NULL) {
        fprintf(stderr, "%s\n", err);
        return 1;
    }
    int rc = deepcw_decode_wav(dec, "test.wav", on_text, NULL, err, sizeof(err));
    if (rc != 0) {
        fprintf(stderr, "%s\n", err);
    }
    deepcw_decoder_destroy(dec);
    return rc != 0;
}
```

The full API is:

```c
deepcw_decoder *deepcw_decoder_create(const char *model_path,
                                      const char *metadata_path,
                                      char *err, size_t err_len);
void deepcw_decoder_destroy(deepcw_decoder *dec);
void deepcw_decoder_reset(deepcw_decoder *dec);

int deepcw_decode_wav(deepcw_decoder *dec, const char *wav_path,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len);

int deepcw_feed(deepcw_decoder *dec,
                const float *interleaved, size_t frames,
                int source_rate, int channels, int final,
                deepcw_text_fn on_text, void *user,
                char *err, size_t err_len);

int deepcw_feed_pcm16(deepcw_decoder *dec,
                      const int16_t *interleaved, size_t frames,
                      int source_rate, int channels, int final,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len);

const char *deepcw_transcript(const deepcw_decoder *dec);
```

### Streaming

`deepcw_feed` and `deepcw_feed_pcm16` accept interleaved samples at any source rate.
The decoder keeps a bounded audio history and emits text as windows are committed.
`source_rate` and `channels` must stay constant for a stream. Finish with a call where
`final` is nonzero:

```c
/* Feed chunks as they arrive, then: */
deepcw_feed_pcm16(dec, NULL, 0, 16000, 1, 1, on_text, NULL, err, sizeof(err));
```

Call `deepcw_decoder_reset()` to reuse a decoder for a new stream without reloading
the model. A decoder instance is single-threaded; separate instances are independent.

## Tests

```bash
make test
```

The test suite covers:

- FFT, spectrogram, WAV reading, and streaming resampling.
- Architecture binding and forward-pass parity against ONNX Runtime fixtures.
- End-to-end decoding for both models.
- 8/16/32-bit WAVs, mono/stereo, and 8 kHz / 44.1 kHz / 48 kHz inputs.
- Chunked streaming versus whole-file decoding.
- Long messages that cross several 12-second stitch windows.
- Clean, noisy, and narrow-band (800 Hz) long messages.
- Malformed WAV, ONNX, and JSON input.

Run the sanitizer build with:

```bash
make asan
```

## Benchmark

`make bench` builds a separate benchmark binary with stage timers and prints
medians over repeated decodes of a WAV file:

```bash
make bench
make bench BENCH_ARGS="--runs 10 --model model_narrow.onnx \
  --metadata model_narrow.onnx.json \
  --wav tests/fixtures/message_800_3200_narrow16.wav"
```

The benchmark measures model load, total decode, and the spectrogram, model
forward, and stitcher stages. Set `DEEPCW_SIMD=scalar`, `avx2`, or `avx512` to
force a linear-layer path (used by the tests and for benchmarking each path).
See
[`references/perf-baseline.md`](references/perf-baseline.md) for the recorded
baseline and profiling notes.

## Performance

Everything is still **plain C11 on the CPU** — only libc and libm, no GPU, no
BLAS, no ONNX Runtime, and no third-party libraries. The SIMD kernels are
runtime-dispatched fast paths (`__builtin_cpu_supports`) with a portable C
fallback, so the same source runs on non-x86 or older CPUs.

The optimisations were driven by `perf` profiling, keeping output bit-identical
to the previous implementation wherever possible (softmax vector sums and the
polynomial exp differ by ~1 ulp):

- **`linear_nt`**: transposed/blocked access pattern (4 tokens × 16 outputs)
  with SSE2-auto-vectorised C, AVX2 and AVX-512 kernels.
- **`conv2d`**: channels-last padded activations and pre-transposed weights,
  eliminating inner-loop bounds branches and enabling vectorised/tiled kernels.
- **`linear_nn`**: weights transposed at model load (`[K][N]`) and blocked
  instruction kernels.
- **`attention_forward`**: pre-scaled Q, transposed K and gathered V layouts,
  then vectorised QK score, softmax and P·V kernels.
- **`expf`**: vectorised degree-6 Cephes exp for SiLU (FFN/conv module), GLU
  gates and attention softmax.

Median decode times (10 runs, pinned CPU 2, gcc 16.2.1, `-O2`, AMD Ryzen AI
Max+ 395):

| Stage | Full model (25 s WAV) | Narrow model (~12 s WAV) |
|---|---:|---:|
| Original scalar C | 10370 ms | 184 ms |
| `linear_nt` SIMD | 4247 ms | 113 ms |
| `conv2d` channels-last SIMD | 2863 ms | 109 ms |
| `linear_nn` transposed SIMD | 1622 ms | 88 ms |
| `attention_forward` SIMD | 802 ms | 35 ms |
| Vector `exp` | **701 ms** | **26 ms** |
| **Overall speedup** | **14.8×** | **7.2×** |

That is roughly 35× real-time for the full model and 470× for the narrow model.
An AVX2-only path decodes the same full-model file in ~1.0 s and the portable C
fallback in ~1.9 s. Note that these timings are machine- and compiler-dependent;
use `make bench` and interleaved A/B runs on the same machine to track changes.

## Synthetic corpora and decoder comparison

The repository includes a small CW synthesizer for building test corpora. It adds
realistic keying jitter, raised-cosine tone edges, optional tuning error, QSB fading,
and noise at a chosen SNR. It supports the characters in the model metadata: A-Z,
0-9, comma, period, slash, question mark, and space. The corpus tools need Python 3
with NumPy; the reference decoder additionally needs `onnxruntime`.

Generate a corpus and score the C decoder against its manifest:

```bash
python3 tools/gen_morse_corpus.py --out /tmp/cw-corpus \
  --text "CQ CQ DE N0CALL K" \
  --text "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG" \
  --wpm 15:30 --tone-hz 600:800 --snr-db 6:30 --variants 4

python3 tools/score_corpus.py --corpus /tmp/cw-corpus
```

`score_corpus.py` reports per-file transcripts, character error rate, and word error
rate. Use `--jobs N` to decode several files in parallel. Add `--require-exact` to
make any transcript mismatch fail, which is useful in CI. Use `--max-cer` or
`--max-wer` for a tolerance instead. Re-run the generator with `--append` to add
more conditions to the same corpus and manifest.

To compare the C decoder with the original Python/ONNX Runtime reference, use a
Python environment that has `numpy` and `onnxruntime`:

```bash
python3 -m venv /tmp/deepcw-oracle
/tmp/deepcw-oracle/bin/pip install numpy onnxruntime
/tmp/deepcw-oracle/bin/python tools/score_corpus.py \
  --corpus /tmp/cw-corpus \
  --reference tools/reference_decode.py
```

The reference script and the corpus generator are development tools. They are not
built, installed, or required to run the C decoder or `make test`. The A/B baseline
for the 214-file synthetic corpus is in
[`references/corpus-baseline.md`](references/corpus-baseline.md).

Practical SDR notes:

- The full model listens from 400 Hz to 1200 Hz; centre the CW tone near 700 Hz.
- The narrow model listens from 787.5 Hz to 812.5 Hz; centre it near 800 Hz.
- If you can see the tone in a waterfall, adjust the SDR tuning or the audio offset
  until it sits in the model's band. Off-frequency audio is the most common reason a
  clean signal decodes as garbage or as nothing at all.
- Record mono or stereo PCM WAV. The reader accepts 8/16/32-bit PCM `WAVE_FORMAT_PCM`
  and downmixes to mono; convert other formats first, for example:
  `ffmpeg -i input.wav -ac 1 -ar 3200 -sample_fmt s16 target.wav`.
- Avoid clipping. A weak but clean signal decodes better than a loud, distorted one.
- AGC pumping and very sharp receiver filters can smear CW keying. If decoding is
  marginal, widen the filter slightly and reduce RF/audio gain.

## Development reference generator

`tools/gen_reference.py` regenerates `tests/fixtures/`. It is a development-only
oracle and needs Python with `numpy` and `onnxruntime`. It reuses
`tools/morse_audio.py`, the same synthesizer used by `tools/gen_morse_corpus.py`.
None of these tools is built, installed, or required to run the C decoder:

- `tools/morse_audio.py` — CW synthesis and WAV helpers (NumPy only).
- `tools/gen_morse_corpus.py` — generate a corpus plus ground-truth manifest.
- `tools/score_corpus.py` — decode a corpus and report CER/WER.
- `tools/reference_decode.py` — original Python/ONNX Runtime decoder, for comparison.

## Implementation notes

See [`references/c-port-notes.md`](references/c-port-notes.md) for the ONNX field map,
the validated model architecture, and known limitations.

## AI Disclaimer

This project was created with the assistance of LLMs.

## License

MIT. See [LICENSE](LICENSE).
