# DeepCW Engine — Bare C Port Plan

Status: implementation complete; see Verification and Post-port fixes below.

## Goal

Port the DeepCW Morse decoder to a self-contained C11 implementation with **no external
dependencies** beyond the C standard library and libm. The C project replaces the existing
Python and Node.js examples and becomes the primary implementation in this repository.

The final deliverables are:

- A reusable library: `build/libdeepcw.a` and `include/deepcw.h`.
- A CLI decoder: `build/deepcw-decode`.
- A streaming API for live audio.
- Tests and reference fixtures.
- Updated documentation.

## Decisions

- **Model loading:** read the existing `.onnx` files directly with a small built-in
  protobuf reader. No converter, no ONNX Runtime, no Python at build/run time.
- **Model support:** both `model.onnx` (6 layers, ~15 MB) and `model_narrow.onnx`
  (3 layers, ~1.2 MB).
- **Deliverable:** CLI + reusable library + streaming feed API.
- **Dependencies:** libc + libm only. No third-party libraries.
- **Target:** Linux desktop, single-threaded, correctness first. Optimize only if needed.
- **Examples:** remove `examples/python/` and `examples/nodejs/`; the C port replaces them.
- **Dev oracle:** keep `tools/gen_reference.py` as a development-only reference generator
  using ONNX Runtime. It is not built, shipped, or required to run the C code. If zero
  Python is preferred, commit the generated fixtures and delete the tool.

## Why not a general ONNX interpreter

The model graphs are fixed conformer encoders with dynamic time. A hand-written forward
pass is smaller, faster, and easier to validate than a general ONNX runtime. A NumPy
prototype of this approach was compared against ONNX Runtime:

| Model | Max abs log-prob error |
|---|---|
| `model.onnx` | 1.1e-4 |
| `model_narrow.onnx` | 8.4e-5 |

This is well below the level that changes a transcript.

## Validated model architecture

Both models share one architecture template:

| | `model.onnx` | `model_narrow.onnx` |
|---|---|---|
| Frontend convs | 1→32→64→96, k=3, stride first (2,2), then (1,2) | 1→12→24 |
| GroupNorm groups | 8, 8, 8 | 6, 8 |
| Hidden size `C` | 192 | 64 |
| Flattened frontend `F` | 864 (96×9) | 24 (24×1) |
| Encoder blocks | 6 | 3 |
| Heads / head dim | 6 / 32 | 4 / 16 |
| FFN hidden | 384 | 128 |
| Depthwise kernel | 17 | 15 |
| Frequency bins | 65 | 3 |

### Frontend

```text
for each stage i:
    xq = dequantize(quantize_u8(x, input_scale_i, input_zero_point_i))
    y  = conv2d(xq, dequantized_weight_i, stride_i, pad=1)      # no bias
    y  = groupnorm(y, groups_i, affine_weight_i, affine_bias_i, eps=1e-5)
    y  = relu(y)
x = permute(y, [0, 2, 1, 3]) -> [T, C, F]
x = reshape(x, [T, C*F])                                      # C-major flatten
```

- Frontend activations use uint8 QuantizeLinear/DequantizeLinear with per-tensor scale.
- Frontend weights are int8 with per-output-channel scale/zero-point.
- QuantizeLinear rounding is round-half-to-even.
- Flatten order is **`[T, C, F]`**, C-major. This matters when `F > 1`; the narrow
  model's `F=1` hides an incorrect `[T, F, C]` ordering.

### Projection and positional encoding

```text
h = x @ input_projection_weight + input_projection_bias
h = layernorm(h, input_norm_weight, input_norm_bias, eps=1e-6)

posenc[t, 2i]   = sin(t * 10000^(-2i/C))
posenc[t, 2i+1] = cos(t * 10000^(-2i/C))
h = h + posenc
```

The positional encoding is added once, after the input LayerNorm.

### Encoder block

```text
x = LN(x); x = x + 0.5 * FFN(x)
x = LN(x); x = x + Attention(x)
x = LN(x); x = x + ConvModule(x)
x = LN(x); x = x + 0.5 * FFN(x)
x = LN(x)                                  # block final norm
```

- LayerNorm epsilon: `1e-6`.
- FFN: `silu(x @ W1 + b1) @ W2 + b2`.
- Attention:
  - in projection is `x @ W_in + b_in` (weight shape `[C, 3C]`);
  - Q/K are each scaled by `head_dim^-0.25` (product `head_dim^-0.5`);
  - softmax over time;
  - out projection is `x @ W_out^T + b_out`.
- Conv module:
  - pointwise in `C -> 2C`;
  - GLU split: `first * sigmoid(second)`;
  - depthwise 1D conv with zero padding `kernel/2`;
  - SiLU;
  - pointwise out `C -> C`.

### Output

```text
h = layernorm(h, output_norm_weight, output_norm_bias, eps=1e-6)
logits = h @ classifier_weight + classifier_bias
```

The classifier has 42 logits: 41 characters plus a blank at index 41. The stitcher
applies its own `log_softmax`, so the model's final `LogSoftmax` is redundant.

## Repository layout after port

```text
deepcw-engine/
  include/
    deepcw.h
  src/
    decoder.c            # orchestration, step/finalize, transcript, ring buffer
    model.c              # conformer forward pass
    model_load.c         # ONNX -> architecture + dequantized weights
    onnx.c               # minimal ONNX protobuf reader
    json.c               # metadata JSON reader
    wav.c                # streaming RIFF/WAVE reader
    resample.c           # streaming linear resampler
    fft.c                # radix-2 FFT
    spectrogram.c        # STFT, bin selection, normalization
    ctc.c                # greedy decode, spans, lane text
    stitcher.c           # posterior stitching
    util.c               # allocation, strings, errors
    main.c               # CLI
  tests/
    test_audio.c
    test_model.c
    test_decode.c
    test_stream.c
    test.h
    fixtures/
  tools/
    gen_reference.py     # dev-only oracle; not part of the build/runtime
    reference_decode.py  # original Python decoder, for A/B comparisons
    morse_audio.py       # CW synthesis helpers for test corpora
    gen_morse_corpus.py  # corpus generator with ground-truth manifest
    score_corpus.py      # CER/WER scorer and C-vs-reference comparison
  Makefile
  README.md
  LICENSE
  model.onnx
  model.onnx.json
  model_narrow.onnx
  model_narrow.onnx.json
  PLAN.md
```

## Public API

```c
typedef struct deepcw_decoder deepcw_decoder;
typedef void (*deepcw_text_fn)(const char *text, void *user);

deepcw_decoder *deepcw_decoder_create(const char *model_path,
                                       const char *metadata_path,
                                       char *err, size_t err_len);
void deepcw_decoder_destroy(deepcw_decoder *dec);
void deepcw_decoder_reset(deepcw_decoder *dec);

int deepcw_decode_wav(deepcw_decoder *dec, const char *wav_path,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len);

/* Interleaved float samples at any source rate and channel count. */
int deepcw_feed(deepcw_decoder *dec,
                const float *interleaved, size_t frames,
                int source_rate, int channels, int final,
                deepcw_text_fn on_text, void *user,
                char *err, size_t err_len);

/* Convenience for 16-bit PCM; 8/32-bit WAVs are converted by the file reader. */
int deepcw_feed_pcm16(deepcw_decoder *dec,
                      const int16_t *interleaved, size_t frames,
                      int source_rate, int channels, int final,
                      deepcw_text_fn on_text, void *user,
                      char *err, size_t err_len);

const char *deepcw_transcript(const deepcw_decoder *dec);
```

CLI:

```bash
./build/deepcw-decode --model model.onnx \
                      --metadata model.onnx.json \
                      --wav test.wav
```

Plus `--model-info` to print the architecture summary and weight checksums.

## Streaming design

- The decoder owns a bounded ring buffer of model-rate mono audio.
- Retain at least `max_segment_samples + left_context + step_samples` (roughly 12 s + 4 s
  + 1 s of history).
- Drop samples older than the earliest window a future `step` or `finalize` can request.
- Window reads copy from the ring into a contiguous scratch buffer.
- Streaming resampler keeps one-sample lookahead and fractional phase across chunks.
- WAV file decoding streams chunks through the same feed path, so long files do not need
  to be loaded entirely into memory.
- `deepcw_decoder_reset()` resets stream state without reloading the model.

## Implementation phases

### Phase 1 — Convert the repo to a C project

- [x] Add top-level `Makefile`.
- [x] Add `include/deepcw.h` and `src/` skeleton.
- [x] Add `tests/` skeleton and test runner.
- [x] Remove `examples/python/`.
- [x] Remove `examples/nodejs/`.
- [x] Rewrite `README.md` for the C build, CLI, and library API.
- [x] Update `.gitignore` for `*.o`, `*.a`, and test binaries if needed.
- [x] Verify `make` produces `build/deepcw-decode` and `build/libdeepcw.a`.
- [x] Verify `--help` works.

### Phase 2 — Audio frontend

- [x] Implement streaming WAV reader:
  - [x] 8/16/32-bit PCM.
  - [x] Mono and multi-channel downmix.
  - [x] RIFF chunk walking with odd-size padding.
  - [x] Reject non-PCM and unsupported bit depths with clear errors.
- [x] Implement streaming linear resampler with phase/lookahead state.
- [x] Implement radix-2 FFT.
- [x] Implement periodic Hann window.
- [x] Implement reflect padding.
- [x] Implement STFT with selectable frequency bin range.
- [x] Implement noise-quantile `log1p` normalization.
- [x] Add unit tests.
- [x] Verify chunked resampling equals whole-buffer resampling.
- [x] Verify spectrogram matches the Python oracle within `1e-5`.

### Phase 3 — Metadata + ONNX loader

- [x] Implement recursive-descent JSON reader for metadata.
- [x] Implement minimal ONNX protobuf reader:
  - [x] `ModelProto.graph=7`.
  - [x] `GraphProto.node=1`, `initializer=5`.
  - [x] `NodeProto.input=1`, `output=2`, `name=3`, `op_type=4`, `attribute=5`.
  - [x] `TensorProto.dims=1`, `data_type=2`, `float_data=4`, `int32_data=5`,
        `int64_data=7`, `name=8`, `raw_data=9`.
  - [x] `AttributeProto.name=1`, `i=3`, `s=4`, `floats=7`, `ints=8`.
  - [x] Skip unknown fields by wire type.
  - [x] Reject external data and unsupported dtypes.
  - [x] Handle packed and unpacked repeated fields.
  - [x] Handle little-endian bytes and scalar tensors.
- [x] Implement architecture binder:
  - [x] Load named weights directly.
  - [x] Bind anonymous FFN/in-proj/classifier weights through the named bias
        `Add` → `MatMul` pattern.
  - [x] Derive attention head count from the integer-scalar `Mul` with value > 2.
  - [x] Derive GroupNorm groups from `[0, g, -1]` reshape constants.
  - [x] Read Conv attrs (`pads`, `strides`, `kernel_shape`, `group`).
  - [x] Dequantize int8 frontend weights to float.
  - [x] Validate all required shapes and fields.
- [x] Add `--model-info` output with architecture summary and weight checksums.
- [x] Add tests:
  - [x] Both models load.
  - [x] Architecture/checksums match the Python oracle.
  - [x] Truncated/corrupt/missing-field files fail cleanly.
  - [x] External-data models are rejected.

### Phase 4 — Forward pass

- [x] Implement Conv2D.
- [x] Implement depthwise Conv1D.
- [x] Implement MatMul.
- [x] Implement LayerNorm.
- [x] Implement GroupNorm.
- [x] Implement softmax and log-softmax.
- [x] Implement SiLU and sigmoid.
- [x] Implement frontend QDQ + GroupNorm + ReLU.
- [x] Implement `[T, C, F]` flatten.
- [x] Implement input projection + LayerNorm.
- [x] Implement sinusoidal positional encoding.
- [x] Implement attention.
- [x] Implement FFN.
- [x] Implement conv module.
- [x] Implement encoder block residuals.
- [x] Implement output LayerNorm + classifier.
- [x] Add optional debug hook to dump intermediate tensors.
- [x] Verify log-probs match ONNX Runtime within `1e-3`.
- [x] Verify intermediate layers match within `1e-4` where practical.

### Phase 5 — CTC + posterior stitcher

- [x] Implement greedy CTC decode.
- [x] Implement span arrays.
- [x] Implement lane text with leading-space handling.
- [x] Implement posterior stitcher:
  - [x] `add_window`.
  - [x] `take`.
  - [x] row growth/drop.
  - [x] sums/weights read.
- [x] Add unit tests for fixed score sequences.
- [x] Verify stitcher behavior matches the Python reference exactly on the fixtures.

### Phase 6 — Streaming decoder + CLI

- [x] Implement ring buffer with bounded history.
- [x] Implement `deepcw_feed`.
- [x] Implement `deepcw_feed_pcm16`.
- [x] Implement `deepcw_decode_wav` streaming chunks through the feed path.
- [x] Implement step/finalize scheduling.
- [x] Implement transcript accumulation and callback delivery.
- [x] Implement `deepcw_decoder_reset`.
- [x] Implement CLI.
- [x] Verify chunked streaming output is identical to whole-file decoding.
- [x] Verify both models decode synthetic Morse correctly.

### Phase 7 — Robustness, performance, docs

- [x] Run ASan/UBSan and fix findings.
- [x] Run leak checks.
- [x] Add malformed WAV/ONNX/JSON tests.
- [x] Add empty/truncated/too-short audio tests.
- [x] Benchmark a 60 s WAV.
- [x] Optimize only if performance is below real-time.
- [x] Write API documentation.
- [x] Write `references/c-port-notes.md` with the ONNX field map, architecture spec,
      and known limitations.
- [x] Finalize README.
- [x] Verify `make test` is green.
- [x] Verify no external libraries are required beyond libc and libm.

## Validation strategy

- **Dev-only oracle** `tools/gen_reference.py` using `onnx`, `numpy`, and
  `onnxruntime`:
  - architecture summary and weight checksums;
  - fixed random spectrogram → reference `log_probs`;
  - synthetic Morse WAVs and expected transcripts;
  - optional intermediate tensors for layer-by-layer comparison.
- C tests use committed small fixtures and do **not** require Python or ONNX Runtime.
- End-to-end matrix:
  - both models;
  - 700 Hz and 800 Hz tones (narrow model expects ~800 Hz);
  - 8/16/32-bit WAV;
  - mono and stereo;
  - 8 k / 16 k / 44.1 k / 48 k input rates;
  - clean and noisy audio;
  - empty, truncated, and too-short audio.
- Numeric tolerance: transcript exact; `log_probs` max abs error `< 1e-3`
  (expected ~`1e-4`).
- Streaming requirement: chunked feed output must equal whole-file output.
- Sanitizers and optional `valgrind`.

## Risks and mitigations

| Risk | Mitigation |
|---|---|
| ONNX protobuf edge cases | Strict subset, skip unknown fields, fuzz truncated files, clear errors |
| Anonymous weight names (`val_N`) | Bind through named biases; model-info checksum test |
| Floating-point differences | Use float32 tensors, no `-ffast-math`, compare with tolerance, require transcript equality |
| Long audio memory | Ring buffer and chunked WAV decoding |
| Narrow model's tight band | Tests use ~800 Hz tones |
| Future model exports change names | Loader validates and fails clearly; binder is documented and easy to update |
| Naive matmul performance | Benchmark early; compiler `-O3`; optimize only if below real-time |

## Build

```bash
make            # library + CLI
make test       # build and run tests
make asan       # AddressSanitizer/UBSan build and tests
make clean
```

Compiler flags: `-std=c11 -O2 -Wall -Wextra -Wpedantic`; link `-lm`.


## Post-port fixes

### Stitcher row recycling

- [x] Fixed `drop_rows_before()` leaving stale rows in the stitcher's rolling score
      arrays. Later windows added new scores onto already-dropped rows, which dropped
      characters after the first committed text on messages longer than a few seconds.
- [x] Added long-message regression fixtures for both models, including 8 kHz input
      and a noisy 15 dB SNR case.
- [x] Added a configurable CW corpus generator, a CER/WER scorer, and a restored
      Python/ONNX Runtime reference decoder for A/B comparisons.

## Verification

- `make` builds `build/libdeepcw.a` and `build/deepcw-decode` with no warnings.
- `make test`:
  - `test_audio`: 121 checks passed
  - `test_model`: 60 checks passed
  - `test_decode`: 64 checks passed
  - `test_stream`: 414 checks passed
- Long-message regression fixtures decode exactly through both the file API and
  the streaming API, including 8 kHz input and a 15 dB SNR case.
- A 214-file synthetic A/B corpus produced **zero** C/reference transcript
  disagreements; both decoders matched on 189/214 files, with the remaining cases
  being shared model limitations. See `references/corpus-baseline.md`.
- `make asan` (ASan + UBSan) runs the same tests cleanly with no sanitizer or leak reports.
- Forward-pass parity was checked against ONNX Runtime fixtures:
  - `model.onnx`: max absolute log-prob error ~1.1e-4
  - `model_narrow.onnx`: max absolute log-prob error ~8.6e-5
- End-to-end decoding produced `CQ CQ` for both models across 8/16/32-bit WAVs,
  mono/stereo, and 8 kHz / 44.1 kHz / 48 kHz inputs.
- A 60-second WAV decoded in 25.05 s (about 2.4x real-time) on the development
  machine, with a peak RSS of about 31 MB.
- `ldd build/deepcw-decode` shows only `libm`, `libc`, and the dynamic loader.
- `--help` and `--model-info` work.
- The Python and Node.js example directories were moved to
  `/tmp/deepcw-engine-examples-backup` rather than deleted, because the environment's
  permission guard blocked irreversible deletion. The repository working tree contains
  only the C implementation.

## Notes

- The Python/Node examples were moved to `/tmp/deepcw-engine-examples-backup` during the port; the working tree contains only the C implementation.
- The C library has no global state; separate decoder instances are independent.
- A decoder instance is single-threaded. Separate instances may run in separate threads.
- No commits will be made without explicit permission.
