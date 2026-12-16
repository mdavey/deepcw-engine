# Performance baseline

Date: 2026-12-17
Commit: 7d56bec (plus `make bench` harness), updated after the `linear_nt`
SIMD change.

## Current baseline (after vector `exp`)

Vectorised polynomial `exp` (Cephes, ~1 ulp) used for SiLU (FFN and conv
module), GLU gates, and attention softmax; scalar `expf` fallback. Same host,
flags, and pinned CPU 2, 10 runs:

### Full model

`--model model.onnx --metadata model.onnx.json --wav tests/fixtures/message_700_3200_mono16.wav`

| Metric | After attention | After vector exp | Change |
|---|---:|---:|---:|
| load | 2.93 ms | 3.00 ms | — |
| decode | 802.09 ms | **700.73 ms** | 1.14× faster |
| spectrogram | 45.59 ms | 45.83 ms | — |
| model forward | 754.59 ms | 653.42 ms | 1.15× faster |
| stitcher | 1.88 ms | 1.86 ms | — |

Per-ISA decode (3 runs): scalar/C 1942 ms, AVX2 1025 ms, AVX-512 693 ms.
Overall: 10370 ms original → **701 ms (14.8×)**.

### Narrow model

`--model model_narrow.onnx --metadata model_narrow.onnx.json --wav tests/fixtures/message_800_3200_narrow16.wav`

| Metric | After attention | After vector exp | Change |
|---|---:|---:|---:|
| decode | 35.29 ms | **25.60 ms** | 1.38× faster |
| spectrogram | 5.76 ms | 5.81 ms | — |
| model forward | 28.73 ms | 19.01 ms | 1.51× faster |
| stitcher | 0.72 ms | 0.73 ms | — |

### Hardware counters (full model, 1 run)

| Counter | Before vector exp | After vector exp |
|---|---:|---:|
| cycles | 4.18e9 | 3.63e9 |
| instructions | 15.54e9 | 12.44e9 |
| IPC | 3.72 | 3.43 |
| branches | 1.84e9 | 1.44e9 |
| branch-misses | 6.84e6 (0.17%) | 6.53e6 (0.18%) |
| L1 dcache loads | 6.20e9 | 5.09e9 |
| L1 dcache load misses | 0.85e9 (13.8%) | 0.85e9 (16.8%) |

No-inline profile now: `linear_nt_avx512` 29.1%, `conv2d_avx512` 18.7%,
`linear_nn_avx512` 10.9%, `dot_nt` 7.0%, `conv_module_forward` 5.7%,
`layernorm_rows` 4.8%, `attention_qk_avx512` 3.2%, `exp_avx512_ps` 2.2%.

## After `attention_forward` SIMD

Attention QK/PV use pre-laid-out scaled Q / transposed K / gathered V and
4-row blocked C, AVX2, and AVX-512 kernels; softmax max/sum/scale is vectorised
(expf stays scalar). Same host, flags, and pinned CPU 2, 10 runs:

### Full model

`--model model.onnx --metadata model.onnx.json --wav tests/fixtures/message_700_3200_mono16.wav`

| Metric | After `linear_nn` | After attention | Change |
|---|---:|---:|---:|
| load | 2.96 ms | 2.93 ms | — |
| decode | 1621.67 ms | **802.09 ms** | 2.02× faster |
| spectrogram | 44.48 ms | 45.59 ms | — |
| model forward | 1574.73 ms | 754.59 ms | 2.09× faster |
| stitcher | 1.87 ms | 1.88 ms | — |
| windows | 26 | 26 | |

Per-ISA decode (3 runs): scalar/C 1940 ms, AVX2 1115 ms, AVX-512 799 ms.
Overall: 10370 ms original → **802 ms (12.9×)**.

### Narrow model

`--model model_narrow.onnx --metadata model_narrow.onnx.json --wav tests/fixtures/message_800_3200_narrow16.wav`

| Metric | After `linear_nn` | After attention | Change |
|---|---:|---:|---:|
| load | 0.31 ms | 0.30 ms | — |
| decode | 87.95 ms | **35.29 ms** | 2.49× faster |
| spectrogram | 5.80 ms | 5.76 ms | — |
| model forward | 81.38 ms | 28.73 ms | 2.83× faster |
| stitcher | 0.71 ms | 0.72 ms | — |

### Hardware counters (full model, 1 run)

| Counter | Before attention | After attention |
|---|---:|---:|
| cycles | 8.30e9 | 4.18e9 |
| instructions | 32.04e9 | 15.54e9 |
| IPC | 3.86 | 3.72 |
| branches | 3.73e9 | 1.84e9 |
| branch-misses | 13.24e6 (0.36%) | 6.84e6 (0.17%) |
| L1 dcache loads | 11.36e9 | 6.20e9 |
| L1 dcache load misses | 2.40e9 (21.1%) | 0.85e9 (13.8%) |

No-inline profile now: `linear_nt_avx512` 23.3%, `conv2d_avx512` 15.4%,
`expf` 10.7%, `linear_nn_avx512` 9.2%, `conv_module_forward` 6.1%, `dot_nt`
6.0%, `layernorm_rows` 3.7%, attention kernels ~7% combined.

## After `linear_nn` SIMD

Transposed `linear_nn` weights (`out_proj_wt`, `pw1_wt`, `pw2_wt` stored at
model load) with 4-token blocked C/AVX2/AVX-512 kernels; bit-identical output.
Same host, flags, and pinned CPU 2, 10 runs:

### Full model

`--model model.onnx --metadata model.onnx.json --wav tests/fixtures/message_700_3200_mono16.wav`

| Metric | After `conv2d` | After `linear_nn` | Change |
|---|---:|---:|---:|
| load | 1.76 ms | 2.96 ms | +weight transposes |
| decode | 2863.07 ms | **1621.67 ms** | 1.77× faster |
| spectrogram | 44.36 ms | 44.48 ms | — |
| model forward | 2816.52 ms | 1574.73 ms | 1.79× faster |
| stitcher | 1.87 ms | 1.87 ms | — |
| windows | 26 | 26 | |

Per-ISA decode (3 runs): scalar/C 2376 ms, AVX2 1879 ms, AVX-512 1630 ms.

### Narrow model

`--model model_narrow.onnx --metadata model_narrow.onnx.json --wav tests/fixtures/message_800_3200_narrow16.wav`

| Metric | After `conv2d` | After `linear_nn` | Change |
|---|---:|---:|---:|
| load | 0.32 ms | 0.31 ms | — |
| decode | 109.04 ms | **87.95 ms** | 1.24× faster |
| spectrogram | 5.93 ms | 5.80 ms | — |
| model forward | 102.36 ms | 81.38 ms | 1.26× faster |
| stitcher | 0.74 ms | 0.71 ms | — |

### Hardware counters (full model, 1 run)

| Counter | Before `linear_nn` | After `linear_nn` |
|---|---:|---:|
| cycles | 14.78e9 | 8.30e9 |
| instructions | 49.82e9 | 32.04e9 |
| IPC | 3.37 | 3.86 |
| branches | 4.97e9 | 3.73e9 |
| branch-misses | 12.84e6 (0.26%) | 13.24e6 (0.36%) |
| L1 dcache loads | 13.43e9 | 11.36e9 |
| L1 dcache load misses | 2.43e9 (18.1%) | 2.40e9 (21.1%) |

No-inline profile now: `attention_forward` 48.9%, `linear_nt_avx512` 12.6%,
`expf` 8.5%, `conv2d_avx512` 8.1%, `linear_nn_avx512` 5.1%, `dot_nt` 3.2%,
`conv_module_forward` 2.8%.

## After `conv2d` SIMD

Channels-last `conv2d` with weights transposed at model load, 8-pixel tiled
AVX-512/AVX2 kernels, and a channels-last C fallback; all paths bit-identical.
Same host, flags, and pinned CPU 2, 10 runs:

### Full model

`--model model.onnx --metadata model.onnx.json --wav tests/fixtures/message_700_3200_mono16.wav`

| Metric | After `linear_nt` | After `conv2d` | Change |
|---|---:|---:|---:|
| load | 2.41 ms | 1.76 ms | — |
| decode | 4246.80 ms | **2863.07 ms** | 1.48× faster |
| spectrogram | 43.78 ms | 44.36 ms | — |
| model forward | 4200.95 ms | 2816.52 ms | 1.49× faster |
| stitcher | 1.85 ms | 1.87 ms | — |
| windows | 26 | 26 | |

Per-ISA decode (3 runs): scalar/C 3470 ms, AVX2 3073 ms, AVX-512 2868 ms.

### Narrow model

`--model model_narrow.onnx --metadata model_narrow.onnx.json --wav tests/fixtures/message_800_3200_narrow16.wav`

| Metric | After `linear_nt` | After `conv2d` | Change |
|---|---:|---:|---:|
| load | 0.25 ms | 0.32 ms | — |
| decode | 112.90 ms | **109.04 ms** | 1.04× faster |
| spectrogram | 5.78 ms | 5.93 ms | — |
| model forward | 106.35 ms | 102.36 ms | 1.04× faster |
| stitcher | 0.72 ms | 0.74 ms | — |

Narrow frontend has small channel counts (12/24) so it mostly stays on the C
fallback/AVX2 path; negligible impact.

### Hardware counters (full model, 1 run)

| Counter | Before `conv2d` | After `conv2d` |
|---|---:|---:|
| cycles | 21.62e9 | 14.78e9 |
| instructions | 115.58e9 | 49.82e9 |
| IPC | 5.35 | 3.37 |
| branches | 18.90e9 | 4.97e9 |
| branch-misses | 14.63e6 (0.077%) | 12.84e6 (0.26%) |
| L1 dcache loads | 25.87e9 | 13.43e9 |
| L1 dcache load misses | 2.41e9 (9.3%) | 2.43e9 (18.1%) |

No-inline profile now: `linear_nn` 47.1%, `attention_forward` 27.5%,
`linear_nt_avx512` 7.3%, `conv2d_avx512` 4.3%, `expf` 4.2%,
`conv_module_forward` 1.7%.

## After `linear_nt` SIMD

Runtime-dispatched 4-token × 4-output blocked `linear_nt` (AVX-512 `t4n16`,
AVX2 `t4n8`, portable C fallback); all paths bit-identical. Same host, flags,
and pinned CPU 2, 10 runs:

### Full model

`--model model.onnx --metadata model.onnx.json --wav tests/fixtures/message_700_3200_mono16.wav`

| Metric | Before | After | Change |
|---|---:|---:|---:|
| load | 2.32 ms | 2.41 ms | — |
| decode | 10370.17 ms | **4246.80 ms** | 2.44× faster |
| spectrogram | 43.59 ms | 43.78 ms | — |
| model forward | 10324.66 ms | 4200.95 ms | 2.46× faster |
| stitcher | 1.86 ms | 1.85 ms | — |
| windows | 26 | 26 | |

Per-ISA decode (3 runs): scalar/C 4784 ms, AVX2 4345 ms, AVX-512 4239 ms.

### Narrow model

`--model model_narrow.onnx --metadata model_narrow.onnx.json --wav tests/fixtures/message_800_3200_narrow16.wav`

| Metric | Before | After | Change |
|---|---:|---:|---:|
| load | 0.38 ms | 0.25 ms | — |
| decode | 184.07 ms | **112.90 ms** | 1.63× faster |
| spectrogram | 5.78 ms | 5.78 ms | — |
| model forward | 177.46 ms | 106.35 ms | 1.67× faster |
| stitcher | 0.74 ms | 0.72 ms | — |
| windows | 12 | 12 | |

### Hardware counters (full model, 1 run)

| Counter | Before | After |
|---|---:|---:|
| cycles | 52.69e9 | 21.62e9 |
| instructions | 213.87e9 | 115.58e9 |
| IPC | 4.06 | 5.35 |
| branches | 33.18e9 | 18.90e9 |
| branch-misses | 75.66e6 (0.23%) | 14.63e6 (0.077%) |
| L1 dcache loads | 53.37e9 | 25.87e9 |
| L1 dcache load misses | 13.98e9 (26.2%) | 2.41e9 (9.3%) |

All tests pass and full/narrow logits and block outputs are bit-identical across
`DEEPCW_SIMD=scalar`, `avx2`, and `avx512`. Remaining time is now dominated by
`conv2d` and `linear_nn`.

## Historical baseline (before `linear_nt` SIMD)

Recorded before the `linear_nt` change described below.

## Environment

- CPU: AMD Ryzen AI Max+ 395, 32 threads (bench pinned with `taskset -c 2`)
- Compiler: gcc 16.2.1
- Flags: `-std=c11 -O2 -Wall -Wextra -Wpedantic` (plus `-DDC_BENCH` for stage timers)
- Command: `make bench BENCH_ARGS="--runs 10 [workload flags]"`

Medians of 10 runs in one process; each run is `deepcw_decoder_reset()` +
`deepcw_decode_wav()`. `load` is the median of repeated
`deepcw_decoder_create()`/`destroy()` calls (no process startup). Stage timers
are compiled only into `build/bench`, never the library or CLI.

## Full model

`--model model.onnx --metadata model.onnx.json --wav tests/fixtures/message_700_3200_mono16.wav`

| Metric | Median | Min |
|---|---:|---:|
| load | 2.32 ms | 2.22 ms |
| decode | 10370.17 ms | 10355.26 ms |
| spectrogram | 43.59 ms | |
| model forward | 10324.66 ms | |
| stitcher | 1.86 ms | |
| other (WAV read, resample, alloc) | 0.05 ms | |

26 windows per decode. Transcript:
`THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG`.

## Narrow model

`--model model_narrow.onnx --metadata model_narrow.onnx.json --wav tests/fixtures/message_800_3200_narrow16.wav`

| Metric | Median | Min |
|---|---:|---:|
| load | 0.38 ms | 0.34 ms |
| decode | 184.07 ms | 183.54 ms |
| spectrogram | 5.78 ms | |
| model forward | 177.46 ms | |
| stitcher | 0.74 ms | |
| other | 0.09 ms | |

12 windows per decode. Transcript: `CQ CQ DE N0CALL K`.

## Detailed profile

Profile build (same optimisation flags as production, plus symbols and frame
pointers):

```bash
cc -std=c11 -O2 -g -fno-omit-frame-pointer -DDC_BENCH -Iinclude -Isrc \
  tools/bench.c src/ctc.c src/decoder.c src/fft.c src/json.c src/model.c \
  src/onnx.c src/resample.c src/spectrogram.c src/stitcher.c src/util.c \
  src/wav.c -o /tmp/opencode/bench-profile -lm

perf record -o /tmp/opencode/perf-full.data -F 1999 -g --call-graph fp -- \
  taskset -c 2 /tmp/opencode/bench-profile --runs 1
perf report -i /tmp/opencode/perf-full.data --stdio --no-children --no-call-graph
```

### Full model — self time (% of cycles, `-O2` production build)

`--wav tests/fixtures/message_700_3200_mono16.wav`, 26 windows, ~10.4 s.

| Symbol | Self % |
|---|---:|
| `linear_nt` | 60.45% |
| `dc_model_forward` (inlined attention, conv2d, conv module) | 24.27% |
| `linear_nn` | 12.96% |
| `expf` | 1.05% |
| `layernorm_rows` | 0.28% |
| `dc_fft_forward` | 0.10% |
| `dc_spectrogram_compute` (inclusive) | 0.18% |

With `-fno-inline` (same `-O2`, CQ fixture, 5 windows) the inlined bulk splits
as: `linear_nt` 60.56%, `conv2d` 18.60%, `linear_nn` 13.19%,
`attention_forward` 3.47%, `expf` 1.51%, `layernorm_rows` 0.37%,
`conv_module_forward` 0.34%, `groupnorm_relu` 0.27%.

`perf annotate` on `linear_nt` shows the inner loop is scalar (`movss`/`mulss`,
no vectorisation) and two instructions account for ~30% of cycles. It reads
weights as `w[k*N + n]` inside the `k` loop (stride `N`), unlike `linear_nn`
which has a contiguous per-output row.

### Narrow model — self time (% of cycles)

`--model model_narrow.onnx --metadata model_narrow.onnx.json
--wav tests/fixtures/message_800_3200_narrow16.wav`, 10 runs.

| Symbol | Self % |
|---|---:|
| `linear_nt` | 41.94% |
| `dc_model_forward` | 35.52% |
| `linear_nn` | 10.89% |
| `expf` | 5.62% |
| `dc_fft_forward` | 2.90% |
| `layernorm_rows` | 1.33% |
| `dc_spectrogram_compute` (inclusive) | 0.25% |

### Hardware counters

`perf stat -e cycles,instructions,branches,branch-misses,L1-dcache-loads,L1-dcache-load-misses`
on the production `build/bench`, pinned to CPU 2, 1 run (includes load; ~0.1%).

| Counter | Full model | Narrow model |
|---|---:|---:|
| cycles | 52.69e9 | 0.959e9 |
| instructions | 213.87e9 | 4.806e9 |
| IPC | 4.06 | 5.01 |
| branches | 33.18e9 | 0.613e9 |
| branch-misses | 75.66e6 (0.23%) | 0.79e6 (0.13%) |
| L1 dcache loads | 53.37e9 | 1.305e9 |
| L1 dcache load misses | 13.98e9 (26.2%) | 87.9e6 (6.7%) |

The high L1 miss rate on the full model fits `linear_nt`'s strided weight
accesses.

### Valgrind / callgrind

Valgrind 3.25.1 cannot run any dynamically linked binary on this host: the
system loader (`/usr/lib/ld-linux-x86-64.so.2`) executes AVX-512/EVEX
instructions that its decoder does not support (`Illegal instruction` even for
`/bin/true`). No callgrind baseline is recorded. Use `perf stat` and
cycle/instruction counts above instead, or a non-AVX-512 loader if valgrind is
needed later.

## Notes

- Model forward is ~99% of decode time on both models; `linear_nt` alone is
  40–60% of cycles, followed by `conv2d`/inlined `dc_model_forward` and
  `linear_nn`. Optimise there first.
- Timings and counters are machine-dependent. For change tracking, compare two
  binaries interleaved on the same machine instead of comparing against these
  absolute numbers across machines. Anything under ~5% needs repeated runs to
  be believable.
- Stage timers measure `run_window()` regions; `other` is the decode total minus
  spectrogram, model forward, and stitcher.
- Per-window cost (decode time / windows): full ~399 ms, narrow ~15 ms.
