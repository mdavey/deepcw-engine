# `attention_forward` analysis

Date: 2026-12-17. Baseline after `linear_nn` SIMD
(`references/perf-baseline.md`). `attention_forward` is now the hottest
function at ~49% self time (plus `expf` ~8.5% separately; in the production
profile it is inlined into `dc_model_forward` at 61.6%).

## What is timed here

`attention_forward` = QK scores + row softmax + P·V accumulation. The linear
projections before/after it are already accelerated by `linear_nt`/`linear_nn`.
Shapes:

| Model | T | C | heads | head_dim |
|---|---:|---:|---:|---:|
| Full | ~401 | 192 | 6 | 32 |
| Narrow | ~401 | 64 | 4 | 16 |

Microbenchmark per full 12 s window (cache-warm, pinned CPU 2, `-O2`):
- QK scores: 5.41 ms
- Softmax: 2.73 ms (mostly `expf`)
- P·V: **12.40 ms**
- Total: 20.54 ms

## Why each loop is slow

1. **QK scores**: for every `(h,t,u)`, a serial `addss` reduction over
   `d = 0..hd-1`, recomputing `q*scale` and `k*scale` inside the inner loop.
   `qkv[u*3C + C + h*hd + d]` is contiguous over `d`, but dot products do not
   auto-vectorise under strict FP.
2. **P·V**: loops `d` outer, `u` inner — reads `V[u,h,d]` with stride `3C` and
   has another serial scalar reduction (12.4 ms, the largest part).
3. **Softmax**: row `max`, `expf`, `sum`, and `*inv` loops are scalar. `expf`
   dominates (~965k calls/window full model); vectorising max/sum/scale alone
   gives ~1.8× on softmax (max diff ~3e-8).

## Reordering for SSE2 auto-vectorisation

Pre-layout the three Q/K/V views once per window (cost ~0.05 ms full /
0.007 ms narrow), computing the same rounded `val*scale` values and putting
the vectorized dimension contiguous:
- `qh[h][t][hd]` and `kt[h][d][T]` (scaled K transposed so `u` is contiguous),
- `vt[h][u][hd]` (V gathered per head).

| Kernel | Full model | Narrow model | Diff vs orig |
|---|---:|---:|---:|
| QK original | 5.41 ms | 1.91 ms | — |
| QK C `d` outer, `u` inner (`t1`) | 6.49 ms (0.8×) | 2.16 ms (0.9×) | 0 |
| QK C t-block 4 (`t4`) | 4.29 ms (1.3×) | 1.43 ms (1.3×) | 0 |
| **QK C t4×u4 blocked** | **1.32 ms (4.1×)** | **0.46 ms (4.2×)** | **0** |
| PV original | 12.40 ms | 4.23 ms | — |
| **PV C reordered (`u` outer, `d` inner)** | **6.27 ms (2.0×)** | **2.70 ms (1.6×)** | **0** |

GCC auto-vectorises the inner `u`/`d` loops with 16-byte SSE2 vectors once the
layout and blocking expose independent lanes (`c_t4u4` explicitly holds a 4×4
accumulator tile; `restrict` on the PV output row lets it vectorise). Bare
loop reordering without blocking is only 0.8–1.3×, because the row is loaded
and stored once per `d` iteration. Keeping `d`/`u` ascending preserves exact
scalar results (`maxdiff 0`).

## AVX2 / AVX-512

Same pre-layout; 4-row tiled kernels (t8 versions were slower due to register
pressure / spills):

| Kernel | Full model | Narrow model | Diff |
|---|---:|---:|---:|
| QK AVX2 t4u8 | 0.59 ms (9.1×) | 0.20 ms (9.6×) | 0 |
| **QK AVX-512 t4u16** | **0.35 ms (15.6×)** | **0.11 ms (17.2×)** | **0** |
| PV AVX2 t4d8 | 0.68 ms (18.1×) | 0.20 ms (21.1×) | 0 |
| **PV AVX-512 t4d16** | **0.39 ms (32.0×)** | **0.10 ms (40.7×)** | **0** |
| Softmax AVX-512 max/sum/scale (scalar expf) | 2.73 → ~1.5 ms (1.8×) | — | ~3e-8 |

Both QK and PV AVX-512 kernels are bit-identical to the current code. They
mirror the `linear_nt`/`linear_nn` pattern: 4 token rows × 16-wide vector
accumulators, `d`/`u` ascending, non-FMA.

Combined attention core (prep + QK + softmax + PV):
- Full: 20.54 ms → **3.51 ms (5.85×)** with AVX-512 QK/PV and original softmax;
  ~**2.3 ms (~9×)** with vectorised softmax loops (expf still scalar).
- Narrow: 7.96 ms → **2.04 ms (3.9×)**; ~**1.0 ms (~8×)** with softmax
  vectorised.

After QK/PV are vectorised, softmax `expf` dominates the remaining attention
time (a scalar `expf` loop cannot be auto-vectorised; a SIMD polynomial exp
approximation would be a further step but needs accuracy validation).

## Integration plan

- In `dc_model_forward` (where `qkv`/`scores`/`attn` scratch already lives),
  allocate `kt` and `vt` scratch (`T*C` floats each; ~0.6 MB full, ~0.2 MB
  narrow) and optionally `qh`; pre-layout/scaling is O(T*C) per window
  (~0.05 ms) and bit-identical.
- Add `attention_qk_c`/`_avx2`/`_avx512` and `attention_pv_c`/`_avx2`/`_avx512`
  (or combined attention helper) dispatched with `__builtin_cpu_supports` and
  `DEEPCW_SIMD`; keep non-FMA and same summation order for bit-identical
  results.
- Vectorise softmax max/sum/normalize with SSE2/AVX; keep scalar `expf`
  initially to avoid accuracy risk. Expected full decode: 1.62 s → ~0.9–1.0 s
  (~1.7×), with remaining time in softmax/expf and other small layers.

## Implemented

`src/model.c` now:
- pre-scales Q in place and builds transposed scaled `kt` and per-head `vt`
  scratch (allocated per forward call in `dc_model_forward`);
- has `attention_qk_c`/`_avx2`/`_avx512`,
  `attention_softmax_c`/`_avx2`/`_avx512` (vectorised max/sum/scale, scalar
  expf), and `attention_pv_c`/`_avx2`/`_avx512`, dispatched via
  `__builtin_cpu_supports` / `DEEPCW_SIMD`;
- QK/PV are bit-identical; vectorised softmax differs by ~1e-8.
- Full-model decode: 1622 ms → **802.09 ms** (2.02×); narrow 88 ms → **35 ms**
  (2.49×). All tests pass under GCC/Clang, all SIMD paths, and ASan/UBSan.

## Cautions

- `qh`/`kt`/`vt` must use the same rounded `val*scale` values; dot/PV order
  must stay `d`/`u` ascending for bit-identical results. Vectorized softmax sum
  changes rounding by ~3e-8; verify `test_model` tolerance and transcripts.
- Scratch memory grows by ~0.6–0.9 MB full model; avoid per-call allocations
  if possible (allocate once alongside existing forward scratch).
- Handle `T % 4`, `hd % 16`/`%8`, and tail `u`/`d` lanes with scalar loops;
  narrow model has `hd=16` (one AVX-512 chunk) and small `C`.
