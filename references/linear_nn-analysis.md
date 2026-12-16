# `linear_nn` analysis

Date: 2026-12-17. Baseline after `conv2d` SIMD
(`references/perf-baseline.md`). `linear_nn` is now the hottest function at
~47% self time (production profile: 46.1%; no-inline: 46.8%).

## Why it is hot

`linear_nn` computes `y[t*N+n] = sum_k x[t*K+k] * w[n*K+k] + b[n]` with loops
`t -> n -> k`:

```c
for (int t = 0; t < T; t++)
    for (int n = 0; n < N; n++) {
        const float *wp = w + (size_t)n * K;
        float sum = b ? b[n] : 0.0f;
        for (int k = 0; k < K; k++)
            sum += xp[k] * wp[k];
        yp[n] = sum;
    }
```

Both `x` and `w` are contiguous across `k`, but the `k` loop is a serial FP
reduction (`addss` dependency chain). Under strict C FP rules GCC cannot
reassociate or vectorise it. `w[n*K+k]` is contiguous per output row, but across
`n` the stride is `K`, so swapping the loops to `k` outer / `n` inner does not
give contiguous vectorisation and hurts locality.

Call sites (per encoder block, 6 blocks full model / 3 narrow):

| Call site | Full K×N (T≈401) | Narrow K×N | MACs/call (full) |
|---|---:|---:|---:|
| Attention out-projection | 192×192 | 64×64 | 14.8 M |
| Conv module pointwise in (`pw1`) | 192×384 | 64×128 | 29.6 M |
| Conv module pointwise out (`pw2`) | 192×192 | 64×64 | 14.8 M |

## Reordering and default SSE2 auto-vectorisation

Microbenchmark: pinned CPU 2, cache-warm, `-O2 -std=c11`, best of 20, full
model shapes:

| Variant | out/pw2 (192×192) | pw1 (192×384) | narrow out (64×64) |
|---|---:|---:|---:|
| current scalar | 4.01 ms | 8.03 ms | 0.29 ms |
| plain C unroll 4 output rows (4 accumulators) | 3.22 ms (1.25×) | 6.45 ms (1.24×) | 0.29 ms (1.0×) |
| **transpose `[K][N]` + t4n4 C block** | **0.76 ms (5.29×)** | **1.53 ms (5.26×)** | **0.08 ms (3.57×)** |

- Manual unrolling gives a little ILP but still scalar: ~1.25× at best.
- Reordering with **transposed weights** `wt[k*N+n]` and blocking 4 tokens ×
  4 outputs (`t4n4`) makes the inner `n` loop contiguous; GCC auto-vectorises it
  with 16-byte SSE2 vectors (unroll 4, `restrict` not needed for explicit
  unrolled scalar vars). It keeps `k` ascending per output, so output is
  **bit-identical** (`maxdiff 0`).
- A per-call transpose of the weights costs only 0.009 ms (192×192) / 0.08 ms
  (192×384); transposing once at model load removes even that.

## AVX2 / AVX-512

Using the same transposed layout and `linear_nt`-style kernels (non-FMA):

| Kernel | out/pw2 | pw1 | narrow out |
|---|---:|---:|---:|
| t4n4 C (SSE2) | 0.76 ms (5.3×) | 1.53 ms (5.3×) | 0.08 ms (3.6×) |
| t4n8 AVX2 | 0.33 ms (12.2×) | 0.60 ms (13.4×) | 0.03 ms (9.2×) |
| **t4n16 AVX-512** | **0.18 ms (22.9×)** | **0.36 ms (22.1×)** | **0.01 ms (20.2×)** |

All transposed non-FMA variants are bit-identical to the current kernel.

Alternate **dot-product SIMD** on the original `[N][K]` layout (4 output rows,
vector over `k`, no transpose): AVX2 9.6–11.3×, AVX-512 10.2–11.2×, but it
requires horizontal reduction and changes rounding (`maxdiff ~5e-7`). It is
both slower and less faithful than transpose + t4n16, so not recommended.

## Integration plan and expected impact

- Store transposed copies at model load for each block's `out_proj_w`,
  `pw1_w`, and `pw2_w` (layout `[K][N]`). Extra memory: ~3.5 MB full model,
  ~192 KB narrow; free them in `dc_model_free`.
- Add `linear_nn_c` (t4n4 SSE2 auto-vectorised), `linear_nn_avx2` (t4n8),
  `linear_nn_avx512` (t4n16) with the same `__builtin_cpu_supports` dispatch and
  `DEEPCW_SIMD` override as `linear_nt` (note narrow `N=64/128` are multiples of
  16/8, so AVX-512 works for both models; handle `N % 16/8 != 0` with the C
  fallback).
- Expected saving: `linear_nn` ~1.34 s of the 2.86 s → ~0.06 s; full model
  decode ~1.6 s (another ~1.8×). Next hotspot would be `attention_forward`
  (~27.5%, mostly QK dot products and `expf`) and `expf` (~4%).

## Implemented

`src/model.h`/`src/model.c`:
- `out_proj_wt`, `pw1_wt`, `pw2_wt` are transposed at model load and freed in
  `dc_model_free`.
- `linear_nn_c` (t4n4 SSE2 auto-vectorised), `linear_nn_avx2` (t4n8),
  `linear_nn_avx512` (t4n16) chosen via `__builtin_cpu_supports` /
  `DEEPCW_SIMD`; all non-FMA and bit-identical to the old kernel.
- Full-model decode: 2863 ms → **1621.67 ms** (1.77×); narrow 109 ms → 88 ms.
  All GCC/Clang, scalar/avx2/avx512, and ASan/UBSan tests pass.
- Next hotspot: `attention_forward` 48.9% (plus `expf` 8.5% separately).

## Cautions

- Weight transposition must match the exact orientation currently read by
  `linear_nn` (`w[n*K+k]`), verify shapes against `need_weight_for_bias`
  tensors.
- Keep `k` ascending and non-FMA for bit-identical results; handle tail `T%4`,
  `N%16`, `N%8` with scalar loops. Validate with `test_model` across
  `DEEPCW_SIMD=scalar|avx2|avx512` plus the full test suite.
