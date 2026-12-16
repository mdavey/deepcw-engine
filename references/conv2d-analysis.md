# `conv2d` analysis

Date: 2026-12-17. Baseline after `linear_nt` SIMD
(`references/perf-baseline.md`). `conv2d` is now the hottest function at ~41% of
full-model cycles (production profile inlines it into `dc_model_forward`).

## Shapes and why it is hot

Frontend stages per 12 s window (~401 output rows):

| Stage | in→out | H×W in | k / stride / pad | Ho×Wo out | MACs |
|---|---|---|---|---:|---:|
| 0 | 1→32 | 801×65 | 3×3 / 2×2 / 1 | 401×33 | 3.8 M |
| 1 | 32→64 | 401×33 | 3×3 / 1×2 / 1 | 401×17 | 125.7 M |
| 2 | 64→96 | 401×17 | 3×3 / 1×2 / 1 | 401×9 | 199.6 M |

Current kernel (`t, o, i, ky, kx, oy, ox`-style loops):
- `if (ix < 0 || ix >= W) continue;` is **inside** the inner `ox` loop, blocking
  auto-vectorisation and wasting cycles on every output.
- Inner `ox` reads `xrow[ox*sw + x0]` with `sw = 2` for **all** stages.
- Weights are laid out `[O][Ci][kh][kw]`; looping `o` outside means each output
  channel re-reads the input and computes with scalar `mulss`/`addss`.
- Without `restrict`, GCC at `-O2` will not vectorise even a clean
  `yp[o] += xv * wv[o]` loop over `O` (verified with `-fopt-info-vec`).

Microbenchmark (pinned CPU 2, cache-warm, best of 3–5, same `-O2` flags):

| Stage | Current | `linear_nt`-style headroom |
|---|---:|---:|
| 1 | 40.9 ms | 2.6–12 ms |
| 2 | 70.2 ms | 4.9–12 ms |

## Default SSE2 granularity (GCC `-O2` auto-vectorisation)

| Variant | Stage 1 | Stage 2 |
|---|---:|---:|
| current | 40.9 ms | 70.2 ms |
| hoist `iy` check, remove inner branch | 34.5 ms (1.18×) | 65.5 ms (1.07×) |
| deinterleave input rows (even/odd) + `restrict` | **12.24 ms (3.34×)** | **31.36 ms (2.24×)** |
| channels-last padded input + transposed weights + `restrict` | **8.79 ms (4.65×)** | **12.22 ms (5.75×)** |

What works for SSE2:
1. **Hoisting bounds alone** gives only ~10–20% — the stride-2 read and scalar
   accumulation dominate.
2. **Deinterleave path** (keep channels-first layout and weights): split each
   input row into contiguous even/odd columns once per stage (`C*H*W` copy,
   ~0.07 ms) so the inner `ox` loop is unit-stride and vectorisable. Weight
   layout stays unchanged; output is bit-identical. Limited by small `Wo`
   (17 / 9) and dword vector width.
3. **Channels-last path** (padded `[H+2][W+2][Ci]` input, weights transposed to
   `[kh][kw][Ci][O]`, output `[Ho][Wo][O]`): inner `o` loop is contiguous and
   vectorised to 16-byte SSE2 vectors with unroll 4 (`restrict` is required).
   Tiny transpose/pad prep (~0.12–0.20 ms/stage). Output differs from the old
   accumulation order by ~1e-6 (max diff; loop order changes from `i,ky,kx` to
   `ky,kx,i`), well inside `test_model` tolerance but worth re-checking on the
   transcript corpus.

## AVX2 / AVX-512

Two levels:

- **Target-attributed auto-vectorised C** (same channels-last loop, just
  `target("avx2")` / `target("avx512f")`): GCC emits 32-/64-byte vectors, but
  gains are modest (AVX2 ~5.4×/6.9×, AVX-512 ~5.4×/7.8× total for stages 1/2)
  because the output `yp` is loaded and stored on every tap.
- **Explicit tiled kernels** keep `P` output-pixel accumulator vectors in
  registers, load each weight vector once per tap, and avoid per-tap `yp`
  traffic:

| Kernel (no FMA) | Stage 1 (125.7 M MACs) | Stage 2 (199.6 M MACs) |
|---|---:|---:|
| AVX2 `t8` (8 pixels × 8 channels) | 6.09 ms (6.7×) | 10.03 ms (7.0×) |
| AVX2 `t9` | 6.64 ms | 8.79 ms (8.0×) |
| AVX-512 `t8` | 3.45 ms (11.9×) | 5.55 ms (12.6×) |
| AVX-512 `t9` (full stage-2 row) | 4.00 ms | **4.92 ms (14.3×)** |
| AVX-512 `t16` (full stage-1 row) | **2.58 ms (15.9×)** | — (Wo=9, no tile) |

Notes:
- Best tile size matches `Wo` (stage 1: 16+1, stage 2: 9); a flattened-pixel
  tiled kernel can avoid row-tail waste entirely.
- FMA (`vfmadd231ps`) gave **no speedup** (0.5–2% slower) and changed values by
  ~2e-7; skip it and keep separate mul/add for parity.
- All non-FMA tiled variants are bit-identical to the simple channels-last
  variant, and differ from the original only by the accumulation-order ~1e-6.
- Prep (pad + weight transpose) is ~0.12–0.20 ms per stage in the prototype;
  transposing weights once at model load (~296 KB extra across all stages)
  removes the weight part, and keeping activations channels-last across stages
  removes the input/output transposes.

## Integration options and expected impact

- **Localised**: do channels-last prep inside `conv2d` and transpose the output
  back; changes limited to `conv2d`, overhead ~0.3–0.5 ms/stage, still ~10–13×
  over the current kernel.
- **Best**: store transposed frontend weights at load, keep activations
  channels-last through `groupnorm_relu` and the final flatten; ~14–16× on
  `conv2d` with negligible per-window conversion cost. More code changes in
  `model.c` (groupnorm/flatten indexing).
- Expected full-model decode: `conv2d` ~1.74 s of the 4.25 s → ~0.12–0.25 s;
  total ~2.6–2.8 s (another ~1.5–1.6×). Next hotspots would then be
  `linear_nn` (~29%) and `attention_forward` (~17%).
- Dispatch: same pattern as `linear_nt` — AVX-512/AVX2 targets selected via
  `__builtin_cpu_supports`, SSE2 C fallback (and reuse `DEEPCW_SIMD` override for
  testing each path).

## Implemented

`src/model.c` now uses a channels-last conv with:
- weights transposed once at model load into `weight_t`
  ([kh][kw][in_c][out_c]);
- padded channels-last input and channels-last output with a transpose back
  (localised inside `conv2d`, so `groupnorm_relu`/flatten are unchanged);
- `conv2d_avx512` / `conv2d_avx2` 8-pixel tiled kernels (non-FMA, bit-identical
  to each other) selected by `__builtin_cpu_supports` when `out_channels` is a
  multiple of 16/8, otherwise the auto-vectorised `conv2d_c` fallback;
- `DEEPCW_SIMD=scalar|avx2|avx512` forces the path for both linear and conv.

Full-model decode: 4247 ms → **2863 ms** (1.48×; 3.63× vs the original scalar
baseline). Narrow: 113 ms → 109 ms. Tests pass under GCC and Clang, all three
SIMD paths, and ASan/UBSan. AVX2/AVX-512 `t16`/`t9` row-sized tiles measured
another ~15–25% faster in the microbenchmark and remain a possible follow-up.

## Cautions

- Verify `test_model` and corpus transcripts for any layout/order change; keep
  non-FMA for closest parity. If bit-identical output is required, keep
  summation order `i` outer, `ky,kx` inner in the channels-last kernel
  (performance should be re-measured).
- The prototype is cache-warm; confirm gains with `make bench`, `perf stat`
  (expect L1 miss rate/cycles to fall further), and `make test` across all
  `DEEPCW_SIMD` paths.
