# `expf` analysis

Date: 2026-12-17. Baseline after attention SIMD
(`references/perf-baseline.md`). `expf` (libm + PLT) is ~13% of full-model
decode time (10.3% libm self + 2.7% PLT; ~104 ms of 802 ms).

## Where it is called

| Call site | Count per 12 s window (full) | Notes |
|---|---:|---|
| FFN SiLU (`ffn_forward`, 2 per block × 6 blocks) | ~1.85 M | scalar loop, contiguous input |
| Conv-module depthwise SiLU | ~0.46 M | contiguous input |
| GLU gate (`conv_module_forward`) | ~0.46 M | `a / (1 + expf(-gate))` per row |
| Attention softmax | ~0.97 M | inside AVX2/AVX-512 softmax, currently a scalar `expf` loop on a 8/16-float temp block |
| Stitcher softmax | small | classes only; leave scalar |

Silu/GLU arguments can be positive or negative (pre-activations). Softmax
arguments are `score - row_max <= 0`.

## Prototype vector exp

Standard range reduction + Cephes degree-6 polynomial:
1. Clamp `x` to `[-88.376, 88.376]`.
2. `n = floor(x * log2(e) + 0.5)`, `r = x - n*ln2_hi - n*ln2_lo`.
3. `p(r) = 1 + r + r^2 * poly(r)` (6 coefficients).
4. Multiply by `2^n` via integer exponent bits `(n + 127) << 23`.

The bit trick also gives the right edge behaviour: the upper clamp yields
exponent bits 255 (`+inf`), the lower clamp yields exponent bits 0 (`0`),
so silu/GLU denominators stay finite.

Accuracy sweep (`AVX-512` vs libm `expf`):
- Normal range `[-30, 0]` (softmax-like): **max relative error 1.19e-7**
  (both AVX2 and AVX-512).
- Full `[-88, 88]`: max relative error 1.19e-7 for normal results; values
  below ~-87 underflow to `0` instead of subnormal (~1e-39 abs error, invisible
  when added to `1` in a silu/GLU denominator or summed in softmax).

Throughput (1M floats in `[-20, 0]`, pinned CPU 2, `-O2`):

| Implementation | Time | Speedup |
|---|---:|---:|
| scalar libm `expf` loop | 1.23 ms | 1.0× |
| AVX2 (8-wide, Cephes) | 0.32 ms | 3.9× |
| AVX-512 (16-wide, Cephes) | 0.16 ms | 7.5× |

Non-FMA polynomial (1 ulp class accuracy); FMA could shave a little more but
isn't necessary and would change rounding slightly.

## Integration plan

- Add `exp_c` (scalar `expf`), `exp_avx2`, `exp_avx512` helpers in `model.c`
  (same `target()` + `__builtin_cpu_supports` / `DEEPCW_SIMD` pattern).
- Vectorise:
  1. **FFN SiLU** — contiguous `silu_array(float *x, size_t n)` loop with
     `x / (1 + exp(-x))` over 8/16 lanes; scalar fallback.
  2. **Conv-module SiLU** — same `silu_array` on `dw`.
  3. **GLU gate** — per-row vector loop over `c` (`a / (1 + exp(-gate))`);
     tail scalar.
  4. **Attention softmax** — replace the `tmp[8/16]` scalar `expf` loop inside
     `attention_softmax_avx2/avx512` with the vector exp directly, accumulate
     `vsum`; row tail scalar.
- Leave stitcher softmax scalar (small share; keeps exact class probs).
- Handle C fallback with scalar `expf` so non-x86 stays exact.
- Expected full decode: 802 ms → ~710–720 ms (~1.13×); narrow model may gain
  more proportionally because `C` is smaller while `T` is the same, so the
  exp-heavy loops are a larger share.
- Next after that: `dot_nt` scalar tails (6.3%) and `conv_module_forward`
  scalar depthwise loop (5.6%).

## Implemented

`src/model.c` now has `exp_avx2_ps` / `exp_avx512_ps` (Cephes polynomial),
`silu_array_{c,avx2,avx512}`, `glu_rows_{c,avx2,avx512}`, and vector-exp loops
in `attention_softmax_{avx2,avx512}`; dispatch uses `simd_level()` with
`DEEPCW_SIMD` override. Scalar `expf` remains in C fallbacks and tails.

Full-model decode: 802 ms → **700.73 ms** (1.14×); narrow 35 ms → **25.60 ms**
(1.38×). All GCC/Clang, scalar/avx2/avx512, and ASan/UBSan tests pass.

## Cautions

- Vector exp changes values by ~1 ulp; all call paths must be checked with
  `test_model` (tolerance 1e-3), `test_decode`/`test_stream`, and all
  `DEEPCW_SIMD=scalar|avx2|avx512` paths. ASan/UBSan and Clang too.
- Tail elements must use scalar `expf` or the same clamped vector result.
- Do not use `-ffast-math`; keep the polynomial explicit so behaviour is
  identical across GCC/Clang.
