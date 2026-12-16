# `linear_nt` analysis

Date: 2026-12-17. Baseline: `references/perf-baseline.md`.

## Why it is hot

`linear_nt` computes `y[t*N+n] = sum_k x[t*K+k] * w[k*N+n] + b[n]` with loops
`t -> n -> k` and the weight index strided by `N` inside the `k` loop:

```c
for (int t = 0; t < T; t++)
    for (int n = 0; n < N; n++) {
        float sum = b ? b[n] : 0.0f;
        for (int k = 0; k < K; k++)
            sum += xp[k] * w[(size_t)k * N + (size_t)n];
        yp[n] = sum;
    }
```

GCC at `-O2` (baseline x86-64, SSE2, no `-ffast-math`) emits a scalar loop:

```asm
movss  (%rax),%xmm0      ; x[k]
mulss  (%r14),%xmm0      ; w[k*N+n]
addss  %xmm0,%xmm1       ; serial addss dependency chain
```

Two problems:

1. **Serial dependency chain + scalar compute.** One MAC per `addss`, so
   throughput is limited by FP add latency. `perf annotate` shows ~30% of all
   cycles on the two scalar instructions in this loop.
2. **Strided weight access.** `r14` advances by `N` floats per `k`
   (768–3456 bytes depending on the call), so each output column pulls a new
   cache line per `k`. This fits the full model's 26% L1 dcache miss rate.

Call sites and shapes (12 s window, ~400 tokens):

| Call site | K | N | Calls per window |
|---|---:|---:|---:|
| Input projection (`flat -> C`) | 864 | 192 | 1 |
| Attention in-projection (`C -> 3C`) | 192 | 576 | 6 |
| FFN w1 (`C -> hidden`) | 192 | 384 | 12 |
| FFN w2 (`hidden -> C`) | 384 | 192 | 12 |
| Classifier (`C -> classes`) | 192 | 42 | 1 |

Called from `ffn_forward`, `attention_forward`, and `dc_model_forward`.

## Prototype results

Standalone microbenchmark, default `-O2 -std=c11` (same as production), best of
30 reps, pinned to CPU 2. All variants keep `k` in ascending order per output,
so results are **bit-identical** to the original (`maxdiff 0`):

| Variant | ffn1 192×384 | ffn2 384×192 | attn 192×576 | inproj 864×192 |
|---|---:|---:|---:|---:|
| original `t,n,k` | 13.30 ms | 10.35 ms | 13.32 ms | 25.47 ms |
| `t,k,n` reorder | 1.55× | 1.7× | 1.5× | 1.8× |
| `t`, 4-wide `n` block, `k` | 3.85× | 3.88× | 3.60× | 4.04× |
| **`t`-block 4 × `n`-block 4, `k`** | **8.87×** | **7.10×** | **6.07×** | **7.83×** |

The winning kernel:

```c
for (int t = 0; t + 4 <= T; t += 4)
    for (int n = 0; n + 4 <= N; n += 4) {
        float a[4][4];  /* init from b; four independent rows */
        for (int k = 0; k < K; k++) {
            float w0..w3 = w[k*N + n .. n+3];
            for (int r = 0; r < 4; r++) {
                float v = x[(t+r)*K + k];
                a[r][0..3] += v * w0..w3;
            }
        }
        /* store 4x4 block */
    }
/* scalar tail for remaining t and n */
```

GCC vectorises the inner `n` block to SSE2 (`mulps`/`addps`, 4 floats), the
four token rows break the dependency chain, and each weight element is read
once per four tokens instead of once per token. There is no transpose, no extra
weight memory, and no change to the public build flags. (A quick
`-O3 -march=native` build was *slower* in the microbenchmark; don't rely on it
for this change.)

## Expected impact

`linear_nt` is 60.5% of full-model cycles (~6.3 s of the 10.4 s decode). At an
~7–8× reduction it would drop to ~0.8 s, giving a ~2× total decode speedup.
Narrow model (`linear_nt` 42% of cycles) should see a smaller but still large
gain.

## AVX2 / AVX-512 variants

"Hand assembly" is not required to get AVX2/AVX-512 code: GCC/Clang intrinsics
inside functions marked `__attribute__((target("avx2")))` or
`__attribute__((target("avx512f")))` emit the same instructions while keeping
the default `-O2` build and a C fallback. On this host (Zen 5, AVX2/FMA/AVX-512
available) a cache-hot microbenchmark (T=401, best of 30, pinned CPU 2) gives:

| Shape K×N | SSE2 t4n4 | AVX2 t4n8 | AVX-512 t4n16 | AVX-512 speedup vs orig |
|---|---:|---:|---:|---:|
| ffn1 192×384 | 1.30 ms (10.8×) | 0.71 ms (19.9×) | 0.38 ms (36.9×) | 36.9× |
| ffn2 384×192 | 1.29 ms (8.5×) | 0.57 ms (19.0×) | 0.27 ms (40.6×) | 40.6× |
| attn 192×576 | 1.91 ms (7.5×) | 0.90 ms (15.9×) | 0.43 ms (33.4×) | 33.4× |
| inproj 864×192 | 2.93 ms (9.4×) | 1.61 ms (17.1×) | 1.00 ms (27.4×) | 27.4× |
| cls 192×42 | 0.18 ms (5.2×) | 0.11 ms (8.8×) | 0.25 ms (3.7×) | tail-dominated |

- All non-FMA variants are **bit-identical** to the original (`maxdiff 0`); FMA
  variants changed results by ~1e-7 and were not faster at t8n8 (do not use FMA
  unless the corpus/parity tests are re-validated and it shows a win).
- `t4n16` (4 tokens × 16 outputs) beats `t8n16` and `t8n8`: only 4 vector
  accumulators, fewer register spills. 16-wide AVX-512 gives ~3–4× over SSE2
  t4n4 and ~2× over AVX2 t4n8. The classifier's N=42 is mostly tail; fall back
  to the scalar/SSE path there.
- Expected full-model decode with AVX-512: `linear_nt` drops from ~6.3 s to
  ~0.2 s, leaving ~4.2–4.4 s dominated by `conv2d` and `linear_nn` (vs ~4.8 s
  with SSE2 t4n4).

Recommended structure: keep the C `t4n4` fallback; add AVX2 and AVX-512
`t4n8`/`t4n16` kernels selected once per call (or once per process) via
`__builtin_cpu_supports("avx2")` / `__builtin_cpu_supports("avx512f")`, guarded
with `#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))`.
Literal hand-written `.S` is unnecessary: intrinsics produce the same loop and
keep register allocation/scheduling in the compiler. AVX-512 is not universal
(e.g. older Intel/AMD and ARM), hence runtime dispatch rather than a global
`-march` flag.

## Implemented

`src/model.c` now has `linear_nt_c` (4×4 blocked C fallback), `linear_nt_avx2`
(t4n8), and `linear_nt_avx512` (t4n16), dispatched with
`__builtin_cpu_supports("avx512f")` / `("avx2")`. `DEEPCW_SIMD=scalar|avx2|avx512`
forces a path; `make test` reruns `test_model` under all three paths. Full-model
decode went from 10370 ms to 4247 ms (2.44×); narrow from 184 ms to 113 ms
(1.63×), with bit-identical outputs across all paths. Remaining hotspots are
`conv2d` and `linear_nn`.

## Cautions

- Keep `k` ascending and do not enable `-ffast-math`/FMA contraction when
  validating parity; the new kernel should remain bit-identical at the current
  `-O2` flags. Re-check `test_model` tolerance if flags ever change.
- Handle `T % 4` and `N % 4` tails (the classifier has `N = 42`).
- Microbenchmark weights stay in cache; verify the real gain with `make bench`,
  then re-run `perf record`/`perf stat` (expect L1 miss rate and total cycles to
  fall) and the transcript corpus check.
