# Kokkos SIMD Rattle Optimization Benchmark

Benchmarks for the four verified AVX2+FMA `extern "C"` kernels exported by `bazel-bin/libkokkos_simd_rattle.so` (`kokkos_simd_exp_f32`, `kokkos_simd_tanh_f32`, `kokkos_simd_hypot_f32`, `kokkos_simd_softmax_f32`) compared against `-O3 -march=native` C++ `std::exp`, `std::tanh`, `std::hypot`, and `__restrict__` `std::expf` softmax loops over `N = 65536` `float` elements (batched `128 × 512` for Transformer Softmax).

## Environment

- **CPU**: AMD Ryzen 9 7900X3D 12-Core Processor (`x86_64`, 24 hardware threads, AVX2 + FMA + AVX-512)
- **Compiler**: `g++ (GCC) 16.2.1 20260810`
- **Shared library**: `rattle_opt/bazel-bin/libkokkos_simd_rattle.so` (built with `rattle_join`, `o3 = True`, `whole_program = True`)

## Benchmark Command

```bash
cd rattle_opt/bench
g++ -O3 -march=native -std=c++17 bench.cpp -ldl -o /tmp/bench_kokkos
/tmp/bench_kokkos
```

Input domains (`N = 65536` floats, deterministic `std::mt19937(42)`, 20 warmup iterations, 41 trials × 20 inner iterations, median ns/elem reported):
- `exp`: uniform in `[-20.0, 20.0]`
- `tanh`: uniform in `[-10.0, 10.0]`
- `hypot`: uniform in `[-1000.0, 1000.0]` for both `a` and `b`
- `softmax`: batched `128 × 512` (`65536` floats total), uniform logits in `[-10.0, 10.0]`

## Results

| Kernel | Scalar (ns/elem) | Rattle AVX2+FMA (ns/elem) | Speedup | Max Abs Error | Max Rel Error | Max ULP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kokkos_simd_exp_f32` | 2.205 | 0.383 | **5.76x** | 3.200e+01 | 1.183e-07 | 1 |
| `kokkos_simd_tanh_f32` | 3.281 | 0.463 | **7.08x** | 5.960e-08 | 1.563e-07 | 2 |
| `kokkos_simd_hypot_f32` | 2.200 | 0.285 | **7.73x** | 1.221e-04 | 1.632e-07 | 2 |
| `kokkos_simd_softmax_f32` (`128 × 512`) | 2.838 | 0.554 | **5.12x** | 4.098e-08 | 1.138e-06 | 18 |

### Accuracy Notes

- `kokkos_simd_exp_f32`: Within **1 ULP** (`1.183e-07` max relative error) across `[-20, 20]`.
- `kokkos_simd_tanh_f32`: Within **2 ULP** (`1.563e-07` max relative error, `5.960e-08` max absolute error) across `[-10, 10]`, using a single-path direct `expm1(2|x|) / (expm1(2|x|) + 2)` formulation (`|x|` clamped to `9.5f`, single `pow2i` shift, degree-5 Estrin polynomial for `exp(r) - 1`) that eliminates near-zero cancellation and preserves `-0.0f` without a separate small-`|x|` branch.
- `kokkos_simd_hypot_f32`: Within **2 ULP** (`1.632e-07` max relative error) across `[-1000, 1000]^2`.
- `kokkos_simd_softmax_f32` (`128 × 512` Transformer Softmax): Max probability error **`4.098e-08`** (`1.138e-06` max relative error) and max row normalization error **`|sum(p) - 1.0| = 1.641e-07`** across all 128 rows.

## C++ AVX2+FMA Backport

A self-contained C++17 AVX2+FMA (`<immintrin.h>`) backport of the same 2x-unrolled kernels is provided in `rattle_opt/backport/kokkos_simd_backport.hpp` with a standalone test and benchmark harness in `rattle_opt/backport/test_backport.cpp`.

> **Note**: Rattle formal verification proofs cover **only** the Rattle kernels in `rattle_opt/src/lib.rt`, not the C++17 AVX2+FMA backport.

### Backport Benchmark Command

```bash
g++ -O3 -march=native -std=c++17 rattle_opt/backport/test_backport.cpp -o /tmp/test_kokkos_backport
/tmp/test_kokkos_backport
```

### Backport Results

| Kernel | Scalar (ns/elem) | C++ AVX2+FMA Backport (ns/elem) | Speedup | Max Abs Error | Max Rel Error | Max ULP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kokkos_simd_exp_f32` | 2.388 | 0.291 | **8.21x** | 3.200e+01 | 1.192e-07 | 1 |
| `kokkos_simd_tanh_f32` | 3.303 | 0.293 | **11.29x** | 5.960e-08 | 1.563e-07 | 2 |
| `kokkos_simd_hypot_f32` | 2.602 | 0.241 | **10.78x** | 1.221e-04 | 1.632e-07 | 2 |
| `kokkos_simd_softmax_f32` (`128 × 512`) | 2.844 | 0.385 | **7.39x** | 4.098e-08 | 1.124e-06 | 18 |

- Backport `kokkos_simd_softmax_f32` max row normalization error across 128 rows: **`|sum(p) - 1.0| = 1.735e-07`**.

## Edge-Case & Numerical Audit

The backport harness (`rattle_opt/backport/test_backport.cpp`) also runs an edge-case audit across `±0.0`, `±Inf`, `NaN`, subnormals (`1e-40f`, `-90.0f`), near-zero `tanh` (`1e-5f`, `1e-3f`), and overflow/underflow `hypot` (`1e30f`, `1e-30f`). See `rattle_opt/TARGET_SHEET.md` for the full numerical contract.

- **`exp_f32`**: `±0.0`, `±Inf`, `NaN`, `1e-40f` subnormal, and `90.0f` overflow all **PASS** (0 ULP on finite/Inf, `NaN` propagated on both AVX2 8-wide and scalar tail). `-90.0f` underflows to `0.0` (ref `8.194e-40`, flushed by the `-87.3f` clamp).
- **`tanh_f32`**: `+0.0`, `-0.0` (preserves `-0.0f`), `±Inf`, `NaN`, `1e-40f` subnormal (0 ULP), `1e-5f` (0 ULP), and `1e-3f` (0 ULP) all **PASS** on both AVX2 8-wide and scalar tail.
- **`hypot_f32`**: `(±0, ±0)`, `(±Inf, 1)`, `(+Inf, NaN)` (returns `+Inf`), `(NaN, 1)` (returns `NaN`), `subnormal (1e-40, 1e-40)`, `large (1e30, 1e30)`, and `small (1e-30, 1e-30)` all **PASS** (0 ULP on finite, no overflow/underflow) on both AVX2 8-wide and scalar tail.
