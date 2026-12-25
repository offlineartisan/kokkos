# Kokkos SIMD Rattle Optimization Benchmark

Benchmarks for the three verified AVX2+FMA `extern "C"` kernels exported by `bazel-bin/libkokkos_simd_rattle.so` (`kokkos_simd_exp_f32`, `kokkos_simd_tanh_f32`, `kokkos_simd_hypot_f32`) compared against `-O3 -march=native` C++ `std::exp`, `std::tanh`, and `std::hypot` scalar loops over `N = 65536` `float` elements.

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

## Results

| Kernel | Scalar (ns/elem) | Rattle AVX2+FMA (ns/elem) | Speedup | Max Abs Error | Max Rel Error | Max ULP |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `kokkos_simd_exp_f32` | 2.222 | 0.383 | **5.80x** | 3.200e+01 | 1.183e-07 | 1 |
| `kokkos_simd_tanh_f32` | 3.408 | 0.838 | **4.07x** | 5.960e-08 | 4.686e-07 | 5 |
| `kokkos_simd_hypot_f32` | 2.419 | 0.283 | **8.53x** | 1.221e-04 | 1.632e-07 | 2 |

### Accuracy Notes

- `kokkos_simd_exp_f32`: Within **1 ULP** (`1.183e-07` max relative error) across `[-20, 20]`.
- `kokkos_simd_tanh_f32`: Within **5 ULP** (`4.686e-07` max relative error, `5.960e-08` max absolute error) across `[-10, 10]`, using an odd polynomial branch for `|x| < 0.0625f` to eliminate near-zero cancellation and preserve `-0.0f`.
- `kokkos_simd_hypot_f32`: Within **2 ULP** (`1.632e-07` max relative error) across `[-1000, 1000]^2`.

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
| `kokkos_simd_exp_f32` | 2.577 | 0.314 | **8.22x** | 3.200e+01 | 1.192e-07 | 1 |
| `kokkos_simd_tanh_f32` | 3.440 | 0.595 | **5.79x** | 5.960e-08 | 4.686e-07 | 5 |
| `kokkos_simd_hypot_f32` | 2.352 | 0.262 | **8.98x** | 1.221e-04 | 1.632e-07 | 2 |

## Edge-Case & Numerical Audit

The backport harness (`rattle_opt/backport/test_backport.cpp`) also runs an edge-case audit across `±0.0`, `±Inf`, `NaN`, subnormals (`1e-40f`, `-90.0f`), near-zero `tanh` (`1e-5f`, `1e-3f`), and overflow/underflow `hypot` (`1e30f`, `1e-30f`). See `rattle_opt/TARGET_SHEET.md` for the full numerical contract.

- **`exp_f32`**: `±0.0`, `±Inf`, `NaN`, `1e-40f` subnormal, and `90.0f` overflow all **PASS** (0 ULP on finite/Inf, `NaN` propagated on both AVX2 8-wide and scalar tail). `-90.0f` underflows to `0.0` (ref `8.194e-40`, flushed by the `-87.3f` clamp).
- **`tanh_f32`**: `+0.0`, `-0.0` (preserves `-0.0f`), `±Inf`, `NaN`, `1e-40f` subnormal (0 ULP), `1e-5f` (0 ULP), and `1e-3f` (0 ULP) all **PASS** on both AVX2 8-wide and scalar tail.
- **`hypot_f32`**: `(±0, ±0)`, `(±Inf, 1)`, `(+Inf, NaN)` (returns `+Inf`), `(NaN, 1)` (returns `NaN`), `subnormal (1e-40, 1e-40)`, `large (1e30, 1e30)`, and `small (1e-30, 1e-30)` all **PASS** (0 ULP on finite, no overflow/underflow) on both AVX2 8-wide and scalar tail.
