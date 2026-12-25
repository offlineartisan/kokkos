# Target Sheet: Kokkos SIMD Math (`exp`, `tanh`, `hypot`)

## 1. Target Functions

- **Upstream file**: `simd/src/Kokkos_SIMD_Common_Math.hpp`
  - `KOKKOS_IMPL_SIMD_UNARY_FUNCTION(exp)` (line 123)
  - `KOKKOS_IMPL_SIMD_UNARY_FUNCTION(tanh)` (line 138)
  - `KOKKOS_IMPL_SIMD_BINARY_FUNCTION(hypot)` (line 175)
- **Upstream implementation**: For every `NonScalarAbi` (including AVX2 `basic_simd<float, avx2_fixed_size>`), `KOKKOS_IMPL_SIMD_UNARY_FUNCTION_NON_SCALAR` (lines 101–109) and `KOKKOS_IMPL_SIMD_BINARY_FUNCTION_NON_SCALAR` (lines 147–160) unpack lanes into a stack array `T vals[simd_type::size()]` and call scalar `Kokkos::exp(a[i])`, `Kokkos::tanh(a[i])`, and `Kokkos::hypot(a[i], b[i])` per lane, then reload the SIMD register.
- **Intel SVML caveat**: `simd/src/impl/Kokkos_SIMD_Impl_AVX2.hpp` (line 1690–1695) provides `_mm256_exp_ps(v)` **only** when `KOKKOS_HAVE_INTEL_SVML` is defined. `tanh` and `hypot` have no AVX2 SIMD override at all. On standard GCC/Clang builds without Intel SVML, all three functions execute the scalar per-lane fallback in `Kokkos_SIMD_Common_Math.hpp`.
- **Rattle exported kernels** (`rattle_opt/src/lib.rt`, 2× unrolled 8-wide AVX2+FMA with 8-wide and scalar tails):
  - `kokkos_simd_exp_f32(inp: &[f32], out: &mut [f32])`
  - `kokkos_simd_tanh_f32(inp: &[f32], out: &mut [f32])`
  - `kokkos_simd_hypot_f32(a: &[f32], b: &[f32], out: &mut [f32])`
- **C++17 AVX2+FMA backport** (`rattle_opt/backport/kokkos_simd_backport.hpp`):
  - Header-only `<immintrin.h>` mirror of the same 2×-unrolled kernels. Note: Rattle formal verification proofs cover **only** `rattle_opt/src/lib.rt`, not the C++17 backport.

## 2. Honest Baseline Definition

- Because `Kokkos_SIMD_Common_Math.hpp` executes a scalar `Kokkos::FUNC(a[i])` loop per lane on GCC/Clang (which delegates to `std::expf` / `std::tanhf` / `std::hypotf` on host), a `-O3 -march=native` C++ scalar loop over `std::expf`, `std::tanhf`, and `std::hypotf` is the faithful baseline for Kokkos SIMD on x86_64 without Intel SVML.
- **Benchmark hygiene** (`rattle_opt/bench/bench.cpp` and `rattle_opt/backport/test_backport.cpp`):
  - Scalar loops and backport loops are marked `__attribute__((noinline))` (Rattle kernels are called via `dlsym` function pointers).
  - Every timed iteration is followed by `do_not_optimize(ptr)` (`asm volatile("" : : "r"(p) : "memory")`), preventing dead-code elimination (DCE) and loop hoisting.
  - Timing uses `WARMUP = 20` iterations followed by `TRIALS = 41` × `ITERS = 20` over `N = 65536` deterministic `std::mt19937(42)` floats, reporting median `ns/elem`.

## 3. `dsp_core` Proof Reuse

All three Rattle kernels in `rattle_opt/src/lib.rt` are built directly on `@rattle_dsp_proofs//dsp_core` verified building blocks:

| Kernel | Reused `dsp_core` primitives |
| :--- | :--- |
| `kokkos_simd_exp_f32` | `cw_reduce_fma32`, `cw_reduce_fma_f32x8`, `exp_estrin5_fma32`, `exp_estrin5_fma_f32x8`, `pow2i_f32`, `pow2i_f32x8`, `f32x8_to_i32x8`, `mul32` |
| `kokkos_simd_tanh_f32` | `kokkos_exp_scalar` / `kokkos_exp_f32x8`, `tanh_rational32`, `tanh_rational_f32x8`, `add32`, `sub32` |
| `kokkos_simd_hypot_f32` | `hypot_core_fma32`, `hypot_core_fma_f32x8` |

## 4. Numerical Contract & Known Gaps

- **Regime**:
  - `exp_f32`: **Regime B** (≤ 1 ULP on normal finite domain `[-87.3, 88.7]`; verified ≤ 1 ULP on `[-20, 20]`).
  - `hypot_f32`: **Regime B** (≤ 2 ULP on finite non-overflowing/non-underflowing pairs, including `1e30` and `1e-30` via `max * sqrt(1 + (min/max)^2)` scaling; 0 ULP on `1e30`, `1e-30`, and `1e-40` subnormals).
  - `tanh_f32`: **Regime C** (≤ `6e-8` max absolute error on `[-10, 10]`, but **not** ULP-accurate near 0).

### Known Numerical & Special-Case Gaps

1. **`tanh_f32` near-zero catastrophic cancellation**: Computing `em1 = exp(2|x|) - 1` loses precision for small `|x|` (e.g., at `x = 1e-5f`, abs error is `1.348e-08` but relative error is **`1.348e-03` (14,822 ULP)**; at subnormal `1e-40f`, `exp(2e-40) == 1.0f` so `tanh` flushes to `0.0`). Fixing this requires an `expm1` or odd-polynomial branch for `|x| < ~0.5`.
2. **`NaN` propagation on AVX2 8-wide paths**: x86 `_mm256_min_ps` / `_mm256_max_ps` return the second operand when the first is `NaN`. As a result:
   - `exp_f32x8(NaN)` clamps to `-87.3f` and returns `1.21924e-38` instead of `NaN`.
   - `tanh_f32x8(NaN)` inherits `exp_f32x8(NaN)` and returns `-1.0f` instead of `NaN`.
   - `hypot_f32x8(NaN, 1.0f)` evaluates `min = 1.0, max = 1.0` and returns `1.41421` instead of `NaN`.
   (Scalar tails propagate `NaN` correctly.)
3. **`hypot_f32(+Inf, NaN)`**: Returns `NaN` instead of IEEE 754 `+Inf`.
4. **`exp_f32` subnormal underflow**: Inputs in `(-103.97, -87.3)` (e.g. `-90.0f`, ref `8.194e-40`) are flushed to `0.0f` due to the `-87.3f` underflow clamp.
5. **`tanh_f32(-0.0f)`**: Returns `+0.0f` instead of `-0.0f` (sign bit of zero is not preserved).
