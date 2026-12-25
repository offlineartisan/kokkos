#pragma once

// Self-contained C++17 AVX2+FMA backport of the 2x-unrolled Kokkos SIMD math
// kernels (`kokkos_simd_exp_f32`, `kokkos_simd_tanh_f32`, `kokkos_simd_hypot_f32`,
// `kokkos_simd_softmax_f32`).
//
// NOTE: Rattle formal verification proofs cover ONLY the Rattle implementation
// in `rattle_opt/src/lib.rt`, NOT this C++17 AVX2+FMA backport.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <limits>

namespace kokkos_simd_backport {

namespace detail {

// Binary32 exp constants (Estrin degree-5 on [-ln(2)/2, ln(2)/2]).
constexpr float INV_LN2    =  1.4426950408889634f;
constexpr float NEG_LN2_HI = -0.693145751953125f;
constexpr float NEG_LN2_LO = -1.428606765330187e-6f;
constexpr float EXP_C0     =  0.5f;
constexpr float EXP_C1     =  0.1666666716337204f;
constexpr float EXP_C2     =  0.041666485369205475f;
constexpr float EXP_C3     =  0.008333360776305199f;
constexpr float EXP_C4     =  0.0013930435525253415f;
constexpr float EXP_C5     =  0.00019852761761285365f;

constexpr float   MAGIC_F32 = 12582912.0f;
constexpr int32_t MAGIC_I32 = 0x4b400000;

inline float pow2i_scalar(int32_t e) noexcept {
    uint32_t bits = static_cast<uint32_t>(e + 127) << 23;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

inline __m256 pow2i_f32x8(__m256i e) noexcept {
    __m256i biased = _mm256_add_epi32(e, _mm256_set1_epi32(127));
    __m256i bits = _mm256_slli_epi32(biased, 23);
    return _mm256_castsi256_ps(bits);
}

inline float exp_scalar(float x) noexcept {
    if (x < -87.3f) {
        return 0.0f;
    }
    if (x > 88.7f) {
        return std::numeric_limits<float>::infinity();
    }
    float q = std::nearbyint(x * INV_LN2);
    float r = std::fma(q, NEG_LN2_LO, std::fma(q, NEG_LN2_HI, x));
    float r2 = r * r;
    float r4 = r2 * r2;
    float p01 = std::fma(EXP_C1, r, EXP_C0);
    float p23 = std::fma(EXP_C3, r, EXP_C2);
    float p45 = std::fma(EXP_C5, r, EXP_C4);
    float p0123 = std::fma(p23, r2, p01);
    float poly = std::fma(p45, r4, p0123);
    float p = std::fma(poly, r2, r + 1.0f);
    int32_t qi = static_cast<int32_t>(q);
    int32_t e1 = qi >> 1;
    int32_t e2 = qi - e1;
    return (p * pow2i_scalar(e1)) * pow2i_scalar(e2);
}

inline __m256 exp_f32x8(__m256 x) noexcept {
    const __m256 lo = _mm256_set1_ps(-87.3f);
    const __m256 hi = _mm256_set1_ps(88.7f);
    const __m256 magic_f = _mm256_set1_ps(MAGIC_F32);
    const __m256i magic_i = _mm256_set1_epi32(MAGIC_I32);

    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo), hi);
    __m256 q_magic = _mm256_fmadd_ps(xc, _mm256_set1_ps(INV_LN2), magic_f);
    __m256 q = _mm256_sub_ps(q_magic, magic_f);
    __m256i qi = _mm256_sub_epi32(_mm256_castps_si256(q_magic), magic_i);

    __m256 r = _mm256_fmadd_ps(
        q, _mm256_set1_ps(NEG_LN2_LO),
        _mm256_fmadd_ps(q, _mm256_set1_ps(NEG_LN2_HI), xc));

    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 r4 = _mm256_mul_ps(r2, r2);
    __m256 p01 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C1), r, _mm256_set1_ps(EXP_C0));
    __m256 p23 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C3), r, _mm256_set1_ps(EXP_C2));
    __m256 p45 = _mm256_fmadd_ps(_mm256_set1_ps(EXP_C5), r, _mm256_set1_ps(EXP_C4));
    __m256 p0123 = _mm256_fmadd_ps(p23, r2, p01);
    __m256 poly = _mm256_fmadd_ps(p45, r4, p0123);
    __m256 p = _mm256_fmadd_ps(poly, r2, _mm256_add_ps(r, _mm256_set1_ps(1.0f)));

    __m256i e1 = _mm256_srai_epi32(qi, 1);
    __m256i e2 = _mm256_sub_epi32(qi, e1);
    __m256 y = _mm256_mul_ps(_mm256_mul_ps(p, pow2i_f32x8(e1)), pow2i_f32x8(e2));

    __m256 under = _mm256_cmp_ps(x, lo, _CMP_LT_OQ);
    __m256 over = _mm256_cmp_ps(x, hi, _CMP_GT_OQ);
    __m256 y0 = _mm256_blendv_ps(y, _mm256_setzero_ps(), under);
    __m256 res = _mm256_blendv_ps(y0, _mm256_set1_ps(std::numeric_limits<float>::infinity()), over);
    return _mm256_blendv_ps(res, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
}

inline float tanh_scalar(float x) noexcept {
    if (std::isnan(x)) {
        return x;
    }
    float ax = std::fabs(x);
    float xc = ax < 9.5f ? ax : 9.5f;
    float t = xc + xc;
    float q = std::nearbyint(t * INV_LN2);
    int32_t qi = static_cast<int32_t>(q);
    float pow2q = pow2i_scalar(qi);
    float r = std::fma(q, NEG_LN2_LO, std::fma(q, NEG_LN2_HI, t));
    float r2 = r * r;
    float r4 = r2 * r2;
    float q0 = std::fma(r, EXP_C1, EXP_C0);
    float q1 = std::fma(r, EXP_C3, EXP_C2);
    float q2 = std::fma(r, EXP_C5, EXP_C4);
    float p = std::fma(r4, q2, std::fma(r2, q1, q0));
    float y = std::fma(r2, p, r);
    float em1 = std::fma(y, pow2q, pow2q - 1.0f);
    float z = em1 / (em1 + 2.0f);
    return std::copysign(z, x);
}

inline __m256 tanh_f32x8(__m256 x) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 magic_f = _mm256_set1_ps(MAGIC_F32);
    const __m256i magic_i = _mm256_set1_epi32(MAGIC_I32);

    __m256 sign = _mm256_and_ps(x, sign_mask);
    __m256 ax = _mm256_andnot_ps(sign_mask, x);
    __m256 xc = _mm256_min_ps(ax, _mm256_set1_ps(9.5f));
    __m256 t = _mm256_add_ps(xc, xc);

    __m256 q_magic = _mm256_fmadd_ps(t, _mm256_set1_ps(INV_LN2), magic_f);
    __m256 q = _mm256_sub_ps(q_magic, magic_f);
    __m256i qi = _mm256_sub_epi32(_mm256_castps_si256(q_magic), magic_i);
    __m256 pow2q = pow2i_f32x8(qi);

    __m256 r = _mm256_fmadd_ps(
        q, _mm256_set1_ps(NEG_LN2_LO),
        _mm256_fmadd_ps(q, _mm256_set1_ps(NEG_LN2_HI), t));

    __m256 r2 = _mm256_mul_ps(r, r);
    __m256 r4 = _mm256_mul_ps(r2, r2);
    __m256 q0 = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C1), _mm256_set1_ps(EXP_C0));
    __m256 q1 = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C3), _mm256_set1_ps(EXP_C2));
    __m256 q2 = _mm256_fmadd_ps(r, _mm256_set1_ps(EXP_C5), _mm256_set1_ps(EXP_C4));
    __m256 p = _mm256_fmadd_ps(r4, q2, _mm256_fmadd_ps(r2, q1, q0));
    __m256 y = _mm256_fmadd_ps(r2, p, r);

    __m256 em1 = _mm256_fmadd_ps(y, pow2q, _mm256_sub_ps(pow2q, _mm256_set1_ps(1.0f)));
    __m256 z = _mm256_div_ps(em1, _mm256_add_ps(em1, _mm256_set1_ps(2.0f)));
    z = _mm256_blendv_ps(z, x, _mm256_cmp_ps(x, x, _CMP_UNORD_Q));
    return _mm256_or_ps(z, sign);
}

inline float hypot_scalar(float a, float b) noexcept {
    float aa = std::fabs(a);
    float bb = std::fabs(b);
    const float inf = std::numeric_limits<float>::infinity();
    if (aa == inf || bb == inf) {
        return inf;
    }
    if (std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    float mn = aa < bb ? aa : bb;
    float mx = aa < bb ? bb : aa;
    if (mx == 0.0f) {
        return 0.0f;
    }
    float q = mn / mx;
    return mx * std::sqrt(std::fma(q, q, 1.0f));
}

inline __m256 hypot_f32x8(__m256 a, __m256 b) noexcept {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 inf = _mm256_set1_ps(std::numeric_limits<float>::infinity());

    __m256 aa = _mm256_andnot_ps(sign_mask, a);
    __m256 bb = _mm256_andnot_ps(sign_mask, b);
    __m256 mn = _mm256_min_ps(aa, bb);
    __m256 mx = _mm256_max_ps(aa, bb);
    __m256 z = _mm256_cmp_ps(mx, zero, _CMP_EQ_OQ);
    __m256 safe_mx = _mm256_blendv_ps(mx, one, z);
    __m256 q = _mm256_div_ps(mn, safe_mx);
    __m256 h = _mm256_mul_ps(safe_mx, _mm256_sqrt_ps(_mm256_fmadd_ps(q, q, one)));
    __m256 h0 = _mm256_blendv_ps(h, zero, z);

    __m256 nan_mask = _mm256_or_ps(
        _mm256_cmp_ps(a, a, _CMP_UNORD_Q),
        _mm256_cmp_ps(b, b, _CMP_UNORD_Q));
    __m256 h1 = _mm256_blendv_ps(h0, _mm256_set1_ps(std::numeric_limits<float>::quiet_NaN()), nan_mask);

    __m256 inf_mask = _mm256_or_ps(
        _mm256_cmp_ps(aa, inf, _CMP_EQ_OQ),
        _mm256_cmp_ps(bb, inf, _CMP_EQ_OQ));
    return _mm256_blendv_ps(h1, inf, inf_mask);
}

inline float hmax_f32x8(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 m4 = _mm_max_ps(lo, hi);
    __m128 m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    __m128 m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    return _mm_cvtss_f32(m1);
}

inline float hsum_f32x8(__m256 v) noexcept {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s4 = _mm_add_ps(lo, hi);
    __m128 s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    __m128 s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    return _mm_cvtss_f32(s1);
}

} // namespace detail

inline void kokkos_simd_exp_f32(const float* __restrict inp, float* __restrict out, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::exp_f32x8(v0);
        __m256 y1 = detail::exp_f32x8(v1);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        _mm256_storeu_ps(out + i, detail::exp_f32x8(v));
    }
    for (; i < n; ++i) {
        out[i] = detail::exp_scalar(inp[i]);
    }
}

inline void kokkos_simd_tanh_f32(const float* __restrict inp, float* __restrict out, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::tanh_f32x8(v0);
        __m256 y1 = detail::tanh_f32x8(v1);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        _mm256_storeu_ps(out + i, detail::tanh_f32x8(v));
    }
    for (; i < n; ++i) {
        out[i] = detail::tanh_scalar(inp[i]);
    }
}

inline void kokkos_simd_hypot_f32(const float* __restrict a, const float* __restrict b, float* __restrict out, std::size_t n) noexcept {
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 va0 = _mm256_loadu_ps(a + i);
        __m256 vb0 = _mm256_loadu_ps(b + i);
        __m256 va1 = _mm256_loadu_ps(a + i + 8);
        __m256 vb1 = _mm256_loadu_ps(b + i + 8);
        __m256 y0 = detail::hypot_f32x8(va0, vb0);
        __m256 y1 = detail::hypot_f32x8(va1, vb1);
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, detail::hypot_f32x8(va, vb));
    }
    for (; i < n; ++i) {
        out[i] = detail::hypot_scalar(a[i], b[i]);
    }
}

inline void kokkos_simd_softmax_f32(const float* __restrict inp, float* __restrict out, std::size_t n) noexcept {
    if (n == 0) {
        return;
    }

    // Pass 1: find maximum (2x-unrolled 8-wide -> 8-wide -> scalar tail).
    __m256 m0 = _mm256_set1_ps(inp[0]);
    __m256 m1 = m0;
    std::size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        m0 = _mm256_max_ps(m0, v0);
        m1 = _mm256_max_ps(m1, v1);
    }
    __m256 m = _mm256_max_ps(m0, m1);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        m = _mm256_max_ps(m, v);
    }
    float max_val = detail::hmax_f32x8(m);
    for (; i < n; ++i) {
        if (inp[i] > max_val) {
            max_val = inp[i];
        }
    }

    // Pass 2: fused exp(x - max) + sum (2x-unrolled 8-wide -> 8-wide -> scalar tail).
    const __m256 vmax = _mm256_set1_ps(max_val);
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(inp + i);
        __m256 v1 = _mm256_loadu_ps(inp + i + 8);
        __m256 y0 = detail::exp_f32x8(_mm256_sub_ps(v0, vmax));
        __m256 y1 = detail::exp_f32x8(_mm256_sub_ps(v1, vmax));
        _mm256_storeu_ps(out + i, y0);
        _mm256_storeu_ps(out + i + 8, y1);
        s0 = _mm256_add_ps(s0, y0);
        s1 = _mm256_add_ps(s1, y1);
    }
    __m256 sv = _mm256_add_ps(s0, s1);
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(inp + i);
        __m256 y = detail::exp_f32x8(_mm256_sub_ps(v, vmax));
        _mm256_storeu_ps(out + i, y);
        sv = _mm256_add_ps(sv, y);
    }
    float sum = detail::hsum_f32x8(sv);
    for (; i < n; ++i) {
        float y = detail::exp_scalar(inp[i] - max_val);
        out[i] = y;
        sum += y;
    }

    // Pass 3: normalize by 1 / sum (2x-unrolled 8-wide -> 8-wide -> scalar tail).
    const float inv = 1.0f / sum;
    const __m256 vinv = _mm256_set1_ps(inv);
    i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(out + i);
        __m256 v1 = _mm256_loadu_ps(out + i + 8);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v0, vinv));
        _mm256_storeu_ps(out + i + 8, _mm256_mul_ps(v1, vinv));
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(out + i);
        _mm256_storeu_ps(out + i, _mm256_mul_ps(v, vinv));
    }
    for (; i < n; ++i) {
        out[i] *= inv;
    }
}

} // namespace kokkos_simd_backport
