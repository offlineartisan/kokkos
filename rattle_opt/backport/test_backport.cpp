#include "kokkos_simd_backport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

static inline void do_not_optimize(const void* p) {
    asm volatile("" : : "r"(p) : "memory");
}

static inline uint32_t float_to_ordered(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline uint32_t ulp_diff(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return UINT32_MAX;
    if (a == b) return 0; // handles +0.0 == -0.0
    uint32_t oa = float_to_ordered(a);
    uint32_t ob = float_to_ordered(b);
    return oa > ob ? (oa - ob) : (ob - oa);
}

struct Accuracy {
    double max_abs = 0.0;
    double max_rel = 0.0;
    uint32_t max_ulp = 0;
};

static Accuracy check_accuracy(const std::vector<float>& ref, const std::vector<float>& got) {
    Accuracy acc;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = static_cast<double>(ref[i]);
        double g = static_cast<double>(got[i]);
        double abs_err = std::fabs(g - r);
        double rel_err = (r != 0.0) ? (abs_err / std::fabs(r)) : abs_err;
        uint32_t ulp = ulp_diff(ref[i], got[i]);
        if (abs_err > acc.max_abs) acc.max_abs = abs_err;
        if (rel_err > acc.max_rel) acc.max_rel = rel_err;
        if (ulp > acc.max_ulp) acc.max_ulp = ulp;
    }
    return acc;
}

template <typename Fn>
static double bench_median_ns_per_elem(Fn&& fn, size_t n, int warmup_iters, int trials, int iters_per_trial) {
    for (int i = 0; i < warmup_iters; ++i) {
        fn();
    }
    std::vector<double> samples;
    samples.reserve(trials);
    for (int t = 0; t < trials; ++t) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters_per_trial; ++i) {
            fn();
        }
        auto t1 = std::chrono::steady_clock::now();
        double ns = std::chrono::duration<double, std::nano>(t1 - t0).count();
        samples.push_back(ns / (static_cast<double>(iters_per_trial) * static_cast<double>(n)));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

__attribute__((noinline))
static void scalar_exp_loop(const float* __restrict inp, float* __restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::expf(inp[i]);
    }
}

__attribute__((noinline))
static void scalar_tanh_loop(const float* __restrict inp, float* __restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::tanhf(inp[i]);
    }
}

__attribute__((noinline))
static void scalar_hypot_loop(const float* __restrict a, const float* __restrict b, float* __restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::hypotf(a[i], b[i]);
    }
}

__attribute__((noinline))
static void backport_exp_loop(const float* __restrict inp, float* __restrict out, size_t n) {
    kokkos_simd_backport::kokkos_simd_exp_f32(inp, out, n);
}

__attribute__((noinline))
static void backport_tanh_loop(const float* __restrict inp, float* __restrict out, size_t n) {
    kokkos_simd_backport::kokkos_simd_tanh_f32(inp, out, n);
}

__attribute__((noinline))
static void backport_hypot_loop(const float* __restrict a, const float* __restrict b, float* __restrict out, size_t n) {
    kokkos_simd_backport::kokkos_simd_hypot_f32(a, b, out, n);
}

__attribute__((noinline))
static void scalar_softmax_batch(const float* __restrict inp, float* __restrict out, size_t batch, size_t dim) {
    for (size_t b = 0; b < batch; ++b) {
        const float* __restrict x = inp + b * dim;
        float* __restrict y = out + b * dim;
        if (dim == 0) continue;
        float max_val = x[0];
        for (size_t i = 1; i < dim; ++i) {
            if (x[i] > max_val) max_val = x[i];
        }
        float sum = 0.0f;
        for (size_t i = 0; i < dim; ++i) {
            float e = std::expf(x[i] - max_val);
            y[i] = e;
            sum += e;
        }
        float inv = 1.0f / sum;
        for (size_t i = 0; i < dim; ++i) {
            y[i] *= inv;
        }
    }
}

__attribute__((noinline))
static void backport_softmax_batch(const float* __restrict inp, float* __restrict out, size_t batch, size_t dim) {
    for (size_t b = 0; b < batch; ++b) {
        kokkos_simd_backport::kokkos_simd_softmax_f32(inp + b * dim, out + b * dim, dim);
    }
}

static double max_row_sum_err(const std::vector<float>& probs, size_t batch, size_t dim) {
    double max_err = 0.0;
    for (size_t b = 0; b < batch; ++b) {
        double s = 0.0;
        for (size_t i = 0; i < dim; ++i) {
            s += static_cast<double>(probs[b * dim + i]);
        }
        double err = std::fabs(s - 1.0);
        if (err > max_err) max_err = err;
    }
    return max_err;
}

static void run_edge_case_audit() {
    const float pos_zero = +0.0f;
    const float neg_zero = -0.0f;
    const float pos_inf  =  std::numeric_limits<float>::infinity();
    const float neg_inf  = -std::numeric_limits<float>::infinity();
    const float qnan     =  std::numeric_limits<float>::quiet_NaN();

    auto fmt_status_unary = [](float ref, float got, uint32_t ulp_tol, double abs_tol) -> const char* {
        if (std::isnan(ref)) return std::isnan(got) ? "PASS" : "FAIL(NaN)";
        if (std::isinf(ref)) return (std::isinf(got) && std::signbit(ref) == std::signbit(got)) ? "PASS" : "FAIL(Inf)";
        if (std::isnan(got) || std::isinf(got)) return "FAIL(non-finite)";
        uint32_t u = ulp_diff(ref, got);
        double ae = std::fabs(static_cast<double>(got) - static_cast<double>(ref));
        if (u <= ulp_tol) return "PASS";
        if (ae <= abs_tol) return "WARN(abs-only)";
        return "FAIL";
    };

    std::printf("\n=== Edge-Case & Numerical Audit (SIMD 8-wide + Scalar tail) ===\n");

    // 1. exp edge cases
    struct UnaryCase { const char* name; float x; };
    const UnaryCase exp_cases[] = {
        {"+0.0",       pos_zero},
        {"-0.0",       neg_zero},
        {"+Inf",       pos_inf},
        {"-Inf",       neg_inf},
        {"NaN",        qnan},
        {"subnormal",  1e-40f},
        {"underflow", -90.0f},
        {"overflow",   90.0f},
    };
    std::printf("\n[exp_f32]\n");
    std::printf("%-12s | %12s | %12s | %12s | %10s | %10s | %7s | %s\n",
                "Case", "Ref", "SIMD(8w)", "ScalarTail", "AbsErr", "RelErr", "ULP", "Status");
    std::printf("-------------+--------------+--------------+--------------+------------+------------+---------+----------------\n");
    for (const auto& c : exp_cases) {
        float in_vec[8] = {c.x, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float out_vec[8] = {};
        float out_sc = 0.0f;
        backport_exp_loop(in_vec, out_vec, 8);
        backport_exp_loop(&c.x, &out_sc, 1);
        float ref = std::expf(c.x);
        double ae = std::fabs(static_cast<double>(out_vec[0]) - static_cast<double>(ref));
        double re = (ref != 0.0f && std::isfinite(ref)) ? ae / std::fabs(static_cast<double>(ref)) : ae;
        uint32_t ulp = ulp_diff(ref, out_vec[0]);
        const char* st = fmt_status_unary(ref, out_vec[0], 1, 1e-6);
        std::printf("%-12s | %12.6g | %12.6g | %12.6g | %10.3e | %10.3e | %7u | %s\n",
                    c.name, ref, out_vec[0], out_sc, ae, re, ulp, st);
    }

    // 2. tanh edge cases
    const UnaryCase tanh_cases[] = {
        {"+0.0",       pos_zero},
        {"-0.0",       neg_zero},
        {"+Inf",       pos_inf},
        {"-Inf",       neg_inf},
        {"NaN",        qnan},
        {"subnormal",  1e-40f},
        {"near0 1e-5", 1e-5f},
        {"near0 1e-3", 1e-3f},
    };
    std::printf("\n[tanh_f32]\n");
    std::printf("%-12s | %12s | %12s | %12s | %10s | %10s | %7s | %s\n",
                "Case", "Ref", "SIMD(8w)", "ScalarTail", "AbsErr", "RelErr", "ULP", "Status");
    std::printf("-------------+--------------+--------------+--------------+------------+------------+---------+----------------\n");
    for (const auto& c : tanh_cases) {
        float in_vec[8] = {c.x, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float out_vec[8] = {};
        float out_sc = 0.0f;
        backport_tanh_loop(in_vec, out_vec, 8);
        backport_tanh_loop(&c.x, &out_sc, 1);
        float ref = std::tanhf(c.x);
        double ae = std::fabs(static_cast<double>(out_vec[0]) - static_cast<double>(ref));
        double re = (ref != 0.0f && std::isfinite(ref)) ? ae / std::fabs(static_cast<double>(ref)) : ae;
        uint32_t ulp = ulp_diff(ref, out_vec[0]);
        const char* st = fmt_status_unary(ref, out_vec[0], 4, 1e-6);
        std::printf("%-12s | %12.6g | %12.6g | %12.6g | %10.3e | %10.3e | %7u | %s\n",
                    c.name, ref, out_vec[0], out_sc, ae, re, ulp, st);
    }

    // 3. hypot edge cases
    struct BinaryCase { const char* name; float a; float b; };
    const BinaryCase hypot_cases[] = {
        {"(+0,+0)",     pos_zero, pos_zero},
        {"(-0,-0)",     neg_zero, neg_zero},
        {"(+Inf,1)",    pos_inf,  1.0f},
        {"(-Inf,1)",    neg_inf,  1.0f},
        {"(+Inf,NaN)",  pos_inf,  qnan},
        {"(NaN,1)",     qnan,     1.0f},
        {"subnormal",   1e-40f,   1e-40f},
        {"large 1e30",  1e30f,    1e30f},
        {"small 1e-30", 1e-30f,   1e-30f},
    };
    std::printf("\n[hypot_f32]\n");
    std::printf("%-12s | %12s | %12s | %12s | %10s | %10s | %7s | %s\n",
                "Case", "Ref", "SIMD(8w)", "ScalarTail", "AbsErr", "RelErr", "ULP", "Status");
    std::printf("-------------+--------------+--------------+--------------+------------+------------+---------+----------------\n");
    for (const auto& c : hypot_cases) {
        float a_vec[8] = {c.a, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float b_vec[8] = {c.b, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float out_vec[8] = {};
        float out_sc = 0.0f;
        backport_hypot_loop(a_vec, b_vec, out_vec, 8);
        backport_hypot_loop(&c.a, &c.b, &out_sc, 1);
        float ref = std::hypotf(c.a, c.b);
        double ae = std::fabs(static_cast<double>(out_vec[0]) - static_cast<double>(ref));
        double re = (ref != 0.0f && std::isfinite(ref)) ? ae / std::fabs(static_cast<double>(ref)) : ae;
        uint32_t ulp = ulp_diff(ref, out_vec[0]);
        const char* st = fmt_status_unary(ref, out_vec[0], 2, 1e-6);
        std::printf("%-12s | %12.6g | %12.6g | %12.6g | %10.3e | %10.3e | %7u | %s\n",
                    c.name, ref, out_vec[0], out_sc, ae, re, ulp, st);
    }
}

int main() {
    constexpr size_t N = 65536;
    constexpr int WARMUP = 20;
    constexpr int TRIALS = 41;
    constexpr int ITERS = 20;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist_exp(-20.0f, 20.0f);
    std::uniform_real_distribution<float> dist_tanh(-10.0f, 10.0f);
    std::uniform_real_distribution<float> dist_hypot(-1000.0f, 1000.0f);

    std::vector<float> in_exp(N), in_tanh(N), in_ha(N), in_hb(N);
    for (size_t i = 0; i < N; ++i) {
        in_exp[i] = dist_exp(rng);
        in_tanh[i] = dist_tanh(rng);
        in_ha[i] = dist_hypot(rng);
        in_hb[i] = dist_hypot(rng);
    }

    std::vector<float> ref(N), got(N);

    std::printf("C++17 AVX2+FMA Backport Benchmark\n");
    std::printf("N = %zu floats, warmup = %d, trials = %d, iters/trial = %d\n\n", N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10s | %12s | %8s | %10s | %10s | %7s\n",
                "Kernel", "Scalar(ns)", "Backport(ns)", "Speedup", "MaxAbsErr", "MaxRelErr", "MaxULP");
    std::printf("-------------------------+------------+--------------+----------+------------+------------+--------\n");

    // 1. exp
    scalar_exp_loop(in_exp.data(), ref.data(), N);
    backport_exp_loop(in_exp.data(), got.data(), N);
    Accuracy acc_exp = check_accuracy(ref, got);
    double t_exp_scalar = bench_median_ns_per_elem([&]() {
        scalar_exp_loop(in_exp.data(), ref.data(), N);
        do_not_optimize(ref.data());
    }, N, WARMUP, TRIALS, ITERS);
    double t_exp_bp = bench_median_ns_per_elem([&]() {
        backport_exp_loop(in_exp.data(), got.data(), N);
        do_not_optimize(got.data());
    }, N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %12.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "kokkos_simd_exp_f32", t_exp_scalar, t_exp_bp,
                t_exp_scalar / t_exp_bp, acc_exp.max_abs, acc_exp.max_rel, acc_exp.max_ulp);

    // 2. tanh
    scalar_tanh_loop(in_tanh.data(), ref.data(), N);
    backport_tanh_loop(in_tanh.data(), got.data(), N);
    Accuracy acc_tanh = check_accuracy(ref, got);
    double t_tanh_scalar = bench_median_ns_per_elem([&]() {
        scalar_tanh_loop(in_tanh.data(), ref.data(), N);
        do_not_optimize(ref.data());
    }, N, WARMUP, TRIALS, ITERS);
    double t_tanh_bp = bench_median_ns_per_elem([&]() {
        backport_tanh_loop(in_tanh.data(), got.data(), N);
        do_not_optimize(got.data());
    }, N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %12.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "kokkos_simd_tanh_f32", t_tanh_scalar, t_tanh_bp,
                t_tanh_scalar / t_tanh_bp, acc_tanh.max_abs, acc_tanh.max_rel, acc_tanh.max_ulp);

    // 3. hypot
    scalar_hypot_loop(in_ha.data(), in_hb.data(), ref.data(), N);
    backport_hypot_loop(in_ha.data(), in_hb.data(), got.data(), N);
    Accuracy acc_hypot = check_accuracy(ref, got);
    double t_hypot_scalar = bench_median_ns_per_elem([&]() {
        scalar_hypot_loop(in_ha.data(), in_hb.data(), ref.data(), N);
        do_not_optimize(ref.data());
    }, N, WARMUP, TRIALS, ITERS);
    double t_hypot_bp = bench_median_ns_per_elem([&]() {
        backport_hypot_loop(in_ha.data(), in_hb.data(), got.data(), N);
        do_not_optimize(got.data());
    }, N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %12.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "kokkos_simd_hypot_f32", t_hypot_scalar, t_hypot_bp,
                t_hypot_scalar / t_hypot_bp, acc_hypot.max_abs, acc_hypot.max_rel, acc_hypot.max_ulp);

    // 4. Batched Transformer Softmax (128 x 512 = 65536 floats)
    constexpr size_t SM_BATCH = 128;
    constexpr size_t SM_DIM = 512;
    constexpr size_t SM_TOTAL = SM_BATCH * SM_DIM;
    std::uniform_real_distribution<float> dist_sm(-10.0f, 10.0f);
    std::vector<float> in_sm(SM_TOTAL);
    for (size_t i = 0; i < SM_TOTAL; ++i) {
        in_sm[i] = dist_sm(rng);
    }
    std::vector<float> ref_sm(SM_TOTAL), got_sm(SM_TOTAL);
    scalar_softmax_batch(in_sm.data(), ref_sm.data(), SM_BATCH, SM_DIM);
    backport_softmax_batch(in_sm.data(), got_sm.data(), SM_BATCH, SM_DIM);
    Accuracy acc_sm = check_accuracy(ref_sm, got_sm);
    double sm_sum_err = max_row_sum_err(got_sm, SM_BATCH, SM_DIM);
    double t_sm_scalar = bench_median_ns_per_elem([&]() {
        scalar_softmax_batch(in_sm.data(), ref_sm.data(), SM_BATCH, SM_DIM);
        do_not_optimize(ref_sm.data());
    }, SM_TOTAL, WARMUP, TRIALS, ITERS);
    double t_sm_bp = bench_median_ns_per_elem([&]() {
        backport_softmax_batch(in_sm.data(), got_sm.data(), SM_BATCH, SM_DIM);
        do_not_optimize(got_sm.data());
    }, SM_TOTAL, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %12.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "softmax_f32 (128x512)", t_sm_scalar, t_sm_bp,
                t_sm_scalar / t_sm_bp, acc_sm.max_abs, acc_sm.max_rel, acc_sm.max_ulp);
    std::printf("  softmax max |sum(p) - 1.0| across %zu rows = %.3e\n", SM_BATCH, sm_sum_err);

    // Verify accuracy bounds and tail-handling (non-multiple of 16)
    bool ok = (acc_exp.max_ulp <= 1) && (acc_tanh.max_abs < 1e-6) && (acc_hypot.max_ulp <= 2)
              && (acc_sm.max_abs < 1e-6) && (sm_sum_err < 1e-6);
    for (size_t tail_n : {size_t(0), size_t(1), size_t(7), size_t(8), size_t(15), size_t(17), size_t(23)}) {
        std::vector<float> r(tail_n), g(tail_n);
        scalar_exp_loop(in_exp.data(), r.data(), tail_n);
        backport_exp_loop(in_exp.data(), g.data(), tail_n);
        if (check_accuracy(r, g).max_ulp > 1) ok = false;

        scalar_tanh_loop(in_tanh.data(), r.data(), tail_n);
        backport_tanh_loop(in_tanh.data(), g.data(), tail_n);
        if (check_accuracy(r, g).max_abs >= 1e-6) ok = false;

        scalar_hypot_loop(in_ha.data(), in_hb.data(), r.data(), tail_n);
        backport_hypot_loop(in_ha.data(), in_hb.data(), g.data(), tail_n);
        if (check_accuracy(r, g).max_ulp > 2) ok = false;

        scalar_softmax_batch(in_sm.data(), r.data(), 1, tail_n);
        backport_softmax_batch(in_sm.data(), g.data(), 1, tail_n);
        if (check_accuracy(r, g).max_abs >= 1e-6) ok = false;
        if (tail_n > 0 && max_row_sum_err(g, 1, tail_n) >= 1e-6) ok = false;
    }

    if (!ok) {
        std::fprintf(stderr, "ACCURACY CHECK FAILED!\n");
        return 1;
    }
    std::printf("\nAll accuracy and tail-length checks PASSED.\n");
    run_edge_case_audit();
    return 0;
}
