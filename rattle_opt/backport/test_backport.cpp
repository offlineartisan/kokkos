#include "kokkos_simd_backport.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

    // Verify accuracy bounds and tail-handling (non-multiple of 16)
    bool ok = (acc_exp.max_ulp <= 1) && (acc_tanh.max_abs < 1e-6) && (acc_hypot.max_ulp <= 2);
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
    }

    if (!ok) {
        std::fprintf(stderr, "ACCURACY CHECK FAILED!\n");
        return 1;
    }
    std::printf("\nAll accuracy and tail-length checks PASSED.\n");
    return 0;
}
