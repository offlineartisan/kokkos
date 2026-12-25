#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <vector>

using UnaryFn = void (*)(const float*, size_t, float*, size_t);
using BinaryFn = void (*)(const float*, size_t, const float*, size_t, float*, size_t);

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
        out[i] = std::exp(inp[i]);
    }
}

__attribute__((noinline))
static void scalar_tanh_loop(const float* __restrict inp, float* __restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::tanh(inp[i]);
    }
}

__attribute__((noinline))
static void scalar_hypot_loop(const float* __restrict a, const float* __restrict b, float* __restrict out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = std::hypot(a[i], b[i]);
    }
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

int main(int argc, char** argv) {
    std::vector<std::string> candidates;
    if (argc > 1) {
        candidates.push_back(argv[1]);
    } else {
        candidates.push_back("bazel-bin/libkokkos_simd_rattle.so");
        candidates.push_back("../bazel-bin/libkokkos_simd_rattle.so");
        candidates.push_back("rattle_opt/bazel-bin/libkokkos_simd_rattle.so");
    }

    void* handle = nullptr;
    std::string loaded_path;
    for (const auto& path : candidates) {
        handle = dlopen(path.c_str(), RTLD_NOW);
        if (handle) {
            loaded_path = path;
            break;
        }
    }
    if (!handle) {
        std::fprintf(stderr, "Failed to dlopen libkokkos_simd_rattle.so: %s\n", dlerror());
        return 1;
    }

    auto exp_rattle = reinterpret_cast<UnaryFn>(dlsym(handle, "kokkos_simd_exp_f32"));
    auto tanh_rattle = reinterpret_cast<UnaryFn>(dlsym(handle, "kokkos_simd_tanh_f32"));
    auto hypot_rattle = reinterpret_cast<BinaryFn>(dlsym(handle, "kokkos_simd_hypot_f32"));
    auto softmax_rattle = reinterpret_cast<UnaryFn>(dlsym(handle, "kokkos_simd_softmax_f32"));
    if (!exp_rattle || !tanh_rattle || !hypot_rattle || !softmax_rattle) {
        std::fprintf(stderr, "Failed to resolve symbols: %s\n", dlerror());
        dlclose(handle);
        return 1;
    }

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

    std::printf("Loaded: %s\n", loaded_path.c_str());
    std::printf("N = %zu floats, warmup = %d, trials = %d, iters/trial = %d\n\n", N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10s | %10s | %8s | %10s | %10s | %7s\n",
                "Kernel", "Scalar(ns)", "Rattle(ns)", "Speedup", "MaxAbsErr", "MaxRelErr", "MaxULP");
    std::printf("-------------------------+------------+------------+----------+------------+------------+--------\n");

    // 1. exp
    scalar_exp_loop(in_exp.data(), ref.data(), N);
    exp_rattle(in_exp.data(), N, got.data(), N);
    Accuracy acc_exp = check_accuracy(ref, got);
    double t_exp_scalar = bench_median_ns_per_elem([&]() {
        scalar_exp_loop(in_exp.data(), ref.data(), N);
        do_not_optimize(ref.data());
    }, N, WARMUP, TRIALS, ITERS);
    double t_exp_rattle = bench_median_ns_per_elem([&]() {
        exp_rattle(in_exp.data(), N, got.data(), N);
        do_not_optimize(got.data());
    }, N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %10.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "kokkos_simd_exp_f32", t_exp_scalar, t_exp_rattle,
                t_exp_scalar / t_exp_rattle, acc_exp.max_abs, acc_exp.max_rel, acc_exp.max_ulp);

    // 2. tanh
    scalar_tanh_loop(in_tanh.data(), ref.data(), N);
    tanh_rattle(in_tanh.data(), N, got.data(), N);
    Accuracy acc_tanh = check_accuracy(ref, got);
    double t_tanh_scalar = bench_median_ns_per_elem([&]() {
        scalar_tanh_loop(in_tanh.data(), ref.data(), N);
        do_not_optimize(ref.data());
    }, N, WARMUP, TRIALS, ITERS);
    double t_tanh_rattle = bench_median_ns_per_elem([&]() {
        tanh_rattle(in_tanh.data(), N, got.data(), N);
        do_not_optimize(got.data());
    }, N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %10.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "kokkos_simd_tanh_f32", t_tanh_scalar, t_tanh_rattle,
                t_tanh_scalar / t_tanh_rattle, acc_tanh.max_abs, acc_tanh.max_rel, acc_tanh.max_ulp);

    // 3. hypot
    scalar_hypot_loop(in_ha.data(), in_hb.data(), ref.data(), N);
    hypot_rattle(in_ha.data(), N, in_hb.data(), N, got.data(), N);
    Accuracy acc_hypot = check_accuracy(ref, got);
    double t_hypot_scalar = bench_median_ns_per_elem([&]() {
        scalar_hypot_loop(in_ha.data(), in_hb.data(), ref.data(), N);
        do_not_optimize(ref.data());
    }, N, WARMUP, TRIALS, ITERS);
    double t_hypot_rattle = bench_median_ns_per_elem([&]() {
        hypot_rattle(in_ha.data(), N, in_hb.data(), N, got.data(), N);
        do_not_optimize(got.data());
    }, N, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %10.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "kokkos_simd_hypot_f32", t_hypot_scalar, t_hypot_rattle,
                t_hypot_scalar / t_hypot_rattle, acc_hypot.max_abs, acc_hypot.max_rel, acc_hypot.max_ulp);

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
    for (size_t b = 0; b < SM_BATCH; ++b) {
        softmax_rattle(in_sm.data() + b * SM_DIM, SM_DIM, got_sm.data() + b * SM_DIM, SM_DIM);
    }
    Accuracy acc_sm = check_accuracy(ref_sm, got_sm);
    double sm_sum_err = max_row_sum_err(got_sm, SM_BATCH, SM_DIM);
    double t_sm_scalar = bench_median_ns_per_elem([&]() {
        scalar_softmax_batch(in_sm.data(), ref_sm.data(), SM_BATCH, SM_DIM);
        do_not_optimize(ref_sm.data());
    }, SM_TOTAL, WARMUP, TRIALS, ITERS);
    double t_sm_rattle = bench_median_ns_per_elem([&]() {
        for (size_t b = 0; b < SM_BATCH; ++b) {
            softmax_rattle(in_sm.data() + b * SM_DIM, SM_DIM, got_sm.data() + b * SM_DIM, SM_DIM);
        }
        do_not_optimize(got_sm.data());
    }, SM_TOTAL, WARMUP, TRIALS, ITERS);
    std::printf("%-24s | %10.3f | %10.3f | %7.2fx | %10.3e | %10.3e | %7u\n",
                "softmax_f32 (128x512)", t_sm_scalar, t_sm_rattle,
                t_sm_scalar / t_sm_rattle, acc_sm.max_abs, acc_sm.max_rel, acc_sm.max_ulp);
    std::printf("  softmax max |sum(p) - 1.0| across %zu rows = %.3e\n", SM_BATCH, sm_sum_err);

    dlclose(handle);
    return 0;
}
