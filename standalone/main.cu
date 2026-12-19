// main.cu - test and benchmark harness for the GroupNorm kernels.
//
//   ./groupnorm_bench                 correctness tests + timing sweep
//   ./groupnorm_bench --csv FILE      also write the sweep to a CSV file
//   ./groupnorm_bench --quick         smaller sweep (stops at 2M elements)
//
// Phase 1 checks the kernels against the CPU gold on shapes covering every code
// path. Phase 2 times CPU, GPU, and GPU with PCIe copies over H = 2 .. 2048.
#include "groupnorm.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err_ = (call);                                                \
        if (err_ != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(err_), \
                    __FILE__, __LINE__);                                          \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

using Clock = std::chrono::steady_clock;

static double now_us() {
    return std::chrono::duration<double, std::micro>(Clock::now().time_since_epoch()).count();
}

// Median wall time of fn() in microseconds.
static double median_us(const std::function<void()>& fn, double budget_us, int min_reps = 5,
                        int max_reps = 2000) {
    fn();
    std::vector<double> t;
    const double stop = now_us() + budget_us;
    while ((static_cast<int>(t.size()) < min_reps || now_us() < stop) &&
           static_cast<int>(t.size()) < max_reps) {
        const double t0 = now_us();
        fn();
        t.push_back(now_us() - t0);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

struct Problem {
    int N, C, H, W, G;
    float offset;  // added to every input element
};

static void fill(std::vector<float>& v, std::mt19937& rng, float lo, float hi, float offset = 0.f) {
    std::uniform_real_distribution<float> d(lo, hi);
    for (auto& e : v) e = d(rng) + offset;
}

static bool check(const Problem& p, int sm_count, int bps) {
    const int HW = p.H * p.W;
    const size_t n = static_cast<size_t>(p.N) * p.C * HW;
    std::mt19937 rng(1234);
    std::vector<float> x(n), w(p.C), b(p.C), y_ref(n), y_gpu(n);
    std::vector<float> m_ref(p.N * p.G), r_ref(p.N * p.G), m_gpu(p.N * p.G), r_gpu(p.N * p.G);
    fill(x, rng, -1.f, 1.f, p.offset);
    fill(w, rng, 0.5f, 1.5f);
    fill(b, rng, -0.5f, 0.5f);
    const float eps = 1e-5f;

    groupnorm_cpu(x.data(), w.data(), b.data(), y_ref.data(), m_ref.data(), r_ref.data(),
                  p.N, p.C, HW, p.G, eps);

    const GNPlan plan = gn_plan(p.N, p.C, HW, p.G, sm_count, bps);
    float *dx, *dy, *dw, *db, *dm, *dr;
    void* ws;
    CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dw, p.C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&db, p.C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dm, p.N * p.G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&dr, p.N * p.G * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws, std::max<size_t>(gn_workspace_bytes(plan), 16)));
    CUDA_CHECK(cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, w.data(), p.C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), p.C * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK((gn_forward<float, float>(dx, dw, db, dy, dm, dr, ws, p.N, p.C, HW, p.G, eps, plan, 0)));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(y_gpu.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(m_gpu.data(), dm, p.N * p.G * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r_gpu.data(), dr, p.N * p.G * sizeof(float), cudaMemcpyDeviceToHost));

    double max_err = 0.0, max_ref = 0.0, max_stat = 0.0;
    for (size_t i = 0; i < n; ++i) {
        max_err = std::max(max_err, static_cast<double>(std::fabs(y_gpu[i] - y_ref[i])));
        max_ref = std::max(max_ref, static_cast<double>(std::fabs(y_ref[i])));
    }
    for (int i = 0; i < p.N * p.G; ++i) {
        // Mean error in units of the standard deviation.
        max_stat = std::max(max_stat, static_cast<double>(std::fabs(m_gpu[i] - m_ref[i]) * r_ref[i]));
        max_stat = std::max(max_stat, static_cast<double>(std::fabs(r_gpu[i] - r_ref[i]) / r_ref[i]));
    }
    // With a large offset the output is a difference of two ~offset numbers.
    const double tol = 1e-5 * (1.0 + max_ref) * (1.0 + std::fabs(p.offset));
    const bool ok = max_err <= tol && max_stat <= 1e-4;
    printf("  [%d,%4d,%4d,%4d] G=%d offset=%5.1f  blocks/seg=%4d %s  max|err|=%.2e (tol %.1e)  "
           "stats rel err=%.1e  %s\n",
           p.N, p.C, p.H, p.W, p.G, p.offset, plan.blocks_per_segment,
           plan.vectorized ? "vec4  " : "scalar", max_err, tol, max_stat, ok ? "ok" : "FAIL");

    cudaFree(dx); cudaFree(dy); cudaFree(dw); cudaFree(db); cudaFree(dm); cudaFree(dr); cudaFree(ws);
    return ok;
}

struct Row {
    int H;
    long long elements;
    double cpu_gold_us, gpu_kernel_us, gpu_pinned_us, gpu_pageable_us;
};

static Row time_size(int H, int sm_count, int bps) {
    const int N = 1, C = 32, G = 8, HW = H * H;
    const size_t n = static_cast<size_t>(N) * C * HW;
    const size_t bytes = n * sizeof(float);
    std::mt19937 rng(7);
    std::vector<float> x(n), y(n), w(C), b(C);
    fill(x, rng, -1.f, 1.f);
    fill(w, rng, 0.5f, 1.5f);
    fill(b, rng, -0.5f, 0.5f);
    const float eps = 1e-5f;

    Row r{H, static_cast<long long>(n), 0, 0, 0, 0};
    const double budget = n > 10'000'000 ? 3e6 : 1e6;

    r.cpu_gold_us = median_us([&] {
        groupnorm_cpu(x.data(), w.data(), b.data(), y.data(), nullptr, nullptr, N, C, HW, G, eps);
    }, budget, 3, n > 1'000'000 ? 50 : 2000);

    const GNPlan plan = gn_plan(N, C, HW, G, sm_count, bps);
    float *dx, *dy, *dw, *db, *hx_pin, *hy_pin;
    void* ws;
    CUDA_CHECK(cudaMalloc(&dx, bytes));
    CUDA_CHECK(cudaMalloc(&dy, bytes));
    CUDA_CHECK(cudaMalloc(&dw, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&db, C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&ws, std::max<size_t>(gn_workspace_bytes(plan), 16)));
    CUDA_CHECK(cudaMallocHost(&hx_pin, bytes));
    CUDA_CHECK(cudaMallocHost(&hy_pin, bytes));
    std::memcpy(hx_pin, x.data(), bytes);
    CUDA_CHECK(cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dw, w.data(), C * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, b.data(), C * sizeof(float), cudaMemcpyHostToDevice));

    auto kernel = [&] {
        CUDA_CHECK((gn_forward<float, float>(dx, dw, db, dy, nullptr, nullptr, ws, N, C, HW, G, eps, plan, 0)));
    };
    r.gpu_kernel_us = median_us([&] { kernel(); CUDA_CHECK(cudaDeviceSynchronize()); }, budget);
    r.gpu_pinned_us = median_us([&] {
        CUDA_CHECK(cudaMemcpyAsync(dx, hx_pin, bytes, cudaMemcpyHostToDevice, 0));
        kernel();
        CUDA_CHECK(cudaMemcpyAsync(hy_pin, dy, bytes, cudaMemcpyDeviceToHost, 0));
        CUDA_CHECK(cudaDeviceSynchronize());
    }, budget);
    r.gpu_pageable_us = median_us([&] {
        CUDA_CHECK(cudaMemcpy(dx, x.data(), bytes, cudaMemcpyHostToDevice));
        kernel();
        CUDA_CHECK(cudaMemcpy(y.data(), dy, bytes, cudaMemcpyDeviceToHost));
    }, budget);

    cudaFree(dx); cudaFree(dy); cudaFree(dw); cudaFree(db); cudaFree(ws);
    cudaFreeHost(hx_pin); cudaFreeHost(hy_pin);
    return r;
}

int main(int argc, char** argv) {
    std::string csv_path;
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--csv") && i + 1 < argc) csv_path = argv[++i];
        else if (!strcmp(argv[i], "--quick")) quick = true;
        else { fprintf(stderr, "usage: %s [--csv FILE] [--quick]\n", argv[0]); return 2; }
    }

    int dev = 0, sm_count = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    sm_count = prop.multiProcessorCount;
    const int bps = gn_default_blocks_per_sm(prop.maxThreadsPerMultiProcessor);
    printf("Device: %s, %d SMs, compute capability %d.%d\n\n", prop.name, sm_count, prop.major, prop.minor);

    printf("Correctness (GPU kernel vs sequential CPU gold)\n");
    const std::vector<Problem> tests = {
        {1, 32, 2, 2, 8, 0.f},        // 4 elements per segment: one tiny block
        {1, 8, 3, 3, 8, 0.f},         // segment length 9 -> scalar path
        {1, 24, 151, 151, 8, 0.f},    // segment length 68403 -> scalar path, many blocks
        {1, 16, 5, 7, 4, 0.f},
        {2, 64, 75, 75, 8, 0.f},      // HW = 5625: vectors straddle channels
        {1, 8, 300, 300, 8, 0.f},     // one channel per group
        {1, 16, 300, 300, 4, 0.f},    // the wind model's GroupNorm(4, 16)
        {1, 32, 300, 300, 8, 0.f},    // ...and every other shape it uses
        {1, 64, 300, 300, 8, 0.f},
        {1, 64, 150, 150, 8, 0.f},
        {1, 128, 150, 150, 8, 0.f},
        {1, 128, 75, 75, 8, 0.f},
        {1, 256, 75, 75, 8, 0.f},
        {1, 256, 38, 38, 8, 0.f},
        {1, 512, 38, 38, 8, 0.f},
        {1, 512, 19, 19, 8, 0.f},
        {20, 32, 300, 300, 8, 0.f},   // a 20-member ensemble in one batch
        {1, 32, 300, 300, 8, 100.f},  // large mean: Welford vs cancellation
        {1, 32, 1024, 1024, 8, 0.f},  // 33.5M elements
    };
    bool all_ok = true;
    for (const auto& t : tests) all_ok &= check(t, sm_count, bps);
    printf("%s\n\n", all_ok ? "TEST PASSED" : "TEST FAILED");

    printf("Timing sweep: shape [1, 32, H, H], 8 groups, fp32 (median microseconds per call)\n");
    printf("%6s %12s | %12s | %12s %14s %16s\n", "H", "elements", "CPU gold", "GPU kernel",
           "GPU+pinned", "GPU+pageable");
    std::vector<Row> rows;
    const int h_max = quick ? 256 : 2048;
    for (int H = 2; H <= h_max; H *= 2) {
        Row r = time_size(H, sm_count, bps);
        rows.push_back(r);
        printf("%6d %12lld | %12.1f | %12.1f %14.1f %16.1f\n", r.H, r.elements, r.cpu_gold_us,
               r.gpu_kernel_us, r.gpu_pinned_us, r.gpu_pageable_us);
        fflush(stdout);
    }
    if (!csv_path.empty()) {
        FILE* f = fopen(csv_path.c_str(), "w");
        if (!f) { fprintf(stderr, "cannot write %s\n", csv_path.c_str()); return 1; }
        fprintf(f, "H,elements,cpu_gold_us,gpu_kernel_us,gpu_pinned_xfer_us,gpu_pageable_xfer_us\n");
        for (const auto& r : rows)
            fprintf(f, "%d,%lld,%.3f,%.3f,%.3f,%.3f\n", r.H, r.elements, r.cpu_gold_us,
                    r.gpu_kernel_us, r.gpu_pinned_us, r.gpu_pageable_us);
        fclose(f);
        printf("wrote %s\n", csv_path.c_str());
    }
    return all_ok ? 0 : 1;
}
