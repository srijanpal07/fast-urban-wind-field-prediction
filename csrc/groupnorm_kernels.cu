// Fast GroupNorm forward for small batches: every (sample, group) segment is
// split across many blocks. Kernel 1 reduces each chunk to a partial
// (count, mean, M2); kernel 2 merges a segment's partials (Chan) and normalizes,
// optionally fusing a per-channel FiLM factor and GELU. Statistics are fp32.
#include "groupnorm.h"

#include <algorithm>
#include <cstdint>

namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kVec = 4;
constexpr long long kMinPerBlock = 4096;
constexpr int kMaxBlocksPerSegment = 1024;

// count, mean, M2 = sum of squared deviations from the mean
struct Stat {
    float n, mean, m2;
};

__device__ __forceinline__ void welford_add(Stat& s, float x) {
    s.n += 1.f;
    const float d = x - s.mean;
    s.mean += d / s.n;
    s.m2 += d * (x - s.mean);
}

// Chan et al.: combine two partial results.
__device__ __forceinline__ Stat merge(const Stat& a, const Stat& b) {
    if (b.n == 0.f) return a;
    if (a.n == 0.f) return b;
    const float n = a.n + b.n;
    const float d = b.mean - a.mean;
    const float wb = b.n / n;
    return Stat{n, a.mean + d * wb, a.m2 + b.m2 + d * d * a.n * wb};
}

__device__ __forceinline__ Stat warp_merge(Stat s) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        Stat o;
        o.n = __shfl_down_sync(0xffffffffu, s.n, off);
        o.mean = __shfl_down_sync(0xffffffffu, s.mean, off);
        o.m2 = __shfl_down_sync(0xffffffffu, s.m2, off);
        s = merge(s, o);
    }
    return s;
}

// Result valid in thread 0. Call at most once per kernel (static shared array).
__device__ __forceinline__ Stat block_merge(Stat s) {
    __shared__ Stat warp_result[kWarps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    s = warp_merge(s);
    if (lane == 0) warp_result[warp] = s;
    __syncthreads();
    if (warp == 0) {
        s = (lane < kWarps) ? warp_result[lane] : Stat{0.f, 0.f, 0.f};
        s = warp_merge(s);
    }
    return s;
}

__device__ __forceinline__ float to_float(float v) { return v; }
__device__ __forceinline__ float to_float(__half v) { return __half2float(v); }

__device__ __forceinline__ void store_one(float* p, float v) { *p = v; }
__device__ __forceinline__ void store_one(__half* p, float v) { *p = __float2half(v); }

__device__ __forceinline__ void load4(const float* p, float v[4]) {
    const float4 f = *reinterpret_cast<const float4*>(p);
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}
__device__ __forceinline__ void load4(const __half* p, float v[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

__device__ __forceinline__ void store4(float* p, const float v[4]) {
    *reinterpret_cast<float4*>(p) = make_float4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ void store4(__half* p, const float v[4]) {
    const __half2 a = __floats2half2_rn(v[0], v[1]);
    const __half2 b = __floats2half2_rn(v[2], v[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<const unsigned int*>(&a);
    raw.y = *reinterpret_cast<const unsigned int*>(&b);
    *reinterpret_cast<uint2*>(p) = raw;
}

// Exact GELU in the same float operations as PyTorch's kernel (bitwise match).
__device__ __forceinline__ float gelu_erf(float v) {
    return v * 0.5f * (1.0f + erff(v * 0.70710678118654752440f));
}

// Kernel 1: partial statistics of one chunk. grid = (blocks_per_segment, segments).
template <typename Tin, bool kVecPath>
__global__ void __launch_bounds__(kThreads)
gn_partial_stats_kernel(const Tin* __restrict__ x, long long seg_len, long long chunk,
                        float2* __restrict__ partial) {
    const int seg = blockIdx.y;
    const long long begin = static_cast<long long>(blockIdx.x) * chunk;
    const long long end = min(begin + chunk, seg_len);
    const Tin* base = x + static_cast<long long>(seg) * seg_len;

    Stat s{0.f, 0.f, 0.f};
    if (kVecPath) {
        for (long long i = begin + threadIdx.x * kVec; i < end; i += kThreads * kVec) {
            float v[4];
            load4(base + i, v);
#pragma unroll
            for (int k = 0; k < 4; ++k) welford_add(s, v[k]);
        }
    } else {
        for (long long i = begin + threadIdx.x; i < end; i += kThreads)
            welford_add(s, to_float(base[i]));
    }
    s = block_merge(s);
    if (threadIdx.x == 0)
        partial[static_cast<long long>(seg) * gridDim.x + blockIdx.x] = make_float2(s.mean, s.m2);
}

// Kernel 2: merge the segment's partials, then normalize this block's chunk.
template <typename Tin, typename Tout, bool kVecPath, bool kGelu>
__global__ void __launch_bounds__(kThreads)
gn_normalize_kernel(const Tin* __restrict__ x, const float* __restrict__ weight,
                    const float* __restrict__ bias, const float* __restrict__ film,
                    Tout* __restrict__ y, const float2* __restrict__ partial,
                    float* __restrict__ mean_out, float* __restrict__ rstd_out,
                    long long seg_len, long long chunk, int HW, int Cg, int G, float eps) {
    extern __shared__ float2 coef[];          // [Cg] (scale, shift), then [Cg] FiLM factors
    float* film_s = reinterpret_cast<float*>(coef + Cg);
    __shared__ float s_mean, s_rstd;

    const int seg = blockIdx.y;
    const int bps = gridDim.x;

    Stat s{0.f, 0.f, 0.f};
    for (int j = threadIdx.x; j < bps; j += kThreads) {
        const float2 p = partial[static_cast<long long>(seg) * bps + j];
        const long long n = min(chunk, seg_len - static_cast<long long>(j) * chunk);
        s = merge(s, Stat{static_cast<float>(n), p.x, p.y});
    }
    s = block_merge(s);
    if (threadIdx.x == 0) {
        const float var = fmaxf(s.m2 / static_cast<float>(seg_len), 0.f);
        s_mean = s.mean;
        s_rstd = rsqrtf(var + eps);
        if (blockIdx.x == 0) {
            if (mean_out) mean_out[seg] = s_mean;
            if (rstd_out) rstd_out[seg] = s_rstd;
        }
    }
    __syncthreads();

    // y = (x - mean) * rstd * w + b = x * scale + shift
    const int g = seg % G;
    for (int k = threadIdx.x; k < Cg; k += kThreads) {
        const int c = g * Cg + k;
        const float w = weight ? weight[c] : 1.f;
        const float b = bias ? bias[c] : 0.f;
        const float scale = s_rstd * w;
        coef[k] = make_float2(scale, b - s_mean * scale);
        if (film) film_s[k] = film[static_cast<long long>(seg / G) * (G * Cg) + c];
    }
    __syncthreads();

    // Separate float operations in PyTorch's order: bitwise equal to the unfused ops.
    auto epilogue = [&](float v, int ch) {
        v = fmaf(v, coef[ch].x, coef[ch].y);
        if (film) v = v * film_s[ch];
        if (kGelu) v = gelu_erf(v);
        return v;
    };

    const long long begin = static_cast<long long>(blockIdx.x) * chunk;
    const long long end = min(begin + chunk, seg_len);
    const long long seg_off = static_cast<long long>(seg) * seg_len;
    const Tin* xs = x + seg_off;
    Tout* ys = y + seg_off;
    if (kVecPath) {
        for (long long i = begin + threadIdx.x * kVec; i < end; i += kThreads * kVec) {
            float v[4];
            load4(xs + i, v);
            // A 4-vector can straddle a channel boundary (HW not a multiple of 4).
            int ch = static_cast<int>(i / HW);
            int rem = static_cast<int>(i - static_cast<long long>(ch) * HW);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (rem == HW) { ++ch; rem = 0; }
                v[k] = epilogue(v[k], ch);
                ++rem;
            }
            store4(ys + i, v);
        }
    } else {
        for (long long i = begin + threadIdx.x; i < end; i += kThreads)
            store_one(ys + i, epilogue(to_float(xs[i]), static_cast<int>(i / HW)));
    }
}

bool aligned(const void* p, size_t bytes) {
    return reinterpret_cast<uintptr_t>(p) % bytes == 0;
}

}  // namespace

// Blocks per SM for a one-wave grid (1536 threads/SM -> 6), see bench/tune_blocks.py.
int gn_default_blocks_per_sm(int max_threads_per_sm) {
    return std::max(1, max_threads_per_sm / kThreads);
}

GNPlan gn_plan(int N, int C, int HW, int G, int sm_count, int blocks_per_sm) {
    GNPlan p;
    p.segments = N * G;
    p.seg_len = static_cast<long long>(C / G) * HW;
    const long long target_blocks = static_cast<long long>(std::max(sm_count, 1)) *
                                    std::max(blocks_per_sm, 1);
    const long long want = (target_blocks + p.segments - 1) / p.segments;
    const long long max_by_size = std::max(1LL, p.seg_len / kMinPerBlock);
    const long long bps = std::max(1LL, std::min({want, max_by_size,
                                                  static_cast<long long>(kMaxBlocksPerSegment)}));
    long long chunk = (p.seg_len + bps - 1) / bps;
    chunk = (chunk + kVec - 1) / kVec * kVec;   // keep vector loads aligned
    p.chunk = std::max<long long>(chunk, kVec);
    p.blocks_per_segment = static_cast<int>((p.seg_len + p.chunk - 1) / p.chunk);
    p.vectorized = (p.seg_len % kVec == 0);
    return p;
}

size_t gn_workspace_bytes(const GNPlan& plan) {
    return static_cast<size_t>(plan.segments) * plan.blocks_per_segment * sizeof(float2);
}

namespace {
template <typename Tin, typename Tout, bool kVecPath>
void launch(const Tin* x, const float* weight, const float* bias, const float* film, bool gelu,
            Tout* y, float2* partial, float* mean, float* rstd, int HW, int Cg, int G, float eps,
            const GNPlan& plan, size_t smem, cudaStream_t stream) {
    const dim3 grid(plan.blocks_per_segment, plan.segments);
    gn_partial_stats_kernel<Tin, kVecPath><<<grid, kThreads, 0, stream>>>(x, plan.seg_len, plan.chunk,
                                                                          partial);
    if (gelu)
        gn_normalize_kernel<Tin, Tout, kVecPath, true><<<grid, kThreads, smem, stream>>>(
            x, weight, bias, film, y, partial, mean, rstd, plan.seg_len, plan.chunk, HW, Cg, G, eps);
    else
        gn_normalize_kernel<Tin, Tout, kVecPath, false><<<grid, kThreads, smem, stream>>>(
            x, weight, bias, film, y, partial, mean, rstd, plan.seg_len, plan.chunk, HW, Cg, G, eps);
}
}  // namespace

template <typename Tin, typename Tout>
cudaError_t gn_forward(const Tin* x, const float* weight, const float* bias,
                       Tout* y, float* mean, float* rstd, void* workspace,
                       int N, int C, int HW, int G, float eps,
                       const GNPlan& plan, cudaStream_t stream,
                       const float* film, bool gelu) {
    if (G <= 0 || C % G != 0 || plan.segments != N * G || plan.segments > 65535)
        return cudaErrorInvalidValue;
    if (plan.seg_len > 0x7fffffffLL) return cudaErrorInvalidValue;
    const int Cg = C / G;
    float2* partial = static_cast<float2*>(workspace);
    const size_t smem = static_cast<size_t>(Cg) * (sizeof(float2) + (film ? sizeof(float) : 0));
    const bool vec = plan.vectorized && aligned(x, kVec * sizeof(Tin)) &&
                     aligned(y, kVec * sizeof(Tout));
    if (vec)
        launch<Tin, Tout, true>(x, weight, bias, film, gelu, y, partial, mean, rstd, HW, Cg, G, eps,
                                plan, smem, stream);
    else
        launch<Tin, Tout, false>(x, weight, bias, film, gelu, y, partial, mean, rstd, HW, Cg, G, eps,
                                 plan, smem, stream);
    return cudaGetLastError();
}

#define GN_INSTANTIATE(Tin, Tout)                                                              \
    template cudaError_t gn_forward<Tin, Tout>(const Tin*, const float*, const float*, Tout*,   \
                                               float*, float*, void*, int, int, int, int,      \
                                               float, const GNPlan&, cudaStream_t,             \
                                               const float*, bool);
GN_INSTANTIATE(float, float)
GN_INSTANTIATE(float, __half)
GN_INSTANTIATE(__half, float)
GN_INSTANTIATE(__half, __half)
#undef GN_INSTANTIATE
