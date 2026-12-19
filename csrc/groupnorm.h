// Fast GroupNorm forward. x is [N, C, HW]; each (n, g) "segment" is the
// contiguous run of L = (C / G) * HW elements normalized together:
//     y = (x - mean) * rstd * weight[c] + bias[c],  rstd = 1 / sqrt(var + eps)
#pragma once

#include <cstddef>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

struct GNPlan {
    int segments;            // N * G
    long long seg_len;       // L = (C / G) * HW
    long long chunk;         // elements handled by one thread block
    int blocks_per_segment;  // ceil(L / chunk)
    bool vectorized;         // 4-wide loads/stores are legal
};

// Blocks per segment so the grid is about sm_count * blocks_per_sm blocks (one wave).
GNPlan gn_plan(int N, int C, int HW, int G, int sm_count, int blocks_per_sm);

int gn_default_blocks_per_sm(int max_threads_per_sm);

size_t gn_workspace_bytes(const GNPlan& plan);

// y = GELU((normalized * weight + bias) * film[n, c]); film, gelu, weight, bias,
// mean and rstd are optional (nullptr / false). y must not alias x.
// Tin, Tout: float or __half.
template <typename Tin, typename Tout>
cudaError_t gn_forward(const Tin* x, const float* weight, const float* bias,
                       Tout* y, float* mean, float* rstd, void* workspace,
                       int N, int C, int HW, int G, float eps,
                       const GNPlan& plan, cudaStream_t stream,
                       const float* film = nullptr, bool gelu = false);

// Sequential CPU reference ("gold"), double precision. mean/rstd may be nullptr.
void groupnorm_cpu(const float* x, const float* weight, const float* bias,
                   float* y, float* mean, float* rstd,
                   int N, int C, int HW, int G, float eps);
