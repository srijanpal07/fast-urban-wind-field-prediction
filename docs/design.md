# Design notes: GroupNorm as a parallel reduction tree for batch-size-1 wind-forecast inference

EE 5351 final project. These notes follow the report's sections: Intro, Design
Overview, Implementation, Verification, Performance, Conclusion. Every number here
comes from a script in this repository, and the closing table says which one.

---

## 1. Introduction: the problem

The application is an urban wind-field forecaster from the author's research project. It
is a flow-matching generative model with a 14.4M-parameter spatio-temporal U-Net.
One forecast draws a 20-member ensemble and integrates 20 ODE steps per member,
which is **400 U-Net calls at batch size 1** on a 300×300 grid. The model is
trained and frozen. This project changes neither its weights nor its accuracy.
**The goal is only to make inference faster.**

Profiling one U-Net forward on the target GPU (RTX 5000 Ada, 100 SMs, sm_89)
showed three things:

* **GroupNorm takes 35% of GPU time** (26 calls per forward), more than all the
  convolutions combined.
* **PyTorch's GroupNorm leaves most of the GPU idle at batch 1.** Its statistics
  kernel launches one thread block per (sample, group) segment. At N = 1 and
  G = 8 that is **8 blocks on a 100-SM GPU**, so 92% of the SMs have nothing to
  do. Its
  effective bandwidth never exceeds about 210 GB/s, and it drops to about
  95 GB/s once the data no longer fits in L2. The DRAM peak is 576 GB/s.
* Under mixed precision (autocast), PyTorch runs GroupNorm in fp32, so it
  first launches a separate kernel to cast the fp16 activations to fp32.

### Evolution of the project scope

* **Start:** a single faster GroupNorm forward kernel.
* **First change:** the kernel alone sped up a U-Net call by only ~5%, because the
  CPU could not issue launches fast enough. Capturing the call in a CUDA Graph
  became part of the project.
* **Second change:** with the graph in place every GPU saving reached the
  forecast, so the fused GN → FiLM → GELU epilogue and fp16 weights were added.
* **Third change:** the real target is a drone, so an emulated Jetson Orin NX was
  added to test whether the gains carry over to a small GPU.

## 2. Design overview

```text
             x (fp16 or fp32, [N, C, H, W])
                         │
  Kernel 1  ┌────────────▼────────────┐   grid = (blocks_per_segment, N·G)
  partial   │ each block: one chunk   │   per-thread Welford in registers
  stats     │ of one segment → (μ, M2)│   → warp shuffle tree → shared memory
            └────────────┬────────────┘
                         │  workspace: N·G·B float2 partials
  Kernel 2  ┌────────────▼────────────┐   same grid
  normalize │ merge segment partials  │   Chan's parallel-variance formula
            │ → mean, rstd            │   (block 0 also writes them out)
            │ → per-channel scale,    │   shared memory: Cg (scale, shift) pairs
            │   shift                 │
            │ stream y = x·a + b      │   16-byte coalesced loads and stores
            │  [· film[n,c]] [GELU]   │   optional fused epilogue, in registers
            └────────────┬────────────┘
                         ▼
             y (fp32 or fp16), mean[N,G], rstd[N,G]
```

**The key idea is to split every segment across many blocks.** A launch planner
(`gn_plan`) picks `blocks_per_segment` so that the whole grid fits on the GPU in
**one wave**. An sm_89 SM holds at most 1536 threads, which is 6 blocks of 256
threads, so 100 SMs × 6 = 600 blocks. Each block gets at least 4096 elements. The
model's largest tensors get 600 blocks where PyTorch launches 8. The target is read
from the device (max threads per SM ÷ 256), so it would be 8 on 2048-thread GPUs.

The first version hard-coded 8 blocks per SM, assuming 2048 threads per SM. Measuring the
target from 1 to 16 (`bench/tune_blocks.py`) showed 8 was 5% slower than 6: the
extra 200 blocks form a partial second wave that runs with most SMs idle. Targets
of 2 to 6 are within 3% of each other, and 1 is 17% slower because too few blocks
cannot keep enough loads in flight.

**The cost is a second pass over x.** Kernel 2 reads x again after kernel 1 has
read it. That costs bandwidth, but at these sizes (0.7 to 23 MB per tensor) much
of the second read is served from the 64 MB L2 cache. Spreading the work over
every SM is a much bigger gain than the extra pass costs.

**Fused epilogue: GroupNorm → FiLM → GELU in one pass.** In each of the
U-Net's residual blocks, GroupNorm is followed by an optional per-channel
timestep scale (FiLM), then GELU, then a convolution. Under autocast PyTorch
runs that as four passes over memory:

* GroupNorm writes fp32;
* the scale multiply reads and writes fp32;
* GELU reads and writes fp32;
* the convolution's autocast wrapper reads fp32 and writes fp16.

Kernel 2 already holds each element in a register between loading x and storing
y, so it can do all of that before the one store:

`y = fp16( GELU( (x·a + b) · film[n,c] ) )`

The FiLM factor sits in shared memory next to (a, b), and GELU is a compile-time
template flag. Fusing is a module-level rewrite (`fastgn.fuse_model`) applied to
19 of the 26 GroupNorms. The other 7 feed attention or a concatenation, where
fp16 output would change the next op's precision.

The fused kernel performs the same float operations in the same order as the
unfused sequence, so its output is **bitwise identical** to it. Only gradient-free
calls are fused; with DPS guidance the blocks run their original code.

**Weights stored in fp16 once.** Under autocast every convolution and linear
layer converts its fp32 weight to fp16 on every call. That was 0.27 ms, or 9%,
of the U-Net's GPU time. `fastgn.cast_weights_fp16` stores those weights in
fp16 once. It is the same rounding autocast applies, so the output is again
bitwise identical. This one is an engineering fix, not a kernel.

**Only the backward pass is reused.** Gradients (needed only when the forecast uses
DPS guidance, rho > 0) go to PyTorch's own `native_group_norm_backward`, fed the
mean and rstd saved by the custom forward pass. The gradients are therefore
PyTorch's own, with nothing new to verify. Only the forward pass is new.

**Integration.** A PyTorch C++ extension (`fastgn._C`) holds the kernels. The
autograd function is also written in C++, to keep Python overhead off the
critical path. `fastgn.patch_model(model)` swaps every `nn.GroupNorm` for
`FastGroupNorm` in place, so parameters and the state_dict are untouched.

### Alternatives considered

| Alternative | Decision |
|---|---|
| One block per (sample, group), as PyTorch does | Rejected: 8 blocks on 100 SMs at batch 1 |
| Sums of x and x², variance = E[x²] − E[x]² | Rejected: cancellation when the mean is large vs. the spread; Welford + Chan used instead |
| Merging partials with float atomics | Rejected: result depends on arrival order (non-deterministic); a second kernel merges in a fixed order |
| 8 blocks per SM (assumed 2048 threads/SM) | Measured 5% slower than 6 (partial second wave); target now read from the device |
| Running ensemble members together (batch > 1, `bench/batch_members.py`) | Not adopted: the sampler keeps the research pipeline's batch-1 setting. 2 members per batch is faster (1.20 → 1.04 s with ours + graph), larger batches are slower |
| `torch.compile` instead of hand-written kernels | Measured: faster (2.02×) but changes the forecast beyond the tolerance (see §5) |

## 3. Implementation (techniques used)

| Technique | Where |
|---|---|
| Reduction tree: registers → `__shfl_down_sync` → shared memory | `block_merge`, `warp_merge` |
| Two-level "reduce chunks, then combine partials" | kernel 1 → workspace → kernel 2 |
| Grid sized for occupancy, not for the data's natural layout | `gn_plan` |
| Coalesced 16-byte vector loads (`float4`, `half×4`) | `load4` / `store4` |
| Per-channel coefficients precomputed in shared memory | kernel 2 `coef[]` |
| Welford update plus Chan merge instead of E[x²]−E[x]² | `welford_add`, `merge` |
| fp16 in, fp32 statistics, fp32 or fp16 out (no cast kernel) | template `<Tin, Tout>` |
| Pinned vs pageable host memory for the PCIe copies | `bench/sweep.py`, standalone |
| Launch overhead removed by recording and replaying a CUDA Graph | `fastgn/graphs.py` |
| Kernel fusion: scale and activation applied in registers, one fp16 store | kernel 2 epilogue, `fastgn/fused.py` |

**Edge cases handled.**

* A channel boundary can fall inside a 4-element vector (H·W not a multiple
  of 4). The vector path tracks the channel per element, and a scalar path is
  used when the segment length is not a multiple of 4.
* The last chunk of a segment can be short: the merge uses the true element
  count of each chunk.
* Rounding can make the variance slightly negative; it is clamped to 0 before
  `rsqrtf`.
* fp32, fp16 and fp16→fp32 inputs and outputs are all supported.
* Anything else (CPU tensors, bf16, fp64) falls back to `F.group_norm`.

**CPU baseline.** `csrc/groupnorm_cpu.cpp` is the sequential "gold" in the
style of a CPU reference: two passes in double precision. It is compiled once into
the standalone harness (`standalone/`, pure CUDA, no PyTorch) and once into the
extension, for the CPU-vs-GPU sweep.

### Code layout and API

* `csrc/`: CUDA kernels and launch planner (`groupnorm_kernels.cu`, `groupnorm.h`),
  CPU reference (`groupnorm_cpu.cpp`), PyTorch binding and C++ autograd (`binding.cpp`).
* `fastgn/`: Python API.
  * `patch_model(model)` / `unpatch_model(model)`: swap every `nn.GroupNorm` in place.
  * `group_norm(x, G, w, b, eps)`: functional form.
  * `enable_cuda_graph(model)` / `disable_cuda_graph(model)`: graph no-grad forward calls.
  * `fuse_model(model)`, `cast_weights_fp16(model)` and their undo functions.
* `standalone/`: pure CUDA test and benchmark harness. `tests/`: correctness and
  acceptance tests. `bench/`: benchmarks, figures and the stand-in model.
* Build, run commands and requirements are in `README.md`.

## 4. Verification

1. **Standalone** (`cd standalone && make run`). Compares GPU and
   CPU gold on 19 shapes: every model shape, both code paths, batch 20,
   offset data with |mean| = 100·std, and up to 33M elements.
   Output and statistics must agree to within 1e-5 relative.
2. **Unit tests** (`python tests/test_groupnorm.py`), 9 tests:
   * forward fp32, fp16 under autocast, and fp16 without autocast, each against
     `F.group_norm`;
   * saved statistics against `native_group_norm`;
   * backward (x, weight, bias) against PyTorch, and the input-only gradient
     that DPS uses;
   * `patch_model` keeps the state_dict;
   * the fallbacks and the CPU gold.
3. **Fusion tests** (`python tests/test_fused.py`), 5 tests:
   * the fused kernel is **bitwise equal** to GroupNorm → multiply → GELU run
     separately, for every shape, all four dtype pairs, and with and without
     FiLM and GELU;
   * it agrees with PyTorch's own GroupNorm → multiply → GELU to within 5e-5;
   * `fuse_model` and `cast_weights_fp16` leave a residual-block network's
     output bitwise unchanged and are fully reversible;
   * the gradient path falls back to the unfused code.
4. **Acceptance test on the real model** (`python tests/test_model_acceptance.py`).
   Uses 6 held-out real cases (3 wind directions × 2 seeds) and rho ∈ {0, 0.5}.
   Each case runs the full 20×20 forecast five times from the same seed:
   * PyTorch;
   * PyTorch again;
   * the custom kernel;
   * the custom kernel inside a CUDA Graph;
   * everything together: CUDA Graph, fusion and fp16 weights.
   Every run is scored against the CFD ground truth exactly as the research
   evaluation does it.
   **Pass criterion:** for every case, the change in forecast RMSE is
   below 0.0006 m/s, one tenth of the research project's measured training
   noise floor (0.006 m/s).
   **Result: passed on all 12 runs.**
   * The largest change in RMSE, over every configuration and region, is
     1.1e-5 m/s.
   * At rho = 0 the fully optimized forecast is bitwise identical to the
     forecast with the plain custom GroupNorm kernel.
   * The only difference from PyTorch (max 3.9e-3 m/s at one cell, 1e-4 m/s
     RMSE on the mean field) comes from GroupNorm's summation order. At
     rho = 0.5, PyTorch differs from *itself* by the same amount from one run
     to the next.

## 5. Performance

See `results/` and `results/figures/`. All timings are medians; GPU timings
synchronize before and after.

* **Figure 1: CPU vs GPU by data size.** Tensor shape [1, 32, H, H], fp32, data
  already in the device's memory.
  * **Small sizes.** A GPU call costs a fixed ~11 µs: 7 µs for kernel launch and
    synchronisation (measured in the standalone harness), plus PyTorch dispatch.
    A single CPU thread is fastest up to ~2k elements, and multithreaded
    PyTorch CPU is fastest from there to ~0.5M elements.
  * **Thread count.** On this hybrid CPU (8 performance cores plus 8 efficiency
    cores), 8 threads beats 24 at almost every size, so the CPU curve is the
    best of 8, 16 and 24 threads at each size.
  * **Crossovers.** The custom kernel overtakes the best CPU between 0.5M and 1M
    elements (16 µs vs 28 µs at 1M). PyTorch's 8-block GPU kernel needs 4M
    elements to overtake it (165 µs vs 305 µs at 4.2M).
  * **Why it matters for the model.** The model's GroupNorm sizes, 0.18M–5.8M,
    sit right in that gap: there, PyTorch's GPU GroupNorm is often slower than a
    good CPU implementation, and the custom kernel is not.
  * **Large sizes.** At 134M elements the custom kernel is 3.4× faster than PyTorch GPU,
    13× faster than PyTorch CPU and 78× faster than the gold.
* **Figure 2: including the PCIe copies.**
  * Above ~10k elements, copying x to the GPU and y back costs more than the
    GroupNorm itself. With pinned buffers the whole GPU round trip is still about
    1.3× slower than the multithreaded CPU at large sizes. With pageable buffers
    it is about 4× slower.
  * One GroupNorm alone is never worth shipping to the GPU. The model avoids the
    problem by keeping every activation on the GPU for all 400 U-Net calls, so the
    data-on-GPU curve is the one that applies to it.
* **Figure 3: bandwidth.** Effective bandwidth counts 8 bytes per element (one
  read, one write) and divides by device time from a back-to-back run.
  * **In-model sizes.** When x and y fit in the 64 MB L2 cache (up to 8M
    elements), repeated calls hit in L2. The custom kernel then reaches up to 1.5 TB/s,
    above the DRAM peak. PyTorch peaks at about 210 GB/s, because 8 blocks cannot
    saturate even the L2. Most model sizes fall in this range, and in the real
    U-Net the previous layer has just written x, so it is likely to be in L2.
  * **Beyond L2.** The custom kernel settles at 323 GB/s effective and PyTorch at 94 GB/s.
    It reads x twice (statistics pass, then normalize pass), so its real
    DRAM traffic is 12 bytes per element, about 485 GB/s or 84% of peak.
* **Figure 4: model shapes.** 1.7× to 8.3× per call, timed one call at a time
  including launch cost; 4.1× over all 26 calls on that basis (1.83 → 0.45 ms).
  In GPU time from the profiler (`bench/gn_kernel_split.py`): 1.59 → 0.24 ms, 6.8×.
* **Figure 5: end to end**, step by step (table below).

**End-to-end table** (`bench/model_bench.py`, 7 interleaved runs, medians):

| Configuration | U-Net forward (wall) | GPU busy |
|---|---|---|
| PyTorch | 4.31 ms | 93% |
| PyTorch + CUDA Graph | 3.97 ms | 103% |
| Our GroupNorm | 4.11 ms | 68% |
| Our GroupNorm + CUDA Graph | 2.86 ms | 104% |
| + fused GN → FiLM → GELU | 2.57 ms | 101% |
| + fp16 weights | **2.40 ms** | 101% |

**CPU reference** (`bench/cpu_forecast.py`). The same forecast with PyTorch on
the CPU (float32, the fastest of 8, 16 and 24 threads, which is 8) takes 44.5 s,
or 100.7 ms per U-Net forward. Stock PyTorch on the GPU is 25× faster than that,
and the fully optimized GPU version 45× faster.

**Why the graph matters (Amdahl's law on the host side).**
* At batch 1 the CPU needs about 3.9 ms to issue the ~500 kernel launches of one
  U-Net forward.
* PyTorch's GPU work (4.01 ms) was just above that, so the GPU was the
  bottleneck. That is why graphing stock PyTorch gains only 1.08×.
* The custom kernel cuts GPU work to 2.78 ms. The CPU then becomes the bottleneck: the
  GPU sits idle 32% of the time and wall time barely moves (4.31 → 4.11 ms).
* A CUDA Graph replays all launches with one call. The CPU drops out, wall time
  becomes GPU time, and every later GPU saving (fusion, fp16 weights) shows up
  fully.
* The no-graph rows depend on CPU speed and vary between runs (1.05× here,
  up to 1.14× in earlier runs). The graph rows are stable to within 1%.

**DPS guidance (rho = 0.5).** Every U-Net call needs an input gradient, so it
runs eagerly: no graph, and fusion steps aside. The fp16 weights still help.

| Configuration | U-Net forward + backward |
|---|---|
| PyTorch | 9.80 ms |
| Our GroupNorm | 9.58 ms |
| + fp16 weights | 8.79 ms |

**Where the GPU time goes** (`bench/profile_breakdown.py`, one U-Net forward,
profiler device time):

| Category | PyTorch | All optimizations |
|---|---|---|
| GroupNorm | 1.48 ms (34%) | 0.25 ms (10%) |
| Casts and layout copies | 0.87 ms (20%) | 0.42 ms (17%) |
| GELU + other elementwise | 0.21 ms (5%) | 0.06 ms (2%) |
| Convolution | 0.76 ms (18%) | 0.77 ms (31%) |
| Attention / matmul | 0.91 ms (21%) | 0.89 ms (36%) |
| Other | 0.09 ms | 0.09 ms |
| **Total** | **4.31 ms** | **2.48 ms** |

What is left is mostly convolutions and attention, which cuDNN and cuBLAS
already run well, plus the layout copies inside axial attention (permute →
contiguous). Even if GroupNorm took no time at all, the forward would be only
10% faster.

**torch.compile** (`bench/compile_bench.py`, one held-out case). With CUDA Graphs
(`reduce-overhead`) it reaches 0.866 s (2.02×) after a 10 s first call; `default`
gives 0.936 s and `max-autotune` 0.942 s after 106 s. It also changes the forecast:
1.1e-3 m/s on the mean field and −7.3e-4 m/s in RMSE vs CFD, above the 6e-4 m/s
limit, whereas the custom kernels change the RMSE by 1.9e-6 m/s.

**Stand-in model** (`bench/standin_check.py`). The released U-Net with random
weights has the same 26 GroupNorm shapes. Its forecast takes 1.676 s with PyTorch
and 1.115 s (1.50×) with the custom kernel + graph, against 1.725 s and 1.157 s (1.49×)
for the real model in the same run.

**Emulated Jetson Orin NX 16 GB** (`bench/run_edge_emulation.sh`). Setup:
* GPU limited to 8 SMs with CUDA MPS; GPU clock locked at 915 MHz.
* Memory clock set for 41 or 189 GB/s, either side of the Orin NX's 102 GB/s.
* CPU part on the 8 efficiency cores at 2.0 GHz.
* Not matched: L2 size, Ampere vs. Ada, shared CPU–GPU memory, Arm cores. The
  results are indicative only.

Results:
* A forecast takes 23–24 s with PyTorch; the custom kernel makes it only 1.08–1.10× faster.
* With 8 SMs, PyTorch's 8 blocks already reach every SM, and GroupNorm is only ~10% of GPU time.
* The GPU itself is the bottleneck (~58 ms per call), so the graph adds nothing.
* On the drone's CPU alone a forecast would take 168 s.

## 6. Conclusion and limitations

* The kernel-level gain on GroupNorm is large (6.8× in GPU time). It reaches wall time
  only once a CUDA Graph removes the CPU launch bottleneck, which is Amdahl's
  law applied to the host side, not just the device side.
* After that, the next win came from **fusion**: the GroupNorm kernel already
  holds every element in a register, so applying the FiLM scale and GELU there
  and storing fp16 once removes three memory passes and their launches. It
  costs nothing in accuracy, because it is bitwise identical.
* Final result for the current setting (rho = 0): **1.79× faster forecasts**
  (1.76 s → 0.985 s), with the forecast error unchanged.
* With DPS guidance on (rho > 0) the speedup is 1.09×. The backward pass is
  PyTorch's and the gradient pass is not graph-captured. Future work: a fused
  backward kernel and capturing forward+backward in a graph.
* The planner's blocks-per-SM target is read from the device and was confirmed
  by measurement; the 4096-elements-per-block floor is still a fixed constant that
  could be tuned per GPU.

## Where each number comes from

| Result | Script |
|---|---|
| CPU vs GPU sweep (Fig. 1–3) | `bench/sweep.py` |
| Standalone sweep, no PyTorch | `standalone/` → `make run` |
| Per-shape and end-to-end (Fig. 4–5) | `bench/model_bench.py` |
| GPU time by category | `bench/profile_breakdown.py` |
| Blocks-per-SM tuning | `bench/tune_blocks.py` |
| Forecast on the CPU | `bench/cpu_forecast.py` |
| GroupNorm time per kernel | `bench/gn_kernel_split.py` |
| Members run together (chunk size) | `bench/batch_members.py` |
| Whole replanning step of the route demo | `bench/full_prediction.py` |
| Emulated Jetson Orin NX 16 GB | `bench/run_edge_emulation.sh` |
| torch.compile comparison | `bench/compile_bench.py` |
| Stand-in vs real model | `bench/standin_check.py` |
| Fusion is bitwise exact | `tests/test_fused.py` |
| Accuracy | `tests/test_model_acceptance.py` |
| Figures | `bench/plot.py` |
