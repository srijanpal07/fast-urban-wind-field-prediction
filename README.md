# Faster Urban Wind Forecasts for Drone Navigation: GroupNorm as a Parallel Reduction Tree for Batch-Size-1 GPU Inference

EE 5351 (Applied Parallel Programming) final project, University of Minnesota, Fall 2026.
Code: https://github.com/srijanpal07/fast-urban-wind-field-prediction

The project speeds up inference of an urban wind-field forecaster without changing
its weights or its predictions. The forecaster is a flow-matching model with a
14.4M-parameter U-Net; one forecast is 20 ensemble members × 20 ODE steps = 400
U-Net calls at batch size 1. The bottleneck is **GroupNorm at batch size 1**:
PyTorch's kernel launches one thread block per (sample, group), which is only 8
blocks on a 100-SM GPU. This repository replaces the GroupNorm forward pass with a
two-kernel design that spreads each group across hundreds of blocks:

1. **Kernel 1** – each block reduces one chunk of a group to a partial
   (count, mean, M2): Welford per thread in registers → warp-shuffle tree →
   shared memory across the block's 8 warps.
2. **Kernel 2** – each block merges its group's partials (Chan's formula, the last
   level of the tree), then normalizes its chunk with coalesced 4-wide loads.
   Optionally it also applies the model's FiLM timestep scale and GELU in
   registers and writes float16 for the next convolution (kernel fusion).

The U-Net call is then replayed from a CUDA Graph, so the GPU time saved also
shows up in wall-clock time, and the conv/linear weights are stored in float16
once instead of being converted on every call.

## Results (RTX 5000 Ada, sm_89, CUDA 12.8, PyTorch 2.11, i7-13700K)

| | PyTorch | this project | speedup |
| --- | --- | --- | --- |
| All 26 GroupNorm calls in one U-Net forward (GPU time, profiler) | 1.59 ms | 0.24 ms | **6.8×** |
| One U-Net forward (wall) | 4.31 ms | 2.40 ms | **1.80×** |
| One full forecast, 20 members × 20 steps (wall) | 1.76 s | 0.985 s | **1.79×** |
| The same forecast vs PyTorch on the CPU (44.5 s) | — | 0.985 s | **45×** |
| Change in forecast error vs CFD ground truth | — | ≤ 1.1e-5 m/s | pass (limit 6e-4 m/s) |

How the forecast time comes down, step by step:

| Configuration | Forecast | Speedup |
| --- | --- | --- |
| PyTorch | 1.761 s | 1.00× |
| PyTorch + CUDA Graph | 1.631 s | 1.08× |
| Our GroupNorm kernel (no graph) | 1.679 s | 1.05× |
| Our GroupNorm kernel + CUDA Graph | 1.169 s | 1.51× |
| + fused GroupNorm → FiLM → GELU kernel | 1.055 s | 1.67× |
| + weights stored in float16 | **0.985 s** | **1.79×** |

Without the CUDA Graph the kernel alone helps little: at batch 1 the CPU needs
about as long to launch the ~550 kernels of one U-Net call as the GPU needs to
run them, so the GPU time saved sits idle. The report and
[docs/design.md](docs/design.md) explain this and every other result.

## The wind model and the stand-in

The wind model is part of an unpublished research project: its code, trained
weights and data are **not** included. So that everything can still be built
and timed, [bench/standin_model.py](bench/standin_model.py) provides a
**stand-in U-Net with random weights** and the same workload: the same 300 × 300
grid and inputs, the same 26 GroupNorm calls with the same shapes, the same
kinds of layers around them (residual blocks with FiLM and GELU, axial and full
attention at the same levels) and the same 20 × 20 sampler at batch size 1.

| Full forecast | real model | stand-in |
| --- | --- | --- |
| PyTorch | 1.725 s | 1.676 s |
| Our kernel + CUDA Graph | 1.157 s (1.49×) | 1.115 s (1.50×) |
| + fusion + fp16 weights | 0.975 s | 0.939 s |

(`results/standin_check.json`, measured back to back.) Timings therefore
reproduce to within a few percent; the stand-in's forecasts are meaningless, so
the accuracy results against CFD (`results/acceptance.json`) need the real model.

Every script uses the stand-in automatically when the real model is not found,
prints `Model: stand-in U-Net ...`, and writes its results to
`results/<name>_standin.json` so they never overwrite the real model's results.

## Requirements

* An NVIDIA GPU and the CUDA toolkit (`nvcc`); tested with CUDA 12.8 on sm_89.
* Python 3.11 with a CUDA build of PyTorch for the same CUDA major version
  (tested: 2.11.0+cu128), numpy, and matplotlib for the figures.
* GCC 11 or newer.

```bash
pip install -r requirements.txt      # or use an existing PyTorch + CUDA environment
```

## Build

```bash
# 1. PyTorch extension: compiles csrc/ into fastgn/_C*.so (about 1-2 minutes)
python setup.py build_ext --inplace

# 2. Standalone CUDA program, no PyTorch needed. For a GPU other than sm_89 set ARCH, e.g.
#    make ARCH="-gencode=arch=compute_86,code=sm_86"
cd standalone && make && cd ..
```

For the extension, the target GPU architecture comes from `TORCH_CUDA_ARCH_LIST`
or, if that is unset, from the GPU in the machine.

## Run

All commands run from the repository root. Times are on the test machine.

```bash
# 1. Correctness (about 2 minutes)
(cd standalone && make quick)               # GPU vs sequential CPU gold on 19 shapes + short sweep
python tests/test_groupnorm.py              # 9 unit tests against PyTorch
python tests/test_fused.py                  # 5 tests: the fused kernel is bitwise exact
python tests/test_model_acceptance.py       # whole model: PyTorch vs the custom kernel, full forecasts

# 2. GroupNorm alone: CPU vs GPU across data sizes
python bench/sweep.py                       # -> results/sweep.csv (~5 min)
(cd standalone && make run)                 # -> results/standalone_sweep.csv

# 3. The model (the stand-in unless the real model is available)
python bench/model_bench.py                 # per-shape, per-call and full-forecast timings
python bench/profile_breakdown.py           # GPU time per kernel category
python bench/gn_kernel_split.py             # GroupNorm time: statistics vs normalize
python bench/tune_blocks.py                 # grid size: blocks per SM
python bench/cpu_forecast.py                # the forecast on the CPU (~1 min)
python bench/batch_members.py               # members run together (chunk size 1-20)
python bench/compile_bench.py               # torch.compile vs this project (~3 min)

# 4. Figures from the CSV/JSON results
python bench/plot.py                        # -> results/figures/*.png
```

Without `WIND_REPO` every script uses the stand-in. Scripts that only run with the
real model (they need the research repository):

```bash
export WIND_REPO=/path/to/research-repo
export WIND_CKPT=outputs/phase5/realscale/fm_rs_F6geo.pth   # relative to WIND_REPO, or absolute
python bench/prepare_inputs.py              # real held-out inputs -> data/demo450_inputs.pt
python bench/full_prediction.py             # the whole replanning step of the route demo
python bench/standin_check.py               # stand-in vs real model
```

Set `WIND_MODEL=standin` or `WIND_MODEL=real` to choose the model explicitly.

### Emulated Jetson Orin NX (optional, needs root)

`bench/run_edge_emulation.sh` approximates a Jetson Orin NX 16 GB on the
workstation: NVIDIA MPS limits the GPU to 8 SMs, the GPU and memory clocks are
locked low, and the CPU part runs on the 8 efficiency cores at 2 GHz. The
`sudo` commands to set and undo the clocks are at the top of the script.

### Using the kernel in another model

```python
import fastgn
fastgn.patch_model(model)          # every nn.GroupNorm -> FastGroupNorm, weights untouched
fastgn.fuse_model(model)           # optional: GroupNorm -> (FiLM) -> GELU in one kernel
fastgn.cast_weights_fp16(model)    # optional: only if the model always runs under fp16 autocast
fastgn.enable_cuda_graph(model)    # optional: replay the forward from a CUDA Graph
with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
    y = model(x, t, cond)
```

`fastgn.group_norm(x, num_groups, weight, bias, eps)` is a drop-in for
`torch.nn.functional.group_norm`. It falls back to PyTorch for inputs it does
not handle (CPU tensors, bf16, fp64).

## Repository layout

```text
csrc/                    CUDA/C++ sources (no PyTorch dependency except binding.cpp)
  groupnorm.h              API: launch planner, kernel launcher, CPU gold
  groupnorm_kernels.cu     the two kernels and the launch planner
  groupnorm_cpu.cpp        sequential CPU reference ("gold"), double precision
  binding.cpp              PyTorch extension fastgn._C, incl. the C++ autograd function
fastgn/                  Python package
  groupnorm.py             group_norm(), FastGroupNorm, patch_model()/unpatch_model()
  fused.py                 fuse_model() (GN -> FiLM -> GELU in one kernel), cast_weights_fp16()
  graphs.py                enable_cuda_graph(): capture and replay the model's forward
standalone/              pure-CUDA test harness (no PyTorch)
  main.cu, Makefile        correctness tests vs the CPU gold + CPU/GPU timing sweep
tests/
  test_groupnorm.py        unit tests vs PyTorch (forward, statistics, backward, fallbacks)
  test_fused.py            fused kernel and fp16 weights: bitwise equal to the unfused path
  test_model_acceptance.py whole-model acceptance test (forecast error vs CFD with the real model)
bench/
  common.py                paths, model loading (real or stand-in), timing helpers
  standin_model.py         stand-in U-Net with the real model's layer shapes, random weights
  standin_check.py         stand-in vs real model                     (real model)
  prepare_inputs.py        real held-out inputs from the research data (real model)
  sweep.py                 CPU vs GPU time across data sizes
  model_bench.py           per-shape, per-U-Net-call and full-forecast timings
  profile_breakdown.py     GPU time per kernel category, before and after
  gn_kernel_split.py       GroupNorm time per kernel, PyTorch vs the custom kernel
  tune_blocks.py           grid-size experiment: blocks per SM vs GroupNorm time
  cpu_forecast.py          the whole forecast on the CPU
  batch_members.py         forecast time when ensemble members run together
  compile_bench.py         torch.compile vs this project
  full_prediction.py       the whole replanning step of the route demo (real model)
  edge_emulation.py,
  run_edge_emulation.sh    emulated Jetson Orin NX 16 GB
  plot.py                  figures -> results/figures/
results/                 measured results (CSV/JSON) and figures, real model
docs/design.md           design, implementation, verification and performance notes
report/                  final report: report.tex, report.pdf, figures (GitHub only, not in the code archive)
presentation/            the presented slides (.pptx) and talk script (GitHub only)
setup.py                 builds the extension
requirements.txt         tested versions
```

## Acknowledgements

The backward pass reuses PyTorch's `native_group_norm_backward`. The CUDA Graph
capture uses `torch.cuda.graph`. The reduction-tree design follows Kirk & Hwu,
*Programming Massively Parallel Processors*.
