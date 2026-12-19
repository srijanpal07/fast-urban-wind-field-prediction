"""Jetson Orin NX 16 GB emulation on this workstation (not a measurement).
Run through run_edge_emulation.sh: GPU limited to 8 SMs with MPS at 915 MHz and the
nearest memory clock, CPU = 8 E-cores at 2.0 GHz. Not matched: L2 size, Ampere vs
Ada, unified memory, Arm cores.  -> results/edge_emulation.json"""
import json
import os
import statistics
import sys
import time

import torch

import common
from model_bench import Configs, breakdown, unet_call

CONFIGS = ('pytorch', 'pytorch+graph', 'fastgn', 'fastgn+graph')


def bandwidth_gbs():
    x = torch.empty(256 * 1024 * 1024 // 4, device='cuda')      # 256 MB, far beyond any L2
    y = torch.empty_like(x)
    for _ in range(3):
        y.copy_(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        y.copy_(x)
    torch.cuda.synchronize()
    return 2 * x.numel() * 4 * 20 / (time.perf_counter() - t0) / 1e9


def median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


def gpu_part(out):
    p = torch.cuda.get_device_properties(0)
    out['gpu'] = dict(name=p.name, sm_count=p.multi_processor_count,
                      copy_bandwidth_gbs=bandwidth_gbs(),
                      mps_percentage=os.environ.get('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE'))
    print('GPU as seen:', out['gpu'], flush=True)
    model, ckpt = common.load_model('cuda')
    case = common.load_inputs(ckpt, 'cuda')[0][0]
    cfg = Configs(model)
    out['unet_call'], out['forecast'] = {}, {}
    for name in CONFIGS:
        cfg.set(name)
        fn = unet_call(model, case, backward=False)
        t, _ = common.cuda_time(fn, reps=30, warmup=5)
        out['unet_call'][name] = dict(ms=t * 1e3, **breakdown(fn))
        common.sample(model, ckpt, case, 0.0, n_samples=1, n_steps=2)
        med, ts = median_time(lambda: common.sample(model, ckpt, case, 0.0), reps=3)
        out['forecast'][name] = dict(median_s=med, all_s=ts)
        print(f"{name:14s} forward {t * 1e3:7.2f} ms (GPU busy {out['unet_call'][name]['gpu_ms_per_call']:.2f} ms, "
              f"GroupNorm {100 * out['unet_call'][name]['groupnorm_share']:.0f}%)   forecast {med:.2f} s",
              flush=True)
    cfg.reset()


def cpu_part(out):
    torch.set_num_threads(8)
    model, ckpt = common.load_model('cpu')
    case = common.load_inputs(ckpt, 'cpu')[0][0]
    H, W = case['obs'].shape[-2:]
    x = torch.randn(1, 2, 1, H, W)
    s = torch.full((1,), 0.5)

    def fwd():
        with torch.no_grad():
            model(x, s, case['obs'], case['geo'])
    fwd()
    t, _ = median_time(fwd, reps=3)
    t0 = time.perf_counter()
    common.sample(model, ckpt, case, 0.0, device='cpu')
    out['cpu'] = dict(threads=8, affinity=sorted(os.sched_getaffinity(0)), unet_forward_ms=t * 1e3,
                      forecast_s=time.perf_counter() - t0)
    print('CPU:', out['cpu'], flush=True)


def main():
    part = sys.argv[1]
    path = common.result_path('edge_emulation.json')
    out = json.load(open(path)) if os.path.exists(path) else {}
    out['target'] = 'Jetson Orin NX 16 GB (emulated)'
    out.setdefault('runs', {})
    tag = sys.argv[2] if len(sys.argv) > 2 else part
    res = out['runs'].setdefault(tag, {})
    (gpu_part if part == 'gpu' else cpu_part)(res)
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
