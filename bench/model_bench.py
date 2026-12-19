"""Wind model speed, PyTorch vs fastgn configurations: GroupNorm inventory and
per-shape times, one U-Net call, GPU profile, full forecast at rho 0 and 0.5.
Configurations are interleaved so CPU clock drift affects them equally.
-> results/gn_inventory.json, gn_shapes.csv, model_bench.json

    python bench/model_bench.py [--reps 5]"""
import argparse
import csv
import re
import statistics
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

import common
import fastgn
from fastgn.graphs import _GraphedForward

GN_KERNEL = re.compile(r'RowwiseMoments|GroupNorm|ComputeFusedParams|ComputeInternalGradients|'
                       r'gn_partial_stats|gn_normalize|group_norm', re.I)
CAST_KERNEL = re.compile(r'copy_kernel|direct_copy', re.I)


def gn_inventory(model, case):
    calls = []
    hooks = [m.register_forward_hook(lambda m, i, o: calls.append((tuple(i[0].shape), m.num_groups)))
             for m in model.modules() if isinstance(m, nn.GroupNorm)]
    x = torch.randn(1, 2, 1, *case['obs'].shape[-2:], device='cuda')
    s = torch.full((1,), 0.5, device='cuda')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
        model(x, s, case['obs'], case['geo'])
    for h in hooks:
        h.remove()
    return calls


def bench_shapes(calls):
    rows = []
    for (shape, G), count in sorted(Counter(calls).items(), key=lambda t: -torch.Size(t[0][0]).numel()):
        N, C = shape[0], shape[1]
        HW = torch.Size(shape[2:]).numel()
        x = torch.randn(shape, device='cuda', dtype=torch.float16)
        w = torch.rand(C, device='cuda') + 0.5
        b = torch.rand(C, device='cuda') - 0.5
        with torch.autocast('cuda', dtype=torch.float16):
            t_pt, _ = common.cuda_time(lambda: F.group_norm(x, G, w, b, 1e-5), reps=200, warmup=20)
            t_fg, _ = common.cuda_time(lambda: fastgn.group_norm(x, G, w, b, 1e-5), reps=200, warmup=20)
        plan = fastgn._C.plan(N, C, HW, G)
        rows.append(dict(shape='x'.join(map(str, shape)), groups=G, calls_per_forward=count,
                         elements=x.numel(), pytorch_blocks=N * G, fastgn_blocks=plan['total_blocks'],
                         pytorch_us=t_pt * 1e6, fastgn_us=t_fg * 1e6, speedup=t_pt / t_fg))
        r = rows[-1]
        print(f"  {r['shape']:>16} G={G} x{count:<2}  blocks {r['pytorch_blocks']:>3} -> {r['fastgn_blocks']:>4}  "
              f"PyTorch {r['pytorch_us']:7.1f} us  fastgn {r['fastgn_us']:6.1f} us  {r['speedup']:4.1f}x")
    return rows


def unet_call(model, case, backward):
    H, W = case['obs'].shape[-2:]
    x = torch.randn(1, 2, 1, H, W, device='cuda')
    s = torch.full((1,), 0.5, device='cuda')

    def fwd():
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
            return model(x, s, case['obs'], case['geo'])

    def fwd_bwd():
        xr = x.detach().requires_grad_(True)
        with torch.autocast('cuda', dtype=torch.float16):
            v = model(xr, s, case['obs'], case['geo'])
        return torch.autograd.grad((v.float() ** 2).sum(), xr)[0]

    return fwd_bwd if backward else fwd


def breakdown(fn):
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
    kern = [e for e in prof.key_averages() if e.device_type.name == 'CUDA']
    total = sum(e.self_device_time_total for e in kern)
    gn = sum(e.self_device_time_total for e in kern if GN_KERNEL.search(e.key))
    cast = sum(e.self_device_time_total for e in kern if CAST_KERNEL.search(e.key))
    launches = sum(e.count for e in kern) / 5
    return dict(gpu_ms_per_call=total / 5 / 1e3, groupnorm_share=gn / total,
                groupnorm_ms_per_call=gn / 5 / 1e3, copy_cast_share=cast / total,
                kernels_per_call=launches)


class Configs:
    """Switch between '+'-joined configurations (fastgn, fused, fp16w, graph) without re-capturing graphs."""
    FORWARD = ('pytorch', 'pytorch+graph', 'fastgn', 'fastgn+graph', 'fastgn+fused+graph',
               'fastgn+fused+fp16w+graph')
    # Gradient-carrying calls (rho > 0): no graph, and fusion steps aside.
    GRAD = ('pytorch', 'fastgn', 'fastgn+fp16w')

    def __init__(self, model):
        self.model = model
        self.graphs = {}

    def set(self, name):
        feats = set(name.split('+')) - {'pytorch'}
        m = self.model
        m.__dict__.pop('forward', None)
        (fastgn.patch_model if 'fastgn' in feats else fastgn.unpatch_model)(m)
        fastgn.unfuse_model(m)
        if 'fused' in feats:
            fastgn.fuse_model(m)
        (fastgn.cast_weights_fp16 if 'fp16w' in feats else fastgn.restore_weights)(m)
        if 'graph' in feats:
            if name not in self.graphs:
                self.graphs[name] = _GraphedForward(m, m.forward)
            m.forward = self.graphs[name]

    def reset(self):
        self.set('pytorch')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=7, help='repetitions of the full prediction')
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True

    model, ckpt = common.load_model()
    cases, kind = common.load_inputs(ckpt)
    case = cases[0]
    out = dict(info=common.gpu_info(), checkpoint=common.WIND_CKPT, inputs=kind,
               grid=[ckpt['grid_h'], ckpt['grid_w']])
    print(f"{out['info']['gpu']}  checkpoint {common.WIND_CKPT}  inputs: {kind}")

    calls = gn_inventory(model, case)
    common.save_json([dict(shape=list(s), groups=g) for s, g in calls], 'gn_inventory.json')
    print(f'\n1-2. {len(calls)} GroupNorm calls per forward; each one alone (float16 in, autocast):')
    rows = bench_shapes(calls)
    with open(common.result_path('gn_shapes.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)
    pt_sum = sum(r['pytorch_us'] * r['calls_per_forward'] for r in rows)
    fg_sum = sum(r['fastgn_us'] * r['calls_per_forward'] for r in rows)
    out['groupnorm_per_forward_us'] = dict(pytorch=pt_sum, fastgn=fg_sum, speedup=pt_sum / fg_sum)
    print(f'  all {len(calls)} calls of one forward: PyTorch {pt_sum:.0f} us -> fastgn {fg_sum:.0f} us '
          f'({pt_sum / fg_sum:.1f}x)')

    print('\n3-4. One U-Net call (batch 1):')
    cfg = Configs(model)
    out['unet_call'] = {}
    for label, bwd in (('forward', False), ('forward+backward', True)):
        names = Configs.GRAD if bwd else Configs.FORWARD     # graphs only cover no-grad calls
        res = {}
        for name in names:
            cfg.set(name)
            fn = unet_call(model, case, bwd)
            t, _ = common.cuda_time(fn, reps=100, warmup=10)
            res[name] = dict(ms=t * 1e3, **breakdown(fn))
        cfg.reset()
        out['unet_call'][label] = res
        for name in names:
            r = res[name]
            print(f"  {label:<17} {name:<25} wall {r['ms']:6.2f} ms | GPU busy {r['gpu_ms_per_call']:5.2f} ms "
                  f"({r['gpu_ms_per_call'] / r['ms']:4.0%}) | GroupNorm {r['groupnorm_ms_per_call']:4.2f} ms "
                  f"({r['groupnorm_share']:5.1%} of GPU) | speedup {res['pytorch']['ms'] / r['ms']:.2f}x")

    print(f'\n5. Full prediction, model.sample(): 20 members x 20 steps, {a.reps} interleaved runs each')
    out['sample'] = {}
    for rho in (0.0, 0.5):
        names = Configs.FORWARD if rho == 0.0 else Configs.GRAD
        times = {n: [] for n in names}
        for n in names:
            cfg.set(n)
            common.sample(model, ckpt, case, rho, n_samples=1, n_steps=2)
            common.sample(model, ckpt, case, rho)
        for _ in range(a.reps):
            for n in names:
                cfg.set(n)
                t, _ = common.cuda_time(lambda: common.sample(model, ckpt, case, rho), reps=1, warmup=0)
                times[n].append(t)
        cfg.reset()
        base = statistics.median(times['pytorch'])
        res = {n: dict(median_s=statistics.median(ts), min_s=min(ts), max_s=max(ts), runs_s=ts,
                       speedup_vs_pytorch=base / statistics.median(ts)) for n, ts in times.items()}
        out['sample'][f'rho={rho}'] = res
        for n in names:
            r = res[n]
            print(f"  rho={rho}  {n:<25} {r['median_s']:.3f} s  (range {r['min_s']:.3f}-{r['max_s']:.3f})  "
                  f"{r['speedup_vs_pytorch']:.2f}x")

    common.save_json(out, 'model_bench.json')


if __name__ == '__main__':
    main()
