"""GPU time of one U-Net forward by kernel category, stock PyTorch vs everything on.
-> results/gpu_breakdown.json"""
import collections
import re

import torch
from torch.profiler import ProfilerActivity, profile

import common
import fastgn
from model_bench import unet_call

CATEGORIES = [
    ('GroupNorm', r'gn_partial|gn_normalize|RowwiseMoments|GroupNorm|ComputeFusedParams'),
    ('Convolution', r'conv|implicit_gemm|cudnn|xmma|winograd|fprop|nchwToNhwc|nhwcToNchw'),
    ('Attention / matmul', r'gemm|cutlass|flash|fmha|attention|softmax'),
    ('Casts and layout copies', r'copy|cast|Copy'),
    ('GELU', r'gelu|Gelu'),
    ('Other elementwise', r'elementwise|vectorized|unrolled|reduce'),
]


def breakdown(fn, reps=5):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            fn()
        torch.cuda.synchronize()
    us, n = collections.Counter(), collections.Counter()
    for e in prof.key_averages():
        if e.device_type.name != 'CUDA':
            continue
        cat = next((c for c, rx in CATEGORIES if re.search(rx, e.key)), 'Other')
        us[cat] += e.self_device_time_total / reps
        n[cat] += e.count / reps
    return {c: dict(ms=us[c] / 1e3, kernels=n[c]) for c in [c for c, _ in CATEGORIES] + ['Other']}


def main():
    model, ckpt = common.load_model()
    cases, _ = common.load_inputs(ckpt)
    fn = unet_call(model, cases[0], False)
    out = {'pytorch': breakdown(fn)}
    fastgn.patch_model(model)
    fastgn.fuse_model(model)
    fastgn.cast_weights_fp16(model)
    out['all'] = breakdown(fn)
    for name, res in out.items():
        total = sum(r['ms'] for r in res.values())
        print(f'{name}: {total:.2f} ms GPU time per forward')
        for c, r in res.items():
            print(f"  {c:<26} {r['ms']:6.3f} ms {100 * r['ms'] / total:5.1f}%  {r['kernels']:5.0f} kernels")
    common.save_json(out, 'gpu_breakdown.json')


if __name__ == '__main__':
    main()
