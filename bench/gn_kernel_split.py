"""Profiler device time per GroupNorm kernel (statistics, normalize, cast) for every
model shape, PyTorch vs fastgn.  -> results/gn_kernel_split.json"""
import csv

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile

import common
import fastgn

REPS = 50


def category(name):
    n = name.lower()
    if 'rowwisemoments' in n or 'gn_partial_stats' in n:
        return 'statistics'
    if 'copy' in n:
        return 'cast'
    return 'normalize'


def split(fn):
    for _ in range(10):
        fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as p:
        for _ in range(REPS):
            fn()
        torch.cuda.synchronize()
    out = {'statistics': 0.0, 'normalize': 0.0, 'cast': 0.0}
    for e in p.key_averages():
        if e.device_type.name == 'CUDA' and e.device_time_total > 0:
            out[category(e.key)] += e.device_time_total / REPS
    return out


def main():
    with open(common.result_path('gn_shapes.csv')) as f:
        shapes = list(csv.DictReader(f))
    rows = []
    for r in shapes:
        shape = [int(v) for v in r['shape'].split('x')]
        G, C = int(r['groups']), shape[1]
        x = torch.randn(shape, device='cuda', dtype=torch.float16)
        w = torch.rand(C, device='cuda') + 0.5
        b = torch.rand(C, device='cuda') - 0.5
        with torch.autocast('cuda', dtype=torch.float16):
            pt = split(lambda: F.group_norm(x, G, w, b, 1e-5))
            fg = split(lambda: fastgn.group_norm(x, G, w, b, 1e-5))
        rows.append(dict(shape=r['shape'], groups=G, calls_per_forward=int(r['calls_per_forward']),
                         pytorch_blocks=int(r['pytorch_blocks']), fastgn_blocks=int(r['fastgn_blocks']),
                         pytorch_us=pt, fastgn_us=fg))
        print(f"{r['shape']:>14}  PyTorch: stats {pt['statistics']:6.1f}  normalize {pt['normalize']:5.1f}  "
              f"cast {pt['cast']:5.1f} us | ours: stats {fg['statistics']:5.1f}  normalize {fg['normalize']:5.1f} us")
    tot = {who: {k: sum(r[f'{who}_us'][k] * r['calls_per_forward'] for r in rows)
                 for k in ('statistics', 'normalize', 'cast')} for who in ('pytorch', 'fastgn')}
    print('all calls of one forward:', {w: {k: round(v) for k, v in d.items()} for w, d in tot.items()})
    common.save_json(dict(info=common.gpu_info(), reps=REPS, shapes=rows, per_forward_us=tot),
                     'gn_kernel_split.json')


if __name__ == '__main__':
    main()
