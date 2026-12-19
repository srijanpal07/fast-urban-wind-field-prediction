"""Device time of the model's 26 GroupNorm calls vs the planner's blocks-per-SM
target (default: one full wave).  -> results/tune_blocks.json"""
import json
from collections import Counter

import torch

import common
import fastgn
from fastgn import _C

TARGETS = (1, 2, 3, 4, 6, 8, 12, 16)


def device_us(fn, calls=500):
    for _ in range(50):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(calls):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1e3 / calls


def main():
    with open(common.result_path('gn_inventory.json')) as f:
        calls = Counter((tuple(c['shape']), c['groups']) for c in json.load(f))
    inputs = []
    for (shape, G), n in calls.items():
        x = torch.randn(shape, device='cuda', dtype=torch.float16)
        w = torch.rand(shape[1], device='cuda') + 0.5
        b = torch.rand(shape[1], device='cuda') - 0.5
        inputs.append((x, w, b, G, n))
    auto = _C.plan(1, 32, 300 * 300, 8)['blocks_per_sm_target']
    rows = []
    for t in TARGETS:
        _C.set_blocks_per_sm(t)
        total = 0.0
        for x, w, b, G, n in inputs:
            total += n * device_us(lambda: _C.forward(x, w, b, G, 1e-5, True))
        biggest = _C.plan(1, 64, 300 * 300, 8)['total_blocks']
        rows.append(dict(blocks_per_sm=t, groupnorm_us_per_forward=total, blocks_on_largest=biggest))
        print(f'  target {t:2d} blocks/SM: {total:6.1f} us per forward '
              f'(largest tensor: {biggest} blocks){"   <- default" if t == auto else ""}')
    _C.set_blocks_per_sm(0)
    p = _C.plan(1, 32, 300 * 300, 8)
    common.save_json(dict(info=common.gpu_info(), max_threads_per_sm=p['max_threads_per_sm'],
                          default_blocks_per_sm=auto, rows=rows), 'tune_blocks.json')


if __name__ == '__main__':
    main()
