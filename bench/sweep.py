"""GroupNorm time vs data size ([1, 32, H, H], 8 groups, fp32, H = 2 .. 2048): CPU
gold, PyTorch CPU (1 thread and best of 8/16/24), PyTorch GPU and fastgn, with and
without PCIe copies, plus device-only bandwidth. CPU times are the best of 3 medians.
-> results/sweep.csv

    python bench/sweep.py [--quick]"""
import argparse
import csv
import os
import statistics
import time

import torch
import torch.nn.functional as F

import common  # noqa: F401  (puts the project on sys.path)
import fastgn
from fastgn import _C

G, C = 8, 32
NCPU = os.cpu_count()
THREADS = sorted({8, 16, NCPU})


def wall_us(fn, sync, budget_s=0.4, min_reps=5, max_reps=2000):
    fn(); fn(); sync()
    times = []
    stop = time.perf_counter() + budget_s
    while (len(times) < min_reps or time.perf_counter() < stop) and len(times) < max_reps:
        sync()
        t = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - t)
    return statistics.median(times) * 1e6


def cpu_us(fn, rounds=3, **kw):
    return min(wall_us(fn, lambda: None, **kw) for _ in range(rounds))


def device_us(fn, n_calls):
    """Average device time per call with calls queued back to back."""
    fn(); torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(n_calls):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1e3 / n_calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='octave steps, shorter budgets')
    args = ap.parse_args()
    exps = range(2, 23, 2) if args.quick else range(2, 23)        # H = 2^(k/2)
    sizes = sorted({round(2 ** (k / 2)) for k in exps})
    budget = 0.15 if args.quick else 0.4
    nosync, cudasync = (lambda: None), torch.cuda.synchronize
    torch.set_grad_enabled(False)

    rows = []
    hdr = ('H', 'elements', 'cpu_gold', 'cpu_1t', 'cpu_best_mt', 'torch_gpu', 'fastgn_gpu',
           'torch_pin', 'fastgn_pin', 'fastgn_page')
    print(('{:>5} {:>11} ' + '{:>10} ' * 8).format(*hdr), '  (us per call)')
    for H in sizes:
        n = C * H * H
        big = n > 4_000_000
        x = torch.randn(1, C, H, H)
        w, b = torch.randn(C) * 0.5 + 1, torch.randn(C) * 0.1
        cpu_kw = dict(budget_s=1.0 if big else budget, max_reps=50 if big else 2000)

        r = dict(H=H, elements=n)
        r['cpu_gold_us'] = cpu_us(lambda: _C.cpu_forward(x, w, b, G, 1e-5), **cpu_kw)
        torch.set_num_threads(1)
        r['torch_cpu_1t_us'] = cpu_us(lambda: F.group_norm(x, G, w, b), **cpu_kw)
        for nt in THREADS:
            torch.set_num_threads(nt)
            r[f'torch_cpu_{nt}t_us'] = cpu_us(lambda: F.group_norm(x, G, w, b), **cpu_kw)
        best = min(THREADS, key=lambda nt: r[f'torch_cpu_{nt}t_us'])
        r['torch_cpu_mt_us'], r['torch_cpu_mt_threads'] = r[f'torch_cpu_{best}t_us'], best
        torch.set_num_threads(NCPU)

        xg, wg, bg = x.cuda(), w.cuda(), b.cuda()
        torch_fn = lambda: F.group_norm(xg, G, wg, bg)          # noqa: E731
        fast_fn = lambda: fastgn.group_norm(xg, G, wg, bg)      # noqa: E731
        r['torch_gpu_us'] = wall_us(torch_fn, cudasync, budget)
        r['fastgn_gpu_us'] = wall_us(fast_fn, cudasync, budget)
        calls = max(10, min(2000, int(2e9 / max(n, 1)) // 100))
        r['torch_gpu_device_us'] = device_us(torch_fn, calls)
        r['fastgn_gpu_device_us'] = device_us(fast_fn, calls)
        r['torch_gpu_GBps'] = 8 * n / r['torch_gpu_device_us'] / 1e3
        r['fastgn_gpu_GBps'] = 8 * n / r['fastgn_gpu_device_us'] / 1e3

        x_pin, y_pin = x.pin_memory(), torch.empty_like(x).pin_memory()

        def pinned(gn):
            y_pin.copy_(gn(x_pin.cuda(non_blocking=True), G, wg, bg), non_blocking=True)

        r['torch_gpu_pinned_us'] = wall_us(lambda: pinned(F.group_norm), cudasync, budget)
        r['fastgn_gpu_pinned_us'] = wall_us(lambda: pinned(fastgn.group_norm), cudasync, budget)
        r['fastgn_gpu_pageable_us'] = wall_us(
            lambda: fastgn.group_norm(x.cuda(), G, wg, bg).cpu(), cudasync, budget)

        # Sanity: the numbers we time must be the same numbers.
        err = (fast_fn() - torch_fn()).abs().max().item()
        assert err < 1e-4 * (1 + torch_fn().abs().max().item()), f'H={H}: mismatch {err}'
        rows.append(r)
        print(('{:5d} {:11,d} ' + '{:10.1f} ' * 8).format(
            H, n, r['cpu_gold_us'], r['torch_cpu_1t_us'], r['torch_cpu_mt_us'], r['torch_gpu_us'],
            r['fastgn_gpu_us'], r['torch_gpu_pinned_us'], r['fastgn_gpu_pinned_us'],
            r['fastgn_gpu_pageable_us']), flush=True)
        del xg, x_pin, y_pin
        torch.cuda.empty_cache()

    out = common.result_path('sweep.csv', model=False)
    with open(out, 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    common.save_json(dict(info=common.gpu_info(), cpu_threads=NCPU, shape='[1,32,H,H]', groups=G,
                          dtype='float32'), 'sweep_meta.json', model=False)
    print('saved', os.path.relpath(out, common.PROJECT))


if __name__ == '__main__':
    main()
