"""The forecast on the CPU: one U-Net forward per thread count, then a full
forecast with the fastest.  -> results/cpu_forecast.json

    python bench/cpu_forecast.py [--threads 8 16 24] [--reps 3]"""
import argparse
import statistics
import time

import torch

import common


def timed(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--threads', type=int, nargs='+', default=[8, 16, 24])
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()

    model, ckpt = common.load_model(device='cpu')
    cases, inputs = common.load_inputs(ckpt, device='cpu')
    case = cases[0]
    H, W = case['obs'].shape[-2:]
    x = torch.randn(1, 2, 1, H, W)
    s = torch.full((1,), 0.5)

    def fwd():
        with torch.no_grad():
            model(x, s, case['obs'], case['geo'])

    print('1. One U-Net forward on the CPU (float32)')
    per_thread = {}
    for n in a.threads:
        torch.set_num_threads(n)
        per_thread[n] = timed(fwd, a.reps) * 1e3
        print(f'   {n:2d} threads: {per_thread[n]:8.1f} ms')
    best = min(per_thread, key=per_thread.get)
    torch.set_num_threads(best)

    print(f'2. One full forecast, rho = 0, {best} threads')
    t0 = time.perf_counter()
    with torch.no_grad():
        common.sample(model, ckpt, case, rho=0.0, device='cpu')
    t_sample = time.perf_counter() - t0
    print(f'   {t_sample:.1f} s')

    common.save_json(dict(cpu=torch.__config__.parallel_info().splitlines()[0], inputs=inputs,
                          checkpoint=common.WIND_CKPT, threads_tested=a.threads,
                          unet_forward_ms=per_thread, best_threads=best,
                          forecast_rho0_s=t_sample), 'cpu_forecast.json')


if __name__ == '__main__':
    main()
