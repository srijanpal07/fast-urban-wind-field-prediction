"""Forecast time when `chunk_size` ensemble members run together as one batch,
PyTorch vs fastgn + CUDA Graph.  -> results/batch_members.json"""
import json
import statistics
import time

import torch

import common
from model_bench import Configs

CHUNKS = (1, 2, 5, 10, 20)
CONFIGS = ('pytorch', 'fastgn+graph')
REPS = 5


def forecast(model, ckpt, case, chunk):
    torch.manual_seed(0)
    return model.sample(case['obs'], case['geo'], n_samples=20, n_steps=20, rho=0.0, device='cuda',
                        solid_mask=case['solid'], use_physics_prior=ckpt.get('use_physics_prior', True),
                        prior_noise_std=0.3, prior_field=None,
                        prior_projection=ckpt.get('prior_projection', 'fft'),
                        residual_base=None, chunk_size=chunk)


def main():
    model, ckpt = common.load_model('cuda')
    case = common.load_inputs(ckpt, 'cuda')[0][0]
    cfg = Configs(model)
    out = dict(n_samples=20, n_steps=20, rho=0.0, reps=REPS, results={})
    for name in CONFIGS:
        cfg.set(name)
        for chunk in CHUNKS:
            forecast(model, ckpt, case, chunk)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            ts = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                forecast(model, ckpt, case, chunk)
                torch.cuda.synchronize()
                ts.append(time.perf_counter() - t0)
            r = dict(chunk=chunk, calls=20 // chunk * 20 if 20 % chunk == 0 else None,
                     median_s=statistics.median(ts), all_s=ts,
                     peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
            out['results'].setdefault(name, []).append(r)
            print(f'{name:14s} chunk {chunk:2d}: {r["median_s"]:.3f} s  '
                  f'({r["calls"]} calls)  peak {r["peak_mem_gb"]:.1f} GB', flush=True)
    cfg.reset()
    path = common.result_path('batch_members.json')
    with open(path, 'w') as f:
        json.dump(out, f, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
