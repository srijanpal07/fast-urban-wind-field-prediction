"""torch.compile (default, reduce-overhead, max-autotune) vs fastgn on the full
forecast: compile time, forecast time and error vs CFD.  -> results/compile_bench.json

    python bench/compile_bench.py [--reps 5] [--modes default reduce-overhead max-autotune]"""
import argparse
import statistics
import sys
import os
import time

import torch

import common
import fastgn

sys.path.insert(0, os.path.join(common.PROJECT, 'tests'))
from test_model_acceptance import rmse_vs_truth, field_rmse, TOLERANCE  # noqa: E402


class Compiled:
    """model.forward through torch.compile. With CUDA Graphs (cudagraph trees) an
    output buffer is reused by the next call, so mark each step and hand out a copy."""

    def __init__(self, eager, mode):
        self.fn = torch.compile(eager, mode=mode, fullgraph=False)
        self.graphs = mode in ('reduce-overhead', 'max-autotune')

    def __call__(self, *args, **kwargs):
        if self.graphs:
            torch.compiler.cudagraph_mark_step_begin()
        out = self.fn(*args, **kwargs)
        return out.clone() if self.graphs else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--modes', nargs='+', default=['default', 'reduce-overhead', 'max-autotune'])
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = True

    model, ckpt = common.load_model()
    cases, kind = common.load_inputs(ckpt)
    case = cases[0]
    seed = case.get('seed', 0)
    fluid = case['fluid'] if 'fluid' in case else ~case['solid'].cpu()
    eager_forward = model.forward
    print(f"{common.gpu_info()['gpu']}  torch {torch.__version__}  inputs: {kind}  case {case.get('name')}")

    compiled = {}

    def set_cfg(name):
        model.__dict__.pop('forward', None)
        fastgn.disable_cuda_graph(model)
        fastgn.restore_weights(model)
        fastgn.unfuse_model(model)
        fastgn.unpatch_model(model)
        if name.startswith('compile:'):
            mode = name.split(':', 1)[1]
            if name not in compiled:
                compiled[name] = Compiled(eager_forward, mode)
            model.forward = compiled[name]
        elif name != 'pytorch':
            fastgn.patch_model(model)
            if 'fused' in name:
                fastgn.fuse_model(model)
            if 'fp16w' in name:
                fastgn.cast_weights_fp16(model)
            fastgn.enable_cuda_graph(model)

    names = ['pytorch'] + [f'compile:{m}' for m in a.modes] + ['fastgn+graph', 'fastgn+fused+fp16w+graph']
    run = lambda: common.sample(model, ckpt, case, 0.0, seed=seed)  # noqa: E731

    res, outputs = {}, {}
    for n in names:
        set_cfg(n)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            out = run()
            torch.cuda.synchronize()
        except Exception as e:                          # report a failed compile instead of aborting
            print(f'  {n:<28} FAILED: {type(e).__name__}: {str(e)[:300]}')
            res[n] = dict(failed=f'{type(e).__name__}: {str(e)[:1000]}')
            continue
        first = time.perf_counter() - t0
        outputs[n] = out.cpu()
        run()
        torch.cuda.synchronize()
        res[n] = dict(first_forecast_s=first, runs_s=[])
        print(f'  {n:<28} first forecast (incl. compile/capture) {first:7.1f} s', flush=True)

    ok = [n for n in names if 'failed' not in res[n]]
    for _ in range(a.reps):
        for n in ok:
            set_cfg(n)
            t, _ = common.cuda_time(run, reps=1, warmup=0)
            res[n]['runs_s'].append(t)
    set_cfg('pytorch')

    base = statistics.median(res['pytorch']['runs_s'])
    ref = outputs['pytorch']
    for n in ok:
        r = res[n]
        r['median_s'] = statistics.median(r['runs_s'])
        r['speedup_vs_pytorch'] = base / r['median_s']
        r['mean_field_rmse_vs_pytorch'] = field_rmse(ref, outputs[n], fluid)
        if 'gt' in case:
            r['rmse_fluid'] = rmse_vs_truth(outputs[n], case['gt'], case['fluid'] if 'fluid' in case else fluid)
            r['d_rmse_fluid'] = r['rmse_fluid'] - rmse_vs_truth(ref, case['gt'], case['fluid'] if 'fluid' in case else fluid)
        r['within_tolerance'] = r['mean_field_rmse_vs_pytorch'] < TOLERANCE

    print(f'\nFull forecast, rho = 0, 20 x 20, median of {a.reps} interleaved runs:')
    for n in names:
        r = res[n]
        if 'failed' in r:
            print(f'  {n:<28} failed')
            continue
        d = f"  dRMSE vs CFD {r['d_rmse_fluid']:+.1e}" if 'd_rmse_fluid' in r else ''
        print(f"  {n:<28} {r['median_s']:.3f} s  {r['speedup_vs_pytorch']:.2f}x  "
              f"(first {r['first_forecast_s']:.0f} s)  mean-field diff vs PyTorch "
              f"{r['mean_field_rmse_vs_pytorch']:.1e} m/s{d}")

    common.save_json(dict(info=common.gpu_info(), case=case.get('name'), reps=a.reps, results=res),
                     'compile_bench.json')


if __name__ == '__main__':
    main()
