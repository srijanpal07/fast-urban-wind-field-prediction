"""Time a whole replanning step of the research repo's closed-loop route demo
(prediction, model, planning) on CPU, GPU PyTorch and GPU fastgn + CUDA Graph.
Needs the real model.  -> results/full_prediction.json"""
import json
import os
import sys
import time

import torch

import common
from model_bench import Configs

N_SAMPLES, N_STEPS = 20, 20
REAL = dict(model='outputs/phase5/realscale/fm_rs_F6geo.pth',
            db='outputs/phase5/lookup_db/db_demo_city_450_n6.npz',
            mask='data/phase5_cache/demo_city_450/obstacle_mask_z2000.npy',
            condition='data/phase5_cache/demo_city_450/cfd_test_a000.000_s2.0_z2000.npz')


def sync(dev):
    if dev == 'cuda':
        torch.cuda.synchronize()


def run(device, config):
    common.wind_imports()
    import scripts.closed_loop_demo as cld
    rec = dict(prediction=[], model=[], planning=[])
    state = dict(model_t=0.0)

    build = cld.build_model

    def build_model(ck, dev):
        model, gh, gw = build(ck, dev)
        model.eval()
        model.requires_grad_(False)
        if dev == 'cuda':
            Configs(model).set(config)
        sample = model.sample

        def timed_sample(*a, **k):
            sync(dev)
            t0 = time.perf_counter()
            out = sample(*a, **k)
            sync(dev)
            state['model_t'] = time.perf_counter() - t0
            return out
        model.sample = timed_sample
        return model, gh, gw

    predict = cld.predict_multileg

    def predict_multileg(*a, **k):
        predict(*a, **k)
        sync(device)
        t0 = time.perf_counter()
        out = predict(*a, **k)
        sync(device)
        rec['prediction'].append(time.perf_counter() - t0)
        rec['model'].append(state['model_t'])
        return out

    plan_t = dict(t=0.0)

    def timed(fn):
        def f(*a, **k):
            t0 = time.perf_counter()
            out = fn(*a, **k)
            plan_t['t'] += time.perf_counter() - t0
            return out
        return f

    names = ('build_model', 'predict_multileg', '_candidate_routes', 'route_cost_predicted')
    saved = {k: getattr(cld, k) for k in names}         # restored below, so runs do not stack
    cld.build_model = build_model
    cld.predict_multileg = predict_multileg
    cld._candidate_routes = timed(cld._candidate_routes)
    cld.route_cost_predicted = timed(cld.route_cost_predicted)

    argv = ['closed_loop_demo.py', '--device', device,
            '--n-samples', str(N_SAMPLES), '--n-steps', str(N_STEPS)]
    for k, v in REAL.items():
        argv += [f'--{k}', v]
    old_argv, old_cwd = sys.argv, os.getcwd()
    sys.argv = argv
    os.chdir(common.WIND_REPO)
    try:
        cld.main()
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
        for k, fn in saved.items():
            setattr(cld, k, fn)
    # planning covers every call in the run; reported per replan
    rec['planning_total_s'] = plan_t['t']
    return rec


def main():
    which = sys.argv[1:] or ['cpu', 'cuda:pytorch', 'cuda:fastgn+graph']
    path = common.result_path('full_prediction.json')
    out = json.load(open(path)) if os.path.exists(path) else {}
    out.update(n_samples=N_SAMPLES, n_steps=N_STEPS, rho=0.0, inputs=REAL)
    for w in which:
        dev, _, config = w.partition(':')
        if dev == 'cpu':
            torch.set_num_threads(8)                    # fastest setting, see cpu_forecast.py
            config = 'pytorch'
        print(f'=== {dev} {config}', flush=True)
        rec = run(dev, config)
        out.setdefault('runs', {})[f'{dev}:{config}'] = rec
        print(f'>>> {dev}:{config}  prediction {rec["prediction"]}  model {rec["model"]}  '
              f'planning total {rec["planning_total_s"]:.3f} s', flush=True)
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)
    print('wrote', path)


if __name__ == '__main__':
    main()
