"""Whole-forecast acceptance test: A = PyTorch, A' = PyTorch again, B = fastgn,
C = B + CUDA Graph, D = C + fusion + fp16 weights, all with the same seed.
Passes if |dRMSE vs CFD| < 0.0006 m/s (noise floor / 10) for every case, or the
mean-field difference is below that when no ground truth is available.
Run: python tests/test_model_acceptance.py [--rho 0 0.5]"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'bench'))
import common  # noqa: E402
import fastgn  # noqa: E402

NOISE_FLOOR = 0.006          # m/s, training seed-to-seed variation
TOLERANCE = NOISE_FLOOR / 10


def rmse_vs_truth(ens, gt, region):
    """ens [N,2,1,H,W]; gt [2,10,H,W]; RMSE of the ensemble mean over `region`."""
    m = ens[:, :, 0].float().mean(0)                                  # [2,H,W]
    err2 = ((m[:, None] - gt) ** 2).sum(0)                            # [10,H,W]
    return err2[:, region].mean().sqrt().item()


def field_rmse(a, b, region):
    d2 = ((a[:, :, 0].float().mean(0) - b[:, :, 0].float().mean(0)) ** 2).sum(0)
    return d2[region].mean().sqrt().item()


def run(rhos):
    torch.backends.cudnn.benchmark = False
    model, ckpt = common.load_model()
    cases, kind = common.load_inputs(ckpt)
    if kind == 'random':
        print('No real inputs found: run bench/prepare_inputs.py first. Using random inputs '
              '(ground-truth columns will be skipped).')
    rows, ok = [], True
    for rho in rhos:
        for c in cases:
            fastgn.unpatch_model(model)
            a = common.sample(model, ckpt, c, rho, seed=c.get('seed', 0)).cpu()
            a2 = common.sample(model, ckpt, c, rho, seed=c.get('seed', 0)).cpu()
            fastgn.patch_model(model)
            b = common.sample(model, ckpt, c, rho, seed=c.get('seed', 0)).cpu()
            fastgn.enable_cuda_graph(model)
            g = common.sample(model, ckpt, c, rho, seed=c.get('seed', 0)).cpu()
            fastgn.disable_cuda_graph(model)
            fastgn.fuse_model(model)
            fastgn.cast_weights_fp16(model)
            fastgn.enable_cuda_graph(model)
            d = common.sample(model, ckpt, c, rho, seed=c.get('seed', 0)).cpu()
            fastgn.disable_cuda_graph(model)
            fastgn.restore_weights(model)
            fastgn.unfuse_model(model)
            fastgn.unpatch_model(model)
            fluid = c['fluid'] if 'fluid' in c else ~c['solid'].cpu()
            r = dict(case=c['name'], rho=rho,
                     max_abs_diff=(a - b).abs().max().item(),
                     mean_field_rmse_A_vs_B=field_rmse(a, b, fluid),
                     mean_field_rmse_A_vs_A2=field_rmse(a, a2, fluid),
                     max_abs_diff_A_vs_A2=(a - a2).abs().max().item(),
                     max_abs_diff_A_vs_C=(a - g).abs().max().item(),
                     max_abs_diff_B_vs_C=(b - g).abs().max().item(),
                     max_abs_diff_A_vs_D=(a - d).abs().max().item(),
                     max_abs_diff_C_vs_D=(g - d).abs().max().item())
            if 'gt' in c:
                for reg in ('fluid', 'box'):
                    ra = rmse_vs_truth(a, c['gt'], c[reg])
                    rb = rmse_vs_truth(b, c['gt'], c[reg])
                    rc = rmse_vs_truth(g, c['gt'], c[reg])
                    rd = rmse_vs_truth(d, c['gt'], c[reg])
                    r[f'rmse_{reg}_all'] = rd
                    r[f'd_rmse_{reg}_all'] = rd - ra
                    r[f'rmse_{reg}_pytorch'] = ra
                    r[f'rmse_{reg}_fastgn'] = rb
                    r[f'rmse_{reg}_fastgn_graph'] = rc
                    r[f'd_rmse_{reg}'] = rb - ra
                    r[f'd_rmse_{reg}_graph'] = rc - ra
                passed = all(abs(r[k]) < TOLERANCE for reg in ('fluid', 'box')
                             for k in (f'd_rmse_{reg}', f'd_rmse_{reg}_graph', f'd_rmse_{reg}_all'))
            else:
                passed = max(r['mean_field_rmse_A_vs_B'], field_rmse(a, g, fluid),
                             field_rmse(a, d, fluid)) < TOLERANCE
            r['pass'] = passed
            ok &= passed
            rows.append(r)
            gt_part = (f"  RMSE box {r['rmse_box_pytorch']:.4f} -> {r['rmse_box_fastgn']:.4f} "
                       f"(d={r['d_rmse_box']:+.1e}, all: {r['d_rmse_box_all']:+.1e})" if 'gt' in c else '')
            print(f"rho={rho:<4} {c['name']:<14} max|A-B| {r['max_abs_diff']:.1e}  "
                  f"mean-field RMSE A-B {r['mean_field_rmse_A_vs_B']:.1e} "
                  f"(PyTorch vs itself {r['mean_field_rmse_A_vs_A2']:.1e})  "
                  f"max|B-C| {r['max_abs_diff_B_vs_C']:.1e}  max|C-D| {r['max_abs_diff_C_vs_D']:.1e}"
                  f"{gt_part}  "
                  f"{'ok' if passed else 'FAIL'}", flush=True)
    common.save_json(dict(info=common.gpu_info(), inputs=kind, checkpoint=common.WIND_CKPT,
                          noise_floor_ms=NOISE_FLOOR, tolerance_ms=TOLERANCE, rows=rows),
                     'acceptance.json')
    print('ACCEPTANCE TEST', 'PASSED' if ok else 'FAILED')
    return ok


def test_model_acceptance():
    assert run([0.0])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--rho', type=float, nargs='+', default=[0.0, 0.5])
    sys.exit(0 if run(ap.parse_args().rho) else 1)
