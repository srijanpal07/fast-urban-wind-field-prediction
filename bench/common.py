"""Shared helpers for the benchmarks and the acceptance test.

    WIND_MODEL  'standin' or 'real' (default: real if WIND_REPO is set and the
                checkpoint exists, else the stand-in from standin_model.py)
    WIND_REPO   path to the research repository
    WIND_CKPT   checkpoint, relative to WIND_REPO or absolute"""
import json
import os
import statistics
import sys
import time

import torch

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(PROJECT, 'results')
FIGURES = os.path.join(RESULTS, 'figures')
DATA = os.path.join(PROJECT, 'data')

WIND_REPO = os.environ.get('WIND_REPO', '')
WIND_CKPT = os.environ.get('WIND_CKPT', 'outputs/phase5/realscale/fm_rs_F6geo.pth')
INPUTS = os.path.join(DATA, 'demo450_inputs.pt')    # written by bench/prepare_inputs.py

sys.path.insert(0, PROJECT)


def wind_imports():
    """Make the research repo importable (src.*, scripts/*)."""
    for p in (WIND_REPO, os.path.join(WIND_REPO, 'scripts')):
        if p not in sys.path:
            sys.path.insert(0, p)


def _ckpt_path(ckpt_path=None):
    path = ckpt_path or WIND_CKPT
    if os.path.isabs(path):
        return path
    return os.path.join(WIND_REPO, path) if WIND_REPO else ''


def using_standin():
    choice = os.environ.get('WIND_MODEL', '').lower()
    if choice in ('standin', 'real'):
        return choice == 'standin'
    return not os.path.exists(_ckpt_path())


def load_model(device='cuda', ckpt_path=None):
    """Returns (model, ckpt), or the stand-in and its config if the real model is unavailable."""
    if using_standin():
        from standin_model import build_standin
        print('Model: stand-in U-Net with random weights (bench/standin_model.py)')
        model, cfg = build_standin(device)
        model.requires_grad_(False)
        return model, cfg
    wind_imports()
    from src.models.loader import build_model
    path = _ckpt_path(ckpt_path)
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model, _, _ = build_model(ckpt, device)
    model.eval()
    # DPS needs only the input gradient.
    model.requires_grad_(False)
    return model, ckpt


def load_inputs(ckpt, device='cuda'):
    """Real inputs from prepare_inputs.py if present, else random ones."""
    if os.path.exists(INPUTS) and not ckpt.get('standin'):
        cases = torch.load(INPUTS, map_location='cpu', weights_only=False)
        for c in cases:
            for k in ('obs', 'geo', 'solid'):
                c[k] = c[k].to(device)
        return cases, 'real (demo_city_450 held-out angles)'
    H, W = ckpt['grid_h'], ckpt['grid_w']
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(1, ckpt['obs_channels'], H, W, generator=g) * 0.5
    obs[:, 3] = torch.rand(1, H, W, generator=g)
    geo = torch.randn(1, ckpt.get('geo_in_channels', 2), H, W, generator=g)
    solid = torch.zeros(H, W, dtype=torch.bool)
    solid[H // 3:H // 2, W // 3:W // 2] = True
    return [dict(name='random', obs=obs.to(device), geo=geo.to(device), solid=solid.to(device))], 'random'


def sample(model, ckpt, case, rho, seed=0, n_samples=20, n_steps=20, device='cuda'):
    """One prediction with the project's current inference settings."""
    torch.manual_seed(seed)
    return model.sample(case['obs'], case['geo'], n_samples=n_samples, n_steps=n_steps,
                        rho=rho, device=device, solid_mask=case['solid'],
                        use_physics_prior=ckpt.get('use_physics_prior', True),
                        prior_noise_std=0.3, prior_field=None,
                        prior_projection=ckpt.get('prior_projection', 'fft'),
                        residual_base=None, chunk_size=1)


def cuda_time(fn, reps=10, warmup=3):
    """Median wall time (s) of fn(), synchronising the GPU around every call."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


def gpu_info():
    p = torch.cuda.get_device_properties(0)
    return dict(gpu=p.name, sm_count=p.multi_processor_count, torch=torch.__version__,
                cuda=torch.version.cuda, cpu_threads=os.cpu_count())


def result_path(name, model=True):
    """results/<name>, with a _standin suffix for stand-in runs."""
    if model and using_standin():
        stem, ext = os.path.splitext(name)
        name = f'{stem}_standin{ext}'
    return os.path.join(RESULTS, name)


def save_json(obj, name, model=True):
    os.makedirs(RESULTS, exist_ok=True)
    path = result_path(name, model)
    with open(path, 'w') as f:
        json.dump(obj, f, indent=1)
    print('wrote', os.path.relpath(path, PROJECT))
    return path
