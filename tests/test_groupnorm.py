"""fastgn vs PyTorch GroupNorm: forward (fp32 and fp16 autocast), saved stats,
gradients, module patching and fallbacks.  Run: python tests/test_groupnorm.py"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fastgn  # noqa: E402

DEV = 'cuda'

# (N, C, H, W, groups): every GroupNorm input in the wind model, plus edge cases.
MODEL_SHAPES = [
    (1, 64, 300, 300, 8), (1, 32, 300, 300, 8), (1, 128, 150, 150, 8), (1, 16, 300, 300, 4),
    (1, 64, 150, 150, 8), (1, 256, 75, 75, 8), (1, 512, 38, 38, 8), (1, 8, 300, 300, 8),
    (1, 128, 75, 75, 8), (1, 256, 38, 38, 8), (1, 512, 19, 19, 8),
]
EDGE_SHAPES = [
    (1, 32, 2, 2, 8), (1, 8, 3, 3, 8), (1, 24, 151, 151, 8), (3, 64, 75, 75, 8),
    (20, 32, 300, 300, 8), (2, 16, 5, 7, 4), (1, 32, 384, 384, 8), (1, 4, 10, 10, 1),
]
SHAPES = MODEL_SHAPES + EDGE_SHAPES


def _inputs(N, C, H, W, dtype=torch.float32, seed=0, offset=0.0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = (torch.randn(N, C, H, W, device=DEV, generator=g) * 2.0 + offset).to(dtype)
    w = torch.rand(C, device=DEV, generator=g) + 0.5
    b = torch.rand(C, device=DEV, generator=g) - 0.5
    return x, w, b


def _max_err(a, b):
    return (a.float() - b.float()).abs().max().item()


def test_forward_fp32():
    for (N, C, H, W, G) in SHAPES:
        x, w, b = _inputs(N, C, H, W)
        ref = F.group_norm(x, G, w, b, 1e-5)
        out = fastgn.group_norm(x, G, w, b, 1e-5)
        assert out.dtype == torch.float32
        err = _max_err(out, ref)
        assert err < 2e-5, f'{(N, C, H, W, G)}: max |err| {err:.2e}'


def test_forward_fp16_autocast():
    for (N, C, H, W, G) in SHAPES:
        x, w, b = _inputs(N, C, H, W, dtype=torch.float16)
        with torch.autocast('cuda', dtype=torch.float16):
            ref = F.group_norm(x, G, w, b, 1e-5)          # autocast -> float32 GroupNorm
            out = fastgn.group_norm(x, G, w, b, 1e-5)
        assert out.dtype == ref.dtype == torch.float32, (out.dtype, ref.dtype)
        err = _max_err(out, ref)
        assert err < 2e-5, f'{(N, C, H, W, G)}: max |err| {err:.2e}'


def test_forward_fp16_no_autocast():
    x, w, b = _inputs(1, 32, 300, 300, dtype=torch.float16)
    ref = F.group_norm(x, 8, w.half(), b.half(), 1e-5)
    out = fastgn.group_norm(x, 8, w, b, 1e-5)
    assert out.dtype == torch.float16
    assert _max_err(out, ref) < 1e-2                       # float16 output resolution


def test_statistics_match_native():
    for (N, C, H, W, G) in SHAPES:
        x, w, b = _inputs(N, C, H, W, offset=3.0)
        _, mean_ref, rstd_ref = torch.ops.aten.native_group_norm(x, w, b, N, C, H * W, G, 1e-5)
        _, mean, rstd = fastgn._C.forward(x, w, b, G, 1e-5, True)
        assert mean.shape == mean_ref.shape and rstd.shape == rstd_ref.shape
        assert _max_err(mean, mean_ref) < 1e-5 * 4
        assert (rstd / rstd_ref - 1).abs().max().item() < 1e-5


def test_backward_fp32():
    for (N, C, H, W, G) in SHAPES:
        x, w, b = _inputs(N, C, H, W)
        gy = torch.randn_like(x)
        xr, wr, br = (t.clone().requires_grad_(True) for t in (x, w, b))
        F.group_norm(xr, G, wr, br, 1e-5).backward(gy)
        xf, wf, bf = (t.clone().requires_grad_(True) for t in (x, w, b))
        fastgn.group_norm(xf, G, wf, bf, 1e-5).backward(gy)
        for name, a, r in (('x', xf.grad, xr.grad), ('w', wf.grad, wr.grad), ('b', bf.grad, br.grad)):
            scale = r.abs().max().item() + 1e-6
            assert _max_err(a, r) / scale < 1e-4, f'{(N, C, H, W, G)} grad {name}'


def test_backward_fp16_autocast_input_only():
    """The DPS case: gradient w.r.t. the input only, inside autocast."""
    x, w, b = _inputs(1, 64, 150, 150, dtype=torch.float16)
    gy = torch.randn(1, 64, 150, 150, device=DEV)
    xr = x.clone().requires_grad_(True)
    xf = x.clone().requires_grad_(True)
    with torch.autocast('cuda', dtype=torch.float16):
        yr = F.group_norm(xr, 8, w, b, 1e-5)
        yf = fastgn.group_norm(xf, 8, w, b, 1e-5)
    (gr,) = torch.autograd.grad(yr, xr, gy)
    (gf,) = torch.autograd.grad(yf, xf, gy)
    assert gf.dtype == gr.dtype == torch.float16
    assert _max_err(gf, gr) / (gr.abs().max().item() + 1e-6) < 2e-3


def test_patch_model():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU(),
                        nn.Conv2d(32, 16, 3, padding=1), nn.GroupNorm(4, 16)).to(DEV)
    x = torch.randn(2, 3, 64, 64, device=DEV)
    sd_before = {k: v.clone() for k, v in net.state_dict().items()}
    ref = net(x)
    assert fastgn.patch_model(net) == 2
    assert all(type(m) is not nn.GroupNorm for m in net.modules())
    assert net.state_dict().keys() == sd_before.keys()
    assert all(torch.equal(net.state_dict()[k], v) for k, v in sd_before.items())
    out = net(x)
    assert _max_err(out, ref) < 1e-5
    assert fastgn.unpatch_model(net) == 2
    assert _max_err(net(x), ref) == 0.0


def test_fallbacks():
    x = torch.randn(2, 16, 8, 8)
    w, b = torch.ones(16), torch.zeros(16)
    assert torch.allclose(fastgn.group_norm(x, 4, w, b), F.group_norm(x, 4, w, b))       # CPU
    xb = torch.randn(1, 16, 8, 8, device=DEV, dtype=torch.bfloat16)
    assert fastgn.group_norm(xb, 4).dtype == torch.bfloat16                              # bf16
    xn = torch.randn(1, 32, 40, 40, device=DEV).transpose(2, 3)                          # non-contiguous
    assert _max_err(fastgn.group_norm(xn, 8), F.group_norm(xn, 8)) < 2e-5


def test_cpu_reference():
    x, w, b = _inputs(2, 32, 33, 33)
    y, mean, rstd = fastgn._C.cpu_forward(x.cpu(), w.cpu(), b.cpu(), 8, 1e-5)
    assert _max_err(y, F.group_norm(x, 8, w, b, 1e-5).cpu()) < 2e-5


if __name__ == '__main__':
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f'PASS  {name}')
        except Exception as e:                                   # noqa: BLE001
            failed += 1
            print(f'FAIL  {name}: {type(e).__name__}: {e}')
    print(f'\n{len(tests) - failed}/{len(tests)} passed')
    sys.exit(1 if failed else 0)
