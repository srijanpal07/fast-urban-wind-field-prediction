"""The fused GroupNorm -> FiLM -> GELU kernel must match the unfused sequence
bitwise; also checks fuse_model and fp16 weight storage.  Run: python tests/test_fused.py"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fastgn  # noqa: E402
from test_groupnorm import DEV, SHAPES, _inputs, _max_err  # noqa: E402


def _unfused(x, G, w, b, film, gelu, out_dtype):
    y = fastgn._C.forward(x, w, b, G, 1e-5, True)[0]            # float32 GroupNorm
    if film is not None:
        y = y * film.float()[:, :, None, None]
    if gelu:
        y = F.gelu(y)
    return y.to(out_dtype)


def test_gn_act_bitwise_vs_unfused():
    for (N, C, H, W, G) in SHAPES:
        for in_dtype, out_half in ((torch.float16, True), (torch.float32, False),
                                   (torch.float16, False), (torch.float32, True)):
            x, w, b = _inputs(N, C, H, W, dtype=in_dtype)
            film = (1.0 + 0.3 * torch.randn(N, C, device=DEV)).half()     # as the model's FiLM
            for f, gelu in ((None, True), (film, True), (film, False), (None, False)):
                out = fastgn._C.gn_act(x, w, b, G, 1e-5, f, gelu, out_half)
                ref = _unfused(x, G, w, b, f, gelu, torch.float16 if out_half else torch.float32)
                assert out.dtype == ref.dtype
                assert torch.equal(out, ref), (f'{(N, C, H, W, G)} {in_dtype} film={f is not None} '
                                               f'gelu={gelu}: max |diff| {_max_err(out, ref):.2e}')


def test_gn_act_vs_pytorch():
    for (N, C, H, W, G) in SHAPES:
        x, w, b = _inputs(N, C, H, W)
        film = 1.0 + 0.3 * torch.randn(N, C, device=DEV)
        ref = F.gelu(F.group_norm(x, G, w, b, 1e-5) * film[:, :, None, None])
        out = fastgn._C.gn_act(x, w, b, G, 1e-5, film, True, False)
        assert _max_err(out, ref) < 5e-5, f'{(N, C, H, W, G)}'


class ResBlock(nn.Module):
    """Same structure as the wind model's ResBlock2D."""

    def __init__(self, cin, cout, temb=16):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.act = nn.GELU()
        self.t_scale = nn.Linear(temb, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, t):
        h = self.conv1(self.act(self.norm1(x)))
        h = self.norm2(h)
        h = h * (1.0 + self.t_scale(t)[:, :, None, None])
        h = self.conv2(self.act(h))
        return h + self.skip(x)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
                                 nn.Conv2d(16, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.GELU())
        self.b1 = ResBlock(32, 64)
        self.b2 = ResBlock(64, 64)

    def forward(self, x, t):
        return self.b2(self.b1(self.enc(x), t), t)


def _net():
    torch.manual_seed(0)
    net = Net().to(DEV).eval().requires_grad_(False)
    x = torch.randn(2, 2, 75, 75, device=DEV)
    t = torch.randn(2, 16, device=DEV)
    return net, x, t


def _run(net, x, t, grad=False):
    with torch.set_grad_enabled(grad), torch.autocast('cuda', dtype=torch.float16):
        return net(x, t)


def test_fuse_model_bitwise_and_reversible():
    torch.backends.cudnn.deterministic = True
    net, x, t = _net()
    fastgn.patch_model(net)
    ref = _run(net, x, t)
    sd = {k: v.clone() for k, v in net.state_dict().items()}
    n = fastgn.fuse_model(net)
    assert n == 5, n            # 2 per ResBlock + the GroupNorm -> GELU -> Conv in enc (not the last pair)
    assert net.state_dict().keys() == sd.keys()
    out = _run(net, x, t)
    assert torch.equal(out, ref), f'max |diff| {_max_err(out, ref):.2e}'
    fastgn.unfuse_model(net)
    assert torch.equal(_run(net, x, t), ref)
    assert isinstance(net.enc[2], nn.GELU) and 'forward' not in net.b1.__dict__


def test_fused_model_gradient_path_falls_back():
    """With an input gradient (DPS, rho > 0) the fused blocks run the original code."""
    net, x, t = _net()
    fastgn.patch_model(net)
    xr = x.clone().requires_grad_(True)
    (g_ref,) = torch.autograd.grad(_run(net, xr, t, grad=True).float().sum(), xr)
    fastgn.fuse_model(net)
    xr = x.clone().requires_grad_(True)
    (g_fused,) = torch.autograd.grad(_run(net, xr, t, grad=True).float().sum(), xr)
    fastgn.unfuse_model(net)
    assert _max_err(g_fused, g_ref) / (g_ref.abs().max().item() + 1e-6) < 1e-3


def test_cast_weights_fp16_bitwise_and_reversible():
    torch.backends.cudnn.deterministic = True
    net, x, t = _net()
    ref = _run(net, x, t)
    originals = {k: v for k, v in net.state_dict().items()}
    n = fastgn.cast_weights_fp16(net)
    assert n == 18, n           # 9 conv/linear layers (2 enc, 3 + 2 in the blocks, 2 t_scale) x (weight, bias)
    assert net.b1.conv1.weight.dtype == torch.float16 and net.b1.norm1.weight.dtype == torch.float32
    assert torch.equal(_run(net, x, t), ref)
    fastgn.restore_weights(net)
    for k, v in net.state_dict().items():
        assert v.data_ptr() == originals[k].data_ptr(), k        # the very same float32 tensors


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
