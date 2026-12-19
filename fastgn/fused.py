"""Fused GroupNorm -> (FiLM) -> GELU epilogue and one-time float16 weight casting."""
import types

import torch
import torch.nn as nn

from . import _C
from .groupnorm import FastGroupNorm, _autocast_enabled


def _is_gn(m):
    return isinstance(m, nn.GroupNorm)


def _is_exact_gelu(m):
    return isinstance(m, nn.GELU) and m.approximate == 'none'


def _fp16_autocast():
    if not _autocast_enabled():
        return False
    try:
        return torch.get_autocast_dtype('cuda') == torch.float16
    except AttributeError:                                       # older PyTorch
        return torch.get_autocast_gpu_dtype() == torch.float16


def _can_fuse(x):
    """Fuse only gradient-free CUDA calls with a dtype our kernel takes."""
    return (x.is_cuda and x.dtype in (torch.float32, torch.float16) and x.dim() >= 2
            and x.numel() > 0 and not (torch.is_grad_enabled() and x.requires_grad)
            and (_fp16_autocast() or not _autocast_enabled()))


def gn_act(x, norm, film=None, gelu=True):
    """GELU((GroupNorm(x) * w + b) * film) in one kernel; float16 output under float16 autocast."""
    out_half = _fp16_autocast() or (x.dtype == torch.float16 and not _autocast_enabled())
    return _C.gn_act(x, norm.weight, norm.bias, norm.num_groups, norm.eps, film, gelu, out_half)


def _looks_like_resblock(m):
    names = ('norm1', 'act', 'conv1', 'norm2', 't_scale', 'conv2', 'skip')
    return (all(hasattr(m, n) for n in names) and _is_gn(m.norm1) and _is_gn(m.norm2)
            and _is_exact_gelu(m.act) and isinstance(m.conv1, nn.Conv2d)
            and isinstance(m.conv2, nn.Conv2d) and isinstance(m.t_scale, nn.Linear))


def _fused_resblock_forward(self, x, t_emb):
    if not _can_fuse(x):
        return type(self).forward(self, x, t_emb)
    h = gn_act(x, self.norm1)
    h = self.conv1(h)
    scale = 1.0 + self.t_scale(t_emb)
    h = gn_act(h, self.norm2, film=scale)
    h = self.conv2(h)
    return h + self.skip(x)


class FusedGroupNormGELU(FastGroupNorm):
    """GroupNorm with the following GELU folded in."""

    def forward(self, x):
        if _can_fuse(x):
            return gn_act(x, self)
        return nn.functional.gelu(super().forward(x))


def _fuse_sequential(seq):
    n = 0
    mods = list(seq._modules.items())
    for i in range(len(mods) - 2):
        (_, gn), (gelu_key, gelu), (_, conv) = mods[i], mods[i + 1], mods[i + 2]
        if (type(gn) in (nn.GroupNorm, FastGroupNorm) and _is_exact_gelu(gelu)
                and isinstance(conv, nn.Conv2d)):
            gn._fastgn_prev_class = type(gn)
            gn.__class__ = FusedGroupNormGELU
            seq._modules[gelu_key] = _FusedAway(gelu)
            n += 1
    return n


class _FusedAway(nn.Identity):

    def __init__(self, original):
        super().__init__()
        self.original = [original]          # a list, so it is not registered as a submodule


def fuse_model(model):
    """Fuse GroupNorm -> (FiLM) -> GELU in place; returns the number of GroupNorms fused."""
    n = 0
    for m in model.modules():
        if _looks_like_resblock(m) and 'forward' not in m.__dict__:
            m.forward = types.MethodType(_fused_resblock_forward, m)
            n += 2
        elif isinstance(m, nn.Sequential):
            n += _fuse_sequential(m)
    return n


def unfuse_model(model):
    """Undo fuse_model."""
    for m in model.modules():
        if m.__dict__.get('forward') is not None and getattr(m.forward, '__func__', None) is _fused_resblock_forward:
            del m.forward
        if isinstance(m, nn.Sequential):
            for k, sub in list(m._modules.items()):
                if isinstance(sub, _FusedAway):
                    m._modules[k] = sub.original[0]
                elif type(sub) is FusedGroupNormGELU:
                    sub.__class__ = sub.__dict__.pop('_fastgn_prev_class', nn.GroupNorm)


_FP16_MODULES = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d,
                 nn.ConvTranspose3d, nn.Linear, nn.MultiheadAttention)


def cast_weights_fp16(model):
    """Store conv/linear/attention weights in float16 once (valid only under float16
    autocast). The float32 originals are kept so captured CUDA Graphs stay valid."""
    n = 0
    for m in model.modules():
        if not isinstance(m, _FP16_MODULES):
            continue
        for name, p in m.named_parameters(recurse=False):
            if p.dtype != torch.float32 and not hasattr(p, '_fastgn_fp32'):
                continue
            if not hasattr(p, '_fastgn_fp32'):
                p._fastgn_fp32 = p.data
                p._fastgn_fp16 = p.data.to(torch.float16)
            p.data = p._fastgn_fp16
            n += 1
    return n


def restore_weights(model):
    """Undo cast_weights_fp16."""
    for p in model.parameters():
        if hasattr(p, '_fastgn_fp32'):
            p.data = p._fastgn_fp32
