"""Drop-in GroupNorm using the custom CUDA forward kernel; backward is PyTorch's
native_group_norm_backward fed the saved mean and rstd."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import _C

_SUPPORTED = (torch.float32, torch.float16)


def _autocast_enabled() -> bool:
    try:
        return torch.is_autocast_enabled('cuda')
    except TypeError:                       # older PyTorch: no device argument
        return torch.is_autocast_enabled()


def group_norm(x, num_groups, weight=None, bias=None, eps=1e-5):
    """torch.nn.functional.group_norm; unsupported inputs fall back to PyTorch."""
    if not x.is_cuda or x.dtype not in _SUPPORTED or x.dim() < 2 or x.numel() == 0:
        return F.group_norm(x, num_groups, weight, bias, eps)
    out_fp32 = x.dtype == torch.float32 or _autocast_enabled()
    return _C.group_norm(x, weight, bias, num_groups, eps, out_fp32)


class FastGroupNorm(nn.GroupNorm):
    """nn.GroupNorm with the custom forward kernel. Same parameters, same state_dict."""

    def forward(self, x):
        return group_norm(x, self.num_groups, self.weight, self.bias, self.eps)


def patch_model(model: nn.Module) -> int:
    """Switch every nn.GroupNorm in `model` to FastGroupNorm in place; returns the count."""
    n = 0
    for m in model.modules():
        if type(m) is nn.GroupNorm:
            m.__class__ = FastGroupNorm
            n += 1
    return n


def unpatch_model(model: nn.Module) -> int:
    """Undo patch_model."""
    n = 0
    for m in model.modules():
        if type(m) is FastGroupNorm:
            m.__class__ = nn.GroupNorm
            n += 1
    return n
