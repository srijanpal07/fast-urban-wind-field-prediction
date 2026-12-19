"""fastgn - fast GroupNorm forward for small-batch inference (EE 5351 final project)."""
from . import _C
from .fused import cast_weights_fp16, fuse_model, gn_act, restore_weights, unfuse_model
from .groupnorm import FastGroupNorm, group_norm, patch_model, unpatch_model
from .graphs import disable_cuda_graph, enable_cuda_graph

__all__ = ['FastGroupNorm', 'group_norm', 'patch_model', 'unpatch_model',
           'fuse_model', 'unfuse_model', 'gn_act', 'cast_weights_fp16', 'restore_weights',
           'enable_cuda_graph', 'disable_cuda_graph', '_C']
