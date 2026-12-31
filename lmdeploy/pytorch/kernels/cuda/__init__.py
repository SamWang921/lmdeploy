# Copyright (c) OpenMMLab. All rights reserved.
import importlib

from ..default.w8a8_kernels import per_channel_quant
from .apply_rotary_pos_emb import apply_rotary_pos_emb
from .fill_kv_cache import fill_kv_cache
from .flatten_kv_cache import flatten_kv_cache
from .moe.fused_moe import fused_moe
from .multinomial_sampling import multinomial_sampling
from .rms_norm import rms_norm

# Defer modules that bind ``tl.extra.cuda.libdevice`` at import time so
# non-CUDA Triton builds (such as Triton-Ascend) can import shared helpers
# under ``lmdeploy.pytorch.kernels.cuda`` without monkeypatching Triton.
_LAZY_EXPORTS = {
    'flash_attn_varlen_func': ('.flashattention', 'flash_attn_varlen_func'),
    'flash_attn_with_kvcache': ('.pagedattention', 'flash_attn_with_kvcache'),
    'fused_moe_w8a8': ('.moe.w8a8', 'fused_moe_w8a8'),
    'matmul_kernel_dynamic_quant': ('.w8a8_triton_kernels', 'matmul_kernel_dynamic_quant'),
    'per_token_quant_int8': ('.w8a8_triton_kernels', 'per_token_quant_int8'),
    'rms_norm_dynamic_quant': ('.w8a8_triton_kernels', 'rms_norm_dynamic_quant'),
}

__all__ = [
    'apply_rotary_pos_emb',
    'fused_moe',
    'flash_attn_with_kvcache',
    'fill_kv_cache',
    'multinomial_sampling',
    'rms_norm',
    'matmul_kernel_dynamic_quant',
    'per_channel_quant',
    'per_token_quant_int8',
    'rms_norm_dynamic_quant',
    'flash_attn_varlen_func',
    'flatten_kv_cache',
    'fused_moe_w8a8',
]


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name, __name__), attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
