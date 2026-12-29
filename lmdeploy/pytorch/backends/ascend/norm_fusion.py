# Copyright (c) OpenMMLab. All rights reserved.
"""Shared normalization and derived FP32 weights for Ascend NCP operators."""
from functools import cache

import torch


@cache
def ones(width, device):
    return torch.ones(width, dtype=torch.float32, device=device)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    if not x.is_contiguous():
        x = x.contiguous()
    return torch.ops.npu.npu_rms_norm(x, weight, eps)[0]


def refresh_f32(value, buffer, shape=None):
    """Preserve addresses held by captured graphs across weight reloads."""
    value = value.detach()
    if shape is not None:
        value = value.reshape(shape)
    if buffer is None or buffer.shape != value.shape or buffer.device != value.device:
        return value.to(dtype=torch.float32, copy=True)
    buffer.copy_(value)
    return buffer
