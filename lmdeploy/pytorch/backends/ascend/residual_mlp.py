# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch.nn import functional as F

from ..residual_mlp import ResidualMLPImpl
from .norm_fusion import fused_rms_norm, ones, refresh_f32

try:
    from ...kernels.ascend.triton_ops.ncp_residual_concept import (
        can_fuse_width,
        fused_normalize_streams,
        fused_residual_mlp_post,
        fused_residual_mlp_pre,
    )
except ImportError:
    can_fuse_width = None
    fused_normalize_streams = fused_residual_mlp_pre = fused_residual_mlp_post = None

_EPS = 1e-6


class AscendResidualMLPImpl(ResidualMLPImpl):
    def __init__(self):
        self._scales_f32_cache = [None, None, None]

    def prepare_weights(self, attention_scale, post_scale, mlp_scale):
        for i, scale in enumerate((attention_scale, post_scale, mlp_scale)):
            self._scales_f32_cache[i] = refresh_f32(scale, self._scales_f32_cache[i])

    def _scale_f32(self, scale, index):
        cached = self._scales_f32_cache[index]
        return cached if cached is not None else scale.float()

    def normalize_streams(self, streams, gain, block, *, grouped=True):
        if (fused_normalize_streams is not None and 1 <= len(streams) <= 3
                and can_fuse_width(streams[0]) and all(s.shape == streams[0].shape for s in streams)):
            return fused_normalize_streams(streams, gain, _EPS)
        weight = gain.to(streams[0].dtype)
        return tuple(fused_rms_norm(stream, weight, _EPS) for stream in streams)

    def normalize(self, hidden, weight, block):
        return self.normalize_streams((hidden,), weight + 1.0, block)[0]

    def forward(self, attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                prepared_scales=False):
        if not attention.numel():
            return attention.new_empty(attention.shape)
        if not prepared_scales:
            attention_scale = attention_scale + 1.0
            post_scale = post_scale + 1.0
            mlp_scale = mlp_scale + 1.0
        att_s = self._scale_f32(attention_scale, 0)
        post_s = self._scale_f32(post_scale, 1)
        mlp_s = self._scale_f32(mlp_scale, 2)
        if fused_residual_mlp_pre is not None and can_fuse_width(attention):
            combined, normalized = fused_residual_mlp_pre(attention, residual, att_s, post_s, _EPS)
            activated = torch.ops.npu.npu_swiglu(F.linear(normalized, fc1), -1)
            projected = F.linear(activated, fc2)
            return fused_residual_mlp_post(projected, combined, mlp_s, _EPS)
        unit = ones(attention.shape[-1], attention.device)
        att_norm = fused_rms_norm(attention.float(), unit, _EPS)
        combined = torch.addcmul(residual.float(), att_norm, att_s)
        normalized = fused_rms_norm(combined, post_s, _EPS).to(attention.dtype)
        activated = torch.ops.npu.npu_swiglu(F.linear(normalized, fc1), -1)
        projected = F.linear(activated, fc2).float()
        proj_norm = fused_rms_norm(projected, unit, _EPS)
        return torch.addcmul(combined, proj_norm, mlp_s).to(attention.dtype)
