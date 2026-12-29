# Copyright (c) OpenMMLab. All rights reserved.
import torch
from torch.nn import functional as F

from ..residual_mlp import ResidualMLPImpl
from .norm_fusion import fused_rms_norm, ones, refresh_f32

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
        unit = ones(attention.shape[-1], attention.device)
        att_norm = fused_rms_norm(attention.float(), unit, _EPS)
        combined = torch.addcmul(residual.float(), att_norm, self._scale_f32(attention_scale, 0))
        normalized = fused_rms_norm(combined, self._scale_f32(post_scale, 1), _EPS).to(attention.dtype)
        activated = torch.ops.npu.npu_swiglu(F.linear(normalized, fc1), -1)
        projected = F.linear(activated, fc2).float()
        proj_norm = fused_rms_norm(projected, unit, _EPS)
        return torch.addcmul(combined, proj_norm, self._scale_f32(mlp_scale, 2)).to(attention.dtype)
