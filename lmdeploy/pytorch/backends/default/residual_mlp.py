# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP residual MLP and input normalization."""

import torch
from torch.nn import functional as F

from ..residual_mlp import ResidualMLPImpl

_EPS = 1e-6


def _inv_rms(values: torch.Tensor) -> torch.Tensor:
    return torch.rsqrt(values.square().mean(-1, keepdim=True) + _EPS)


class DefaultResidualMLPImpl(ResidualMLPImpl):
    def normalize_streams(self, streams, gain, block, *, grouped=True):
        outputs = []
        gain_f = gain.float()
        for stream in streams:
            x_f = stream.float()
            out = (x_f * _inv_rms(x_f) * gain_f).to(stream.dtype)
            outputs.append(out.contiguous())
        return tuple(outputs)

    def normalize(self, hidden, weight, block):
        gain = weight + 1.0
        return self.normalize_streams((hidden,), gain, block)[0]

    def forward(self, attention, residual, attention_scale, post_scale, mlp_scale, fc1, fc2, block,
                prepared_scales=False):
        if not prepared_scales:
            attention_scale = attention_scale + 1.0
            post_scale = post_scale + 1.0
            mlp_scale = mlp_scale + 1.0
        if attention.numel() == 0:
            return attention.new_empty(attention.shape)
        att_f = attention.float()
        res_f = residual.float()
        att_scale_f = attention_scale.float()
        post_scale_f = post_scale.float()
        mlp_scale_f = mlp_scale.float()
        att_inv = _inv_rms(att_f)
        # addcmul keeps the exact fp32 op order (res + (a * b)) with one
        # dispatch instead of two; bit-exactness verified at op level.
        combined = torch.addcmul(res_f, att_f * att_inv, att_scale_f)
        comb_inv = _inv_rms(combined)
        normalized = ((combined * comb_inv) * post_scale_f).to(attention.dtype)
        packed = F.linear(normalized, fc1).float()
        width = packed.shape[-1] // 2
        gate, up = packed[:, :width], packed[:, width:]
        activated = ((gate * torch.sigmoid(gate)) * up).to(attention.dtype)
        projected = F.linear(activated, fc2).float()
        proj_inv = _inv_rms(projected)
        output = torch.addcmul(combined, projected * proj_inv, mlp_scale_f)
        return output.to(attention.dtype)
