# Copyright (c) OpenMMLab. All rights reserved.
"""Portable PyTorch reference for expanded and compact NCP attention."""
import torch
from torch.nn import functional as F

from ..mla_projection import MLAProjectionImpl

_EPS = 1e-6


class DefaultMLAProjectionImpl(MLAProjectionImpl):
    @staticmethod
    def _norm(x, weight):
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + _EPS) * weight.float()

    @staticmethod
    def _content_scale(key_raw):
        return torch.rsqrt(key_raw.float().square().mean(-1) + _EPS)

    def _pos_deinterleave(self, raw, weight):
        normed = self._norm(raw, weight)
        return torch.cat((normed[..., 0::2], normed[..., 1::2]), dim=-1).to(raw.dtype)

    @staticmethod
    def _rope(values, cos, sin):
        width = values.shape[-1]
        vf = values.float()
        rotated = torch.cat((-vf[..., width // 2:], vf[..., :width // 2]), dim=-1)
        return torch.addcmul(vf * cos[:, None], rotated, sin[:, None])

    @staticmethod
    def _dims(weights):
        pos_dim = weights.q_pos_norm.shape[0]
        qk_dim = weights.q_content_norm.shape[0]
        total = qk_dim + pos_dim
        heads = weights.q_up.shape[0] // total
        rank = weights.kv_norm.shape[0]
        v_dim = weights.kv_up.shape[0] // heads - qk_dim
        return heads, qk_dim, pos_dim, v_dim, rank

    def supports_compact(self, dtype, config) -> bool:
        return dtype == torch.bfloat16 and config is not None

    def _project(self, query, key, positions, inv_freq, factor, weights):
        heads, qk_dim, pos_dim, _, rank = self._dims(weights)
        q_gain = weights.q_norm_gain if weights.q_norm_gain is not None else weights.q_norm + 1.0
        kv_gain = weights.kv_norm_gain if weights.kv_norm_gain is not None else weights.kv_norm + 1.0
        q_down = self._norm(F.linear(query, weights.q_down), q_gain).to(query.dtype)
        qup = F.linear(q_down, weights.q_up).reshape(len(query), heads, qk_dim + pos_dim)
        q_content = self._norm(qup[:, :, :qk_dim], weights.q_content_norm).to(query.dtype)
        kv_down = F.linear(key, weights.kv_down)
        latent = self._norm(kv_down[:, :rank], kv_gain).to(key.dtype)

        # Both positional projections use the same angles and rotary scaling.
        freq = inv_freq.to(query.device, torch.float32)
        angles = positions.float()[:, None] * torch.cat((freq, freq))[None, :]
        q_pos = self._pos_deinterleave(qup[:, :, qk_dim:], weights.q_pos_norm)
        k_pos = self._pos_deinterleave(kv_down[:, rank:rank + pos_dim], weights.k_pos_norm)
        pos = torch.cat((q_pos, k_pos[:, None]), dim=1)
        rotated = (self._rope(pos, angles.cos(), angles.sin()) * factor).to(query.dtype)
        return torch.cat((q_content, rotated[:, :heads]), dim=-1), latent, rotated[:, heads]

    def _project_compact_inputs(self, query, key, positions, inv_freq, factor, weights, key_weight=None):
        heads, qk_dim, _, v_dim, rank = self._dims(weights)
        q, latent, k_pos = self._project(query, key, positions, inv_freq, factor, weights)
        if key_weight is None:
            key_weight = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, :qk_dim].contiguous()
        key_raw = F.linear(latent, key_weight.view(heads * qk_dim, rank)).reshape(len(query), heads, qk_dim)
        return q, torch.cat((latent, k_pos), dim=-1), self._content_scale(key_raw)

    def forward(self, query, key, positions, inv_freq, factor, weights):
        heads, qk_dim, pos_dim, v_dim, _ = self._dims(weights)
        q, latent, k_pos = self._project(query, key, positions, inv_freq, factor, weights)
        kv = F.linear(latent, weights.kv_up).reshape(len(query), heads, qk_dim + v_dim)
        k_content = self._norm(kv[:, :, :qk_dim], weights.k_content_norm).to(key.dtype)
        k = torch.cat((k_content, k_pos[:, None].expand(-1, heads, pos_dim)), dim=-1)
        return q, k, kv[:, :, qk_dim:].contiguous()

    def project_output(self, hidden, weight, *, decoding=False):
        return F.linear(hidden, weight)

    def _value_weight_t(self, weights):
        heads, qk_dim, _, v_dim, rank = self._dims(weights)
        return weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, qk_dim:].transpose(1, 2)

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        q, records, gains = self._project_compact_inputs(
            query, key, positions, inv_freq, factor, weights, content_key_weight)
        blocks = metadata.block_offsets
        page_size = pages.size(1)
        heads, qk_dim, pos_dim, v_dim, rank = self._dims(weights)
        result = q.new_zeros((len(q), heads, v_dim))
        value_weight = self._value_weight_t(weights)
        start = 0
        for i, (history, count) in enumerate(zip(history_lengths, query_lengths)):
            for offset in range(count):
                row = start + offset
                total = history + offset + 1
                pos = torch.arange(total, device=q.device)
                ids = blocks[i, pos // page_size].long()
                lanes = pos % page_size
                pages[ids[-1], lanes[-1], 0] = records[row]
                scales[ids[-1], lanes[-1]] = gains[row]
                rec = pages[ids, lanes, 0].float()
                scale = scales[ids, lanes].float().T
                scaled = q[row, :, :qk_dim] * weights.k_content_norm
                absorbed = (scaled[:, None] @ content_key_weight).squeeze(1).float()
                scores = (absorbed @ rec[:, :rank].T) * scale + q[row, :, qk_dim:].float() @ rec[:, rank:].T
                probs = torch.softmax(scores * (qk_dim + pos_dim) ** -0.5, dim=-1)
                latent = (probs @ rec[:, :rank]).to(q.dtype)
                result[row] = (latent[:, None] @ value_weight).squeeze(1)
            start += count
        return result
