# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend compact NCP attention with paged KV writes and graph-safe decode."""
import torch

from lmdeploy.pytorch import envs as _envs

from ..default.mla_projection import _EPS, DefaultMLAProjectionImpl
from .graph_utils import graph_read_window, stream_capturing
from .norm_fusion import ones

try:
    from ...kernels.ascend.triton_ops.mla_attention import (
        batched_mla_attention_dynamic_decode,
        batched_mla_attention_headinner,
        prefill_mla_attention_cube,
        write_kv_decode_masked,
    )
except ImportError:
    prefill_mla_attention_cube = write_kv_decode_masked = None
    batched_mla_attention_dynamic_decode = batched_mla_attention_headinner = None


def _supports_triton_geometry(rank, pos):
    # Both tl.arange extents must be powers of two.
    return rank >= 128 and rank & (rank - 1) == 0 and pos >= 64 and pos & (pos - 1) == 0


def _flat_slots(blocks, positions, page_size):
    page_ids = blocks.gather(1, positions // page_size).long()
    return page_ids * page_size + positions % page_size


class AscendMLAProjectionImpl(DefaultMLAProjectionImpl):
    def supports_dynamic_decode(self, config) -> bool:
        # Both the model config and the projected weights expose these dimensions.
        rank, pos = config.kv_lora_rank, config.qk_pos_emb_head_dim
        return (_envs.ncp_mla_dyn_window and batched_mla_attention_dynamic_decode is not None
                and _supports_triton_geometry(rank, pos))

    @staticmethod
    def _norm(x, weight):
        if x.device.type != 'npu':
            return DefaultMLAProjectionImpl._norm(x, weight)
        return torch.ops.npu.npu_rms_norm(x.float(), weight.float(), _EPS)[0]

    @staticmethod
    def _content_scale(key_raw):
        if key_raw.device.type != 'npu':
            return DefaultMLAProjectionImpl._content_scale(key_raw)
        unit = ones(key_raw.shape[-1], key_raw.device)
        return torch.ops.npu.npu_rms_norm(key_raw.float(), unit, _EPS)[1].squeeze(-1)

    @staticmethod
    def _rope(values, cos, sin):
        if values.device.type != 'npu' or values.size(-1) >= 896:
            return DefaultMLAProjectionImpl._rope(values, cos, sin)
        return torch.ops.npu.npu_rotary_mul(
            values.float()[None], cos[None, :, None], sin[None, :, None], rotary_mode='half').squeeze(0)

    def forward_compact(self, query, key, positions, inv_freq, factor, weights, content_key_weight,
                        pages, scales, metadata, history_lengths, query_lengths, compact_plan=None):
        q, records, gains = self._project_compact_inputs(
            query, key, positions, inv_freq, factor, weights, content_key_weight)
        page_size = pages.size(1)
        blocks = metadata.block_offsets
        # Compact-cache requests guarantee per-layer contiguous storage.
        pages = pages.view(-1, pages.size(-1))
        scales = scales.view(-1, scales.size(-1))
        if all(n == 1 for n in query_lengths):
            capturing = stream_capturing(q)
            if (q.device.type == 'npu' and q.dtype == torch.bfloat16 and write_kv_decode_masked is not None
                    and pages.is_contiguous() and scales.is_contiguous() and metadata.kv_seqlens is not None):
                write_kv_decode_masked(records, gains, blocks, positions, metadata.kv_seqlens, pages, scales, page_size)
            else:
                slots = _flat_slots(blocks, positions[:, None], page_size).flatten()
                if capturing:
                    # The padded rows point at slot zero. Never publish their projections.
                    live = metadata.kv_seqlens[:, None] > 0
                    records = torch.where(live, records, pages.index_select(0, slots))
                    gains = torch.where(live, gains, scales.index_select(0, slots))
                pages.index_copy_(0, slots, records)
                scales.index_copy_(0, slots, gains)
            return self._attend_compact_decode(q, weights, content_key_weight, pages, scales, blocks,
                                               metadata.kv_seqlens, page_size, history_lengths, capturing)

        heads, qk_dim, pos_dim, v_dim, rank = self._dims(weights)
        output = q.new_empty((len(q), heads, v_dim))
        value_weight = self._value_weight_t(weights)
        start = 0
        for request, (history, count) in enumerate(zip(history_lengths, query_lengths)):
            if not count:
                continue
            end = start + count
            pos = torch.arange(history + count, device=q.device)
            slots = blocks[request, pos // page_size].long() * page_size + pos % page_size
            pages.index_copy_(0, slots[history:], records[start:end])
            scales.index_copy_(0, slots[history:], gains[start:end])
            output[start:end] = self._attend_compact_prefill_vectorized(
                q[start:end], history, pages[slots], scales[slots], weights.k_content_norm,
                content_key_weight, value_weight, rank, qk_dim, (qk_dim + pos_dim) ** -0.5)
            start = end
        return output

    @staticmethod
    def _attend_compact_prefill_vectorized(q, history, records, scales, gain, key_weight, value_weight,
                                           rank, qk_dim, scale_factor):
        """Gather each request once and apply the causal mask only to the score matrix."""
        if q.device.type == 'npu' and q.dtype == torch.bfloat16 and prefill_mla_attention_cube is not None:
            return prefill_mla_attention_cube(q, history, records, scales, gain, key_weight, value_weight,
                                              rank, qk_dim, scale_factor)
        count, heads = q.shape[:2]
        q_scaled = q[:, :, :qk_dim] * gain
        absorbed = (q_scaled.transpose(0, 1) @ key_weight).transpose(0, 1).float()
        q_pos = q[:, :, qk_dim:].float()
        rec_lat = records[:, :rank].float()
        rec_pos = records[:, rank:].float()
        scales = scales.float().T
        pos = torch.arange(history + count, device=q.device)
        out = q.new_empty((count, heads, value_weight.size(-1)))
        start = 0
        while start < count:
            # Bound temporary scores while keeping the shared records two-dimensional.
            rows = min(64, count - start)
            rows = min(rows, max(1, (1 << 18) // (history + start + rows)))
            end = start + rows
            width = history + end
            scores = (absorbed[start:end] @ rec_lat[:width].T) * scales[:, :width]
            scores = scores + q_pos[start:end] @ rec_pos[:width].T
            invalid = pos[:width] > pos[history + start:width, None]
            scores = (scores * scale_factor).masked_fill(invalid[:, None], float('-inf'))
            probs = torch.softmax(scores, dim=-1)
            latent = (probs @ rec_lat[:width]).to(q.dtype)
            out[start:end] = (latent.unsqueeze(2) @ value_weight).squeeze(2)
            start = end
        return out

    def _attend_compact_decode(self, q, weights, key_weight, pages, scales, blocks, lengths,
                               page_size, history_lengths, capturing):
        heads, qk_dim, pos_dim, v_dim, rank = self._dims(weights)
        value_weight = self._value_weight_t(weights)
        gain = weights.k_content_norm
        scale = (qk_dim + pos_dim) ** -0.5
        if ((capturing or q.device.type == 'npu') and q.dtype == torch.bfloat16
                and self.supports_dynamic_decode(weights)):
            if not capturing:
                n_pages = max(1, (max(history_lengths) + page_size) // page_size)
                blocks = blocks[:, :min(blocks.size(1), n_pages)]
            return batched_mla_attention_dynamic_decode(
                q, gain, key_weight, value_weight, blocks, pages, scales, lengths,
                scale, rank, qk_dim, v_dim, heads, q.dtype, page_size=page_size)

        # Eager execution can exceed the static capture window. Always rebuild
        # indices from the live page table as predictor requests can change.
        window = min(graph_read_window(), blocks.size(1) * page_size) if capturing else max(history_lengths) + 1
        pos = torch.arange(window, device=q.device)
        idx = _flat_slots(blocks, pos.expand(len(q), -1), page_size)
        if (batched_mla_attention_headinner is not None and q.device.type == 'npu'
                and _supports_triton_geometry(rank, pos_dim)):
            out = batched_mla_attention_headinner(
                q, gain, key_weight, value_weight, idx, pages, scales, lengths - 1, window,
                scale, rank, qk_dim, v_dim, heads, q.dtype)
        else:
            # Static reads can touch uninitialized KV slots. Zero them before the value product.
            live = pos < lengths[:, None]
            rec = torch.where(live[:, :, None], pages[idx], 0).float()
            factors = torch.where(live[:, :, None], scales[idx], 0).float()
            scaled = q[:, :, :qk_dim] * gain
            absorbed = (scaled.transpose(0, 1) @ key_weight).transpose(0, 1).float()
            scores = (absorbed @ rec[:, :, :rank].transpose(1, 2)) * factors.transpose(1, 2)
            scores = scores + q[:, :, qk_dim:].float() @ rec[:, :, rank:].transpose(1, 2)
            probs = (scores * scale).masked_fill(~live[:, None], -1e30).softmax(-1)
            latent = (probs @ rec[:, :, :rank]).to(q.dtype)
            out = (latent.transpose(0, 1) @ value_weight).transpose(0, 1)
        return torch.where(lengths[:, None, None] > 0, out, 0)
