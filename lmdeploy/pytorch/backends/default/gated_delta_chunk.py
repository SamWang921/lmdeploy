# Copyright (c) OpenMMLab. All rights reserved.
"""Device-independent NCP whole-layer GDN implementation.

The reference implementation uses an explicit per-token recurrence with the same BF16/FP32 materialization boundaries as
the CUDA chunked/recurrent kernels.
"""

import torch
from torch.nn import functional as F

from ..gated_delta_chunk import (
    GatedDeltaChunkImpl,
    GatedDeltaDecodeMetadata,
)


def _neg_exp_a_log(weights):
    if weights.neg_exp_a_log is not None:
        return weights.neg_exp_a_log.float()
    return -weights.a_log.float().exp()


def _unit_l2(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.square().sum(-1, keepdim=True) + eps)
    return (xf * inv).to(x.dtype)


class DefaultGatedDeltaChunkImpl(GatedDeltaChunkImpl):
    def __init__(self, spec):
        self.spec = spec
        self.key_width = spec.num_key_heads * spec.key_head_dim
        self.value_width = spec.num_value_heads * spec.value_head_dim
        self.split_sizes = (self.key_width, self.key_width, self.value_width, self.value_width,
                            spec.num_value_heads, spec.num_value_heads)

    def _project(self, q, k, v, weights):
        sides = weights.projection.split(self.split_sizes, dim=0)
        q_proj = F.linear(q, sides[0])
        k_proj = F.linear(k, sides[1])
        v_proj = F.linear(v, sides[2])
        z_proj = F.linear(q, sides[3])
        beta_proj = F.linear(q, sides[4])
        alpha_proj = F.linear(q, sides[5])
        return q_proj, k_proj, v_proj, z_proj, beta_proj, alpha_proj

    def _finish(self, core, z, weights):
        dtype = core.dtype
        values = core.float()
        gain = weights.output_norm.float() + 1.0
        inv_rms = torch.rsqrt(values.square().mean(-1, keepdim=True) + self.spec.norm_eps)
        norm = (values * inv_rms * gain).to(dtype)
        hidden = (norm.float() * F.silu(z.float())).to(dtype)
        flat = hidden.reshape(hidden.shape[0], -1)
        return F.linear(flat, weights.output)

    def _f32_weights(self, weights):
        return weights.convolution.float(), weights.dt_bias.float(), _neg_exp_a_log(weights)

    @torch.inference_mode()
    def forward(self, q, k, v, weights, state, metadata, workspace):
        spec = self.spec
        num_tokens = len(q)
        output_width = weights.output.shape[0]
        if num_tokens == 0:
            return q.new_empty((0, output_width))

        q_proj, k_proj, v_proj, z_proj, beta_proj, alpha_proj = self._project(q, k, v, weights)
        raw = torch.cat((q_proj, k_proj, v_proj), dim=-1)
        z = z_proj.reshape(num_tokens, spec.num_value_heads, spec.value_head_dim)
        beta = torch.sigmoid(beta_proj.float()).to(q.dtype).float()
        alpha = alpha_proj.float()
        conv_weight, dt_bias, neg_exp = self._f32_weights(weights)
        decay_g = neg_exp * F.softplus(alpha + dt_bias)
        if isinstance(metadata, GatedDeltaDecodeMetadata):
            core = self._decode(raw, beta, decay_g, conv_weight, state, metadata.slots)
        else:
            core = self._prefill(raw, beta, decay_g, conv_weight, state, metadata)
        return self._finish(core, z, weights)

    def _decode(self, raw, beta, decay_g, conv_weight, state, slots):
        requests = [(slot, -1, row, 1, None) for row, slot in enumerate(slots.tolist())]
        return self._run_requests(raw, beta, decay_g, conv_weight, state, requests)

    def _prefill(self, raw, beta, decay_g, conv_weight, state, metadata):
        conv_state = state.conv_state
        history_len = conv_state.size(-1)
        checkpoint = getattr(metadata, 'checkpoint', None)
        internal_targets = {}
        if checkpoint is not None and getattr(checkpoint, 'ids', None) is not None:
            ids = checkpoint.ids.tolist()
            ends = checkpoint.offsets.tolist()
            for i, (dest, end) in enumerate(zip(ids, ends)):
                if dest:
                    internal_targets[i] = (int(dest), int(end))

        if checkpoint is not None and checkpoint.short_conv_spans:
            for start_row, length, src, dst in checkpoint.short_conv_spans:
                target = conv_state[dst]
                history = target[:, :-length]
                if src:
                    history.copy_(conv_state[src, :, length:])
                else:
                    history.zero_()
                target[:, -length:].copy_(raw[start_row:start_row + length].T)

        requests = []
        offset = 0
        for i, (start, count, slot) in enumerate(zip(metadata.starts, metadata.counts, metadata.state_ids_cpu)):
            requests.append((slot, start, offset, count, internal_targets.get(i)))
            offset += count
        core = self._run_requests(raw, beta, decay_g, conv_weight, state, requests)
        if checkpoint is not None:
            if checkpoint.final_copies:
                checkpoint.copy_final(state)
            for end_row, dest in checkpoint.conv_spans:
                conv_state[dest].copy_(raw[end_row - history_len:end_row].T)

        return core

    def _run_requests(self, raw, beta, decay_g, conv_weight, state, requests):
        spec = self.spec
        core = raw.new_empty((len(raw), spec.num_value_heads, spec.value_head_dim))
        for request in requests:
            self._run_request(raw, beta, decay_g, conv_weight, state, core, request)
        return core

    def _run_request(self, raw, beta, decay_g, conv_weight, state, core_rows, request):
        """Advance one request in token order, including any interior checkpoint."""
        slot, start, offset, count, internal = request
        spec = self.spec
        conv_state, recurrent_state = state.conv_state, state.recurrent_state
        ratio = spec.num_value_heads // spec.num_key_heads
        query_scale = spec.key_head_dim ** -0.5
        state_dtype = recurrent_state.dtype
        if slot > 0 and start != 0:
            history = conv_state[slot]
            recurrent = recurrent_state[slot].float()
        else:
            history = conv_state.new_zeros(conv_state.shape[1:])
            recurrent = raw.new_zeros(recurrent_state.shape[1:], dtype=torch.float32)
        fused_decode = count == 1
        for local in range(count):
            row = offset + local
            new_raw = raw[row]
            if fused_decode:
                window = torch.cat((history, new_raw.to(history.dtype).unsqueeze(1)), dim=1)
                acc = (window.float() * conv_weight).sum(-1)
                convolved = F.silu(acc).to(raw.dtype)
                history = window[:, 1:]
            else:
                acc = (history[:, 0].float() * conv_weight[:, 0]
                       + history[:, 1].float() * conv_weight[:, 1]
                       + history[:, 2].float() * conv_weight[:, 2]
                       + new_raw.float() * conv_weight[:, 3])
                convolved = (acc * torch.sigmoid(acc)).to(raw.dtype)
                history = torch.stack((history[:, 1], history[:, 2], new_raw.to(history.dtype)), dim=1)

            qk = convolved[:2 * self.key_width].reshape(2 * spec.num_key_heads, spec.key_head_dim)
            qk = _unit_l2(qk)
            query, key = qk.split(spec.num_key_heads, dim=0)
            query = query.repeat_interleave(ratio, dim=0).float()
            key = key.repeat_interleave(ratio, dim=0).float()
            value = convolved[2 * self.key_width:].reshape(spec.num_value_heads, spec.value_head_dim).float()
            beta_t = beta[row]
            g_t = decay_g[row].exp()

            decayed = recurrent * g_t[:, None, None]
            prediction = (decayed * key[:, None, :]).sum(-1)
            delta = (value - prediction) * beta_t[:, None]
            recurrent = decayed + key[:, None, :] * delta[:, :, None]
            core = (recurrent * query[:, None, :]).sum(-1) * query_scale
            core_rows[row] = core.to(raw.dtype)

            if internal is not None and local + 1 == internal[1]:
                dest = internal[0]
                if dest > 0:
                    recurrent_state[dest] = recurrent.to(state_dtype)

        if slot > 0:
            conv_state[slot].copy_(history)
            recurrent_state[slot].copy_(recurrent.to(state_dtype))
