# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend GDN with batched decode and chunked prefill."""
from functools import cache

import torch
from torch.nn import functional as F

from lmdeploy.pytorch import envs as _envs

from ..default.gated_delta_chunk import DefaultGatedDeltaChunkImpl, _neg_exp_a_log, _unit_l2
from .graph_utils import stream_capturing
from .norm_fusion import fused_rms_norm, refresh_f32

try:
    from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd as _fla_chunk_fwd
except ImportError:
    _fla_chunk_fwd = None

try:
    from ...kernels.ascend.triton_ops.gdn_decode_batched_state import (
        gdn_decode_batched_state_update,
        gdn_finish_norm_gate,
    )
    from ...kernels.ascend.triton_ops.gdn_state_io import gather_masked_rows, scatter_masked_rows
except ImportError:
    gdn_decode_batched_state_update = gdn_finish_norm_gate = None
    gather_masked_rows = scatter_masked_rows = None


def _fla_npu_supported(query, key, value, out_dtype):
    return (_fla_chunk_fwd is not None and _envs.ncp_gdn_fla_npu and query.device.type == 'npu'
            and out_dtype == torch.bfloat16 and key.shape[-1] in (64, 128)
            and query.shape[-2:] == key.shape[-2:] == value.shape[-2:])


@cache
def _chunk_masks(bt, device):
    idx = torch.arange(bt, device=device)
    return idx[:, None] > idx, idx[:, None] >= idx


def _unit_lower_inv(A: torch.Tensor) -> torch.Tensor:
    """Inverse of ``I + A`` for batched strictly-lower-triangular ``A``.

    ``A``: [N, L, L] fp32 with L a power of two. Block-doubling (pure matmul,
    no LU/triangular-solve dispatch): merging ``[[P, 0], [R, Q]]`` gives
    ``[[P^-1, 0], [-Q^-1 R P^-1, Q^-1]]`` for unit lower triangular blocks.
    """
    *lead, L, _ = A.shape    # 1x1 unit lower blocks are the identity.
    N = A.numel() // (L * L)
    A = A.reshape(N, L, L)
    X = torch.ones((N, L, 1, 1), dtype=A.dtype, device=A.device)
    b = 1
    while b < L:
        nb = L // (2 * b)
        R = A.view(N, nb, 2 * b, nb, 2 * b)[:, :, b:, :, :b]
        R = R.permute(0, 1, 3, 2, 4).diagonal(dim1=1, dim2=2)
        R = R.permute(0, 3, 1, 2).contiguous()             # [N, nb, b, b]
        Pi = X[:, 0::2]
        Qi = X[:, 1::2]
        Ri = -(Qi @ (R @ Pi))
        Z = Pi.new_zeros((N, nb, b, b))
        X = torch.cat((torch.cat((Pi, Z), -1), torch.cat((Ri, Qi), -1)), -2)
        b *= 2
    return X.reshape(*lead, L, L)


def _refresh_projection(buffer, weight):
    if (buffer is None or buffer.shape != weight.shape or buffer.dtype != weight.dtype
            or buffer.device != weight.device):
        return weight.contiguous()
    return buffer.copy_(weight)


class AscendGatedDeltaChunkImpl(DefaultGatedDeltaChunkImpl):
    def __init__(self, spec):
        super().__init__(spec)
        self._f32_weights_cache = None
        self._out_norm_gain_f32 = None
        self._qzba_sizes = (self.key_width, *self.split_sizes[3:])
        self._w_qzba = self._w_k = self._w_v = None

    def prepare_weights(self, weights):
        cached = self._f32_weights_cache or (None,) * 4
        conv = refresh_f32(weights.convolution, cached[0])
        bias = refresh_f32(weights.dt_bias, cached[1])
        neg = refresh_f32(_neg_exp_a_log(weights), cached[2])
        conv_t = refresh_f32(conv.t().contiguous(), cached[3])
        self._f32_weights_cache = (conv, bias, neg, conv_t)
        self._out_norm_gain_f32 = refresh_f32(weights.output_norm.float() + 1.0, self._out_norm_gain_f32)

        q, k, v, z, beta, alpha = weights.projection.detach().split(self.split_sizes)
        self._w_qzba = _refresh_projection(self._w_qzba, torch.cat((q, z, beta, alpha)))
        self._w_k = _refresh_projection(self._w_k, k)
        self._w_v = _refresh_projection(self._w_v, v)

    def _project(self, q, k, v, weights):
        if q.data_ptr() == k.data_ptr() == v.data_ptr() and q.shape == k.shape == v.shape:
            return F.linear(q, weights.projection).split(self.split_sizes, dim=-1)
        if self._w_qzba is None:
            return super()._project(q, k, v, weights)
        query, z, beta, alpha = F.linear(q, self._w_qzba).split(self._qzba_sizes, dim=-1)
        return query, F.linear(k, self._w_k), F.linear(v, self._w_v), z, beta, alpha

    def _f32_weights(self, weights):
        if self._f32_weights_cache is None:
            self.prepare_weights(weights)
        return self._f32_weights_cache[:3]

    def _finish(self, core, z, weights):
        if core.device.type != 'npu':
            return super()._finish(core, z, weights)
        gain = self._out_norm_gain_f32
        if gain is None:
            gain = weights.output_norm.float() + 1.0
        width = core.size(-1)
        if (gdn_finish_norm_gate is not None and core.dtype == z.dtype == torch.bfloat16
                and 0 < width <= 256 and width & (width - 1) == 0):
            hidden = gdn_finish_norm_gate(core, z, gain, self.spec.norm_eps)
        else:
            norm = fused_rms_norm(core.float(), gain, self.spec.norm_eps).to(core.dtype)
            hidden = (norm.float() * F.silu(z.float())).to(core.dtype)
        return F.linear(hidden.flatten(1), weights.output)

    def _decode(self, raw, beta, decay_g, conv_weight, state, slots):
        """Use the same device-side update in eager and captured decode."""
        spec = self.spec
        nk, nv = spec.num_key_heads, spec.num_value_heads
        kd, vd = spec.key_head_dim, spec.value_head_dim
        conv, recurrent = state.conv_state, state.recurrent_state
        contiguous = conv.is_contiguous() and recurrent.is_contiguous()
        if (raw.device.type == 'npu' and self._f32_weights_cache is not None
                and slots.dtype in (torch.int32, torch.int64)
                and gdn_decode_batched_state_update is not None and contiguous and conv.size(-1) == 3
                and kd == vd and kd & (kd - 1) == 0 and raw.dtype == torch.bfloat16):
            core = raw.new_empty((len(raw), nv, vd))
            gdn_decode_batched_state_update(recurrent, conv, slots, raw, self._f32_weights_cache[3],
                                            decay_g.exp(), beta, core, kd ** -0.5, 1e-6, nk, nv, kd, vd)
            return core

        if not stream_capturing(raw):
            return super()._decode(raw, beta, decay_g, conv_weight, state, slots)
        decay = decay_g.exp()
        use_state_io = contiguous and gather_masked_rows is not None
        if use_state_io:
            history = gather_masked_rows(conv, slots)
            previous = gather_masked_rows(recurrent, slots).float()
        else:
            live = (slots != 0)[:, None, None]
            old_history = conv[slots]
            old_state = recurrent[slots]
            history = torch.where(live, old_history, 0)
            previous = torch.where(live.unsqueeze(-1), old_state, 0).float()

        window = torch.cat((history, raw.unsqueeze(2)), dim=2)
        convolved = F.silu((window.float() * conv_weight).sum(-1)).to(raw.dtype)
        qk = convolved[:, :2 * self.key_width].reshape(len(raw), 2 * nk, kd)
        query, key = _unit_l2(qk).repeat_interleave(nv // nk, dim=1).float().chunk(2, dim=1)
        value = convolved[:, 2 * self.key_width:].reshape(len(raw), nv, vd).float()
        decayed = previous * decay[:, :, None, None]
        prediction = (decayed * key[:, :, None, :]).sum(-1)
        delta = (value - prediction) * beta[:, :, None]
        updated = decayed + key[:, :, None, :] * delta.unsqueeze(-1)
        core = (updated * query[:, :, None, :]).sum(-1) * (kd ** -0.5)
        new_state = updated.to(recurrent.dtype)
        if use_state_io:
            scatter_masked_rows(conv, slots, window[:, :, 1:])
            scatter_masked_rows(recurrent, slots, new_state)
        else:
            conv.index_copy_(0, slots, torch.where(live, window[:, :, 1:], old_history))
            recurrent.index_copy_(0, slots, torch.where(live.unsqueeze(-1), new_state, old_state))
        return core.to(raw.dtype)

    def _run_requests(self, raw, beta, decay_g, conv_weight, state, requests):
        spec = self.spec
        core = raw.new_empty((len(raw), spec.num_value_heads, spec.value_head_dim))
        chunks = [req[:4] for req in requests if req[3] > 1 and req[4] is None]
        args = (raw, beta, decay_g, conv_weight, state.conv_state, state.recurrent_state)
        if len(chunks) >= 2 and not self._prefill_batch_skewed([req[3] for req in chunks]):
            self._prefill_chunked_batched(*args, chunks, core, raw.dtype)
        else:
            for chunk in chunks:
                self._prefill_chunked(*args, *chunk, core, raw.dtype)
        for request in requests:
            if request[3] > 1 and request[4] is not None:
                self._prefill_chunked(*args, *request[:4], core, raw.dtype, internal=request[4])
            elif request[3] <= 1:
                self._run_request(raw, beta, decay_g, conv_weight, state, core, request)
        return core

    def _fla_npu_recurrent(self, query, key, value, beta, g, s0, query_scale, out_dtype):
        """Pad a single request to whole chunks with neutral decay and zero updates."""
        BT = 64
        T = key.shape[0]
        NT = (T + BT - 1) // BT
        Tp = NT * BT
        if Tp != T:
            query = F.pad(query, (0, 0, 0, 0, 0, Tp - T))
            key = F.pad(key, (0, 0, 0, 0, 0, Tp - T))
            value = F.pad(value, (0, 0, 0, 0, 0, Tp - T))
            beta = F.pad(beta, (0, 0, 0, Tp - T))
            g = F.pad(g, (0, 0, 0, Tp - T))
        initial = s0.unsqueeze(0) if s0 is not None else None
        out, final = self._fla_npu_recurrent_b(query, key, value, beta, g, initial, query_scale, out_dtype)
        return out[:T], final[0]

    def _fla_npu_recurrent_b(self, query, key, value, beta, g, s0,
                             query_scale, out_dtype):
        """R-way varlen ``_fla_npu_recurrent``: one kernel call over R
        requests, mirroring ``_chunked_recurrent_b``'s contract.

        query/key: [R*Tp, H, K], value: [R*Tp, H, V] (request-major, each
        request padded to Tp with inert rows), beta/g: [R*Tp, H], s0:
        [R, H, V, K] fp32. Returns (core [R*Tp, H, V] out_dtype,
        final [R, H, V, K] fp32).
        """
        BT = 64
        RT, H, K = key.shape
        V = value.shape[-1]
        R = s0.shape[0] if s0 is not None else 1
        Tp = RT // R
        NT = Tp // BT
        q_bf = query.new_empty((1, H, RT, K), dtype=torch.bfloat16)
        k_bf = key.new_empty((1, H, RT, K), dtype=torch.bfloat16)
        v_bf = value.new_empty((1, H, RT, V), dtype=torch.bfloat16)
        q_bf.copy_(query.transpose(0, 1).unsqueeze(0))
        k_bf.copy_(key.transpose(0, 1).unsqueeze(0))
        v_bf.copy_(value.transpose(0, 1).unsqueeze(0))
        beta_bf = beta.to(torch.bfloat16).unsqueeze(0)
        s0_k = s0.transpose(-1, -2).contiguous() if s0 is not None else None
        ci = []
        cu = [0]
        for r in range(R):
            for c in range(NT):
                ci.extend((r, c))
            cu.append((r + 1) * Tp)
        res = _fla_chunk_fwd(q_bf, k_bf, v_bf, g.unsqueeze(0), beta_bf,
                             initial_state=s0_k, output_final_state=True,
                             chunk_size=BT, cu_seqlens=cu, chunk_indices=ci,
                             scale=query_scale, layout='BNSD', use_exp2=False,
                             state_v_first=False)
        o = res[0][0]                                              # [R*Tp,H,V] (BSHD out)
        final = res[1].transpose(-1, -2)                           # [R,H,V,K]
        return o.to(out_dtype), final

    def _chunked_recurrent(self, query, key, value, beta, g, s0, query_scale, out_dtype):
        if s0 is None:
            s0 = key.new_zeros((key.size(1), value.size(-1), key.size(-1)))
        core, final = self._chunked_recurrent_b(
            query[None], key[None], value[None], beta[None], g[None], s0.float().clone()[None], query_scale, out_dtype)
        return core[:len(query)], final[0]

    def _chunked_recurrent_b(self, query, key, value, beta, g, s0, query_scale,
                             out_dtype):
        """Fold requests into the matmul batch and iterate over 64-token chunks.

        Zero-padded updates leave state unchanged. The caller supplies a private FP32 state
        [requests, heads, value_dim, key_dim] which the recurrence updates in place.
        """
        BT = 64
        R, T, H, K = key.shape
        V = value.shape[-1]
        dev = key.device
        NT = (T + BT - 1) // BT
        Tp = NT * BT
        if Tp != T:
            pad_q = query.new_zeros((R, Tp, H, K))
            pad_q[:, :T] = query
            pad_k = key.new_zeros((R, Tp, H, K))
            pad_k[:, :T] = key
            pad_v = value.new_zeros((R, Tp, H, V))
            pad_v[:, :T] = value
            pad_b = beta.new_zeros((R, Tp, H))
            pad_b[:, :T] = beta
            pad_g = g.new_zeros((R, Tp, H))
            pad_g[:, :T] = g
        else:
            pad_q, pad_k, pad_v, pad_b, pad_g = query, key, value, beta, g

        q4 = pad_q.view(R, NT, BT, H, K).permute(1, 0, 3, 2, 4)   # [NT,R,H,BT,K]
        k4 = pad_k.view(R, NT, BT, H, K).permute(1, 0, 3, 2, 4)
        v4 = pad_v.view(R, NT, BT, H, V).permute(1, 0, 3, 2, 4)   # [NT,R,H,BT,V]
        b4 = pad_b.view(R, NT, BT, H).permute(1, 0, 3, 2)         # [NT,R,H,BT]
        G = pad_g.view(R, NT, BT, H).permute(1, 0, 3, 2).cumsum(-1)
        Gexp = G.exp()
        strict, incl = _chunk_masks(BT, dev)
        diff = G.unsqueeze(-1) - G.unsqueeze(-2)
        Gdiff_e = torch.where(incl, diff, torch.zeros_like(diff)).exp()
        Gdiff_e = Gdiff_e.masked_fill(~incl, 0.0)
        A = (k4 @ k4.transpose(-1, -2)) * Gdiff_e * b4.unsqueeze(-1)
        A = A.masked_fill(~strict, 0.0)
        Tinv = _unit_lower_inv(A)                                 # (I + A)^-1

        kb = k4 * (b4 * Gexp).unsqueeze(-1)
        w = Tinv @ kb                                             # [NT,R,H,BT,K]
        u = Tinv @ (v4 * b4.unsqueeze(-1))                        # [NT,R,H,BT,V]

        decay_last = G[..., -1:].exp()                            # [NT,R,H,1]
        decay_in = (G[..., -1:] - G).exp()                        # [NT,R,H,BT]

        s = s0                                                    # [R,H,V,K] fp32
        Ao = (q4 @ k4.transpose(-1, -2)) * Gdiff_e
        Ao = Ao.masked_fill(~incl, 0.0)
        WQ = torch.cat((w, q4 * Gexp.unsqueeze(-1)), dim=-2)      # [NT,R,H,2BT,K]
        o_chunks = [None] * NT
        for c in range(NT):
            st = s.transpose(-1, -2)                              # [R,H,K,V]
            tmp = WQ[c] @ st                                      # [R,H,2BT,V]
            vn = u[c] - tmp[:, :, :BT]                            # [R,H,BT,V]
            o_c = torch.baddbmm(tmp[:, :, BT:].reshape(R * H, BT, V),
                                Ao[c].reshape(R * H, BT, BT),
                                vn.reshape(R * H, BT, V)).view(R, H, BT, V)
            o_chunks[c] = o_c
            s.mul_(decay_last[c].view(R, H, 1, 1))
            s.add_((vn * decay_in[c].unsqueeze(-1)).transpose(-1, -2) @ k4[c])

        o = torch.stack(o_chunks, 0)                              # [NT,R,H,BT,V]
        o = o.permute(1, 0, 3, 2, 4).reshape(R * Tp, H, V) * query_scale
        return o.to(out_dtype), s

    @staticmethod
    def _prefill_batch_skewed(counts) -> bool:
        """True when padding requests to max(count) inflates work >2x.

        Compare against the per-request chunked path's own BT=64 rounding so
        short uniform or normal mixed chunked-prefill batches stay batched.
        """
        if not counts:
            return False
        tp = ((max(counts) + 63) // 64) * 64
        padded_sum = sum(((count + 63) // 64) * 64 for count in counts)
        return len(counts) * tp > 2 * padded_sum

    def _prefill_chunked_batched(self, raw, beta, decay_g, conv_weight,
                                 conv_state, recurrent_state, requests,
                                 core_rows, out_dtype):
        """Batch similar-length requests, padding each to the same multiple of 64."""
        spec = self.spec
        nk = spec.num_key_heads
        nv = spec.num_value_heads
        kd = spec.key_head_dim
        vd = spec.value_head_dim
        ratio = nv // nk
        key_width = self.key_width
        channels = raw.shape[-1]
        history_len = conv_state.size(-1)
        BT = 64
        dev = raw.device
        R = len(requests)

        counts = [rq[3] for rq in requests]
        Tp = (max(counts) + BT - 1) // BT * BT
        aligned = all(c == Tp for c in counts)
        contiguous_rows = (aligned
                           and all(requests[i][2] == i * Tp for i in range(R)))

        gather_rows = [r for r, (slot, start, _o, _c) in enumerate(requests)
                       if slot > 0 and start != 0]
        write_rows = [r for r, (slot, _s, _o, _c) in enumerate(requests)
                      if slot > 0]

        if contiguous_rows:
            rows = raw[:R * Tp].view(R, Tp, channels)
        else:
            rows = raw.new_zeros((R, Tp, channels))
            for r, (_slot, _start, offset, count) in enumerate(requests):
                rows[r, :count] = raw[offset:offset + count]
        hist = torch.zeros((R, history_len, channels), dtype=raw.dtype,
                           device=dev)
        if gather_rows:
            g_idx = torch.tensor(gather_rows, dtype=torch.long, device=dev)
            g_slot = torch.tensor([requests[r][0] for r in gather_rows],
                                  dtype=torch.long, device=dev)
            hist[g_idx] = conv_state[g_slot].transpose(1, 2)
        ext = torch.cat((hist, rows), dim=1)                      # [R,3+Tp,C]
        acc = (ext[:, :Tp].float() * conv_weight[:, 0]
               + ext[:, 1:Tp + 1].float() * conv_weight[:, 1]
               + ext[:, 2:Tp + 2].float() * conv_weight[:, 2]
               + rows.float() * conv_weight[:, 3])
        convolved = (acc * torch.sigmoid(acc)).to(out_dtype)
        if aligned:
            new_hist = ext[:, Tp:Tp + history_len].transpose(1, 2).contiguous()
        else:
            new_hist = torch.empty((R, channels, history_len),
                                   dtype=raw.dtype, device=dev)
            for r, (_slot, _start, _offset, count) in enumerate(requests):
                new_hist[r] = ext[r, count:count + history_len].transpose(0, 1)

        qk = convolved[:, :, :2 * key_width].reshape(R * Tp, 2 * nk, kd)
        qk = _unit_l2(qk)
        query, key = qk.split(nk, dim=1)
        query = query.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            R * Tp, nv, kd)
        key = key.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            R * Tp, nv, kd)
        value = convolved[:, :, 2 * key_width:].reshape(R * Tp, nv, vd)
        use_fla = _fla_npu_supported(query, key, value, out_dtype)
        if not use_fla:
            query = query.float()
            key = key.float()
            value = value.float()

        if contiguous_rows:
            beta_b = beta[:R * Tp].view(R, Tp, nv)
            g_b = decay_g[:R * Tp].view(R, Tp, nv)
        else:
            beta_b = beta.new_zeros((R, Tp, nv))
            g_b = decay_g.new_zeros((R, Tp, nv))
            for r, (_slot, _start, offset, count) in enumerate(requests):
                beta_b[r, :count] = beta[offset:offset + count]
                g_b[r, :count] = decay_g[offset:offset + count]

        s0 = torch.zeros((R, nv, vd, kd), dtype=torch.float32, device=dev)
        if gather_rows:
            s0[g_idx] = recurrent_state[g_slot].float()

        if use_fla:
            core, final = self._fla_npu_recurrent_b(
                query, key, value, beta_b.view(R * Tp, nv),
                g_b.view(R * Tp, nv), s0, spec.key_head_dim ** -0.5,
                out_dtype)
        else:
            core, final = self._chunked_recurrent_b(
                query.view(R, Tp, nv, kd), key.view(R, Tp, nv, kd),
                value.view(R, Tp, nv, vd), beta_b, g_b, s0,
                spec.key_head_dim ** -0.5, out_dtype)

        for r, (_slot, _start, offset, count) in enumerate(requests):
            core_rows[offset:offset + count] = core[r * Tp:r * Tp + count]
        if write_rows:
            for r in write_rows:
                slot = requests[r][0]
                conv_state[slot].copy_(new_hist[r])
                recurrent_state[slot].copy_(
                    final[r].to(recurrent_state.dtype))

    def _prefill_chunked(self, raw, beta, decay_g, conv_weight, conv_state,
                         recurrent_state, slot, start, offset, count,
                         core_rows, out_dtype, internal=None):
        """Preserve left-to-right FP32 convolution order before the chunked recurrence."""
        spec = self.spec
        nk = spec.num_key_heads
        nv = spec.num_value_heads
        kd = spec.key_head_dim
        vd = spec.value_head_dim
        ratio = nv // nk
        key_width = self.key_width
        channels = raw.shape[-1]
        history_len = conv_state.size(-1)

        init_hist = conv_state[slot] if (slot > 0 and start != 0) else None
        s0 = recurrent_state[slot].float() if init_hist is not None else None

        rows = raw[offset:offset + count]
        ext_f = raw.new_empty((count + history_len, channels),
                              dtype=torch.float32)
        ext_f[:history_len] = init_hist.transpose(0, 1) if init_hist is not None else 0
        ext_f[history_len:] = rows
        acc = (ext_f[:count] * conv_weight[:, 0]
               + ext_f[1:count + 1] * conv_weight[:, 1]
               + ext_f[2:count + 2] * conv_weight[:, 2]
               + ext_f[history_len:history_len + count]
               * conv_weight[:, 3])
        convolved = (acc * torch.sigmoid(acc)).to(out_dtype)
        new_hist = ext_f[count:count + history_len].transpose(0, 1).contiguous()

        qk = convolved[:, :2 * key_width].reshape(count, 2 * nk, kd)
        qk = _unit_l2(qk)
        query, key = qk.split(nk, dim=1)
        query = query.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            count, nv, kd)
        key = key.unsqueeze(2).expand(-1, -1, ratio, -1).reshape(
            count, nv, kd)
        value = convolved[:, 2 * key_width:].reshape(count, nv, vd)
        use_fla = _fla_npu_supported(query, key, value, out_dtype)
        if not use_fla:
            query = query.float()
            key = key.float()
            value = value.float()

        rec_fn = self._fla_npu_recurrent if use_fla else self._chunked_recurrent
        scale = spec.key_head_dim ** -0.5
        if internal is not None and 0 < internal[1] < count:
            dest, end = internal
            core_pre, s_mid = rec_fn(
                query[:end], key[:end], value[:end],
                beta[offset:offset + end], decay_g[offset:offset + end],
                s0, scale, out_dtype)
            s_mid = s_mid.float()
            if dest > 0:
                recurrent_state[dest].copy_(s_mid.to(recurrent_state.dtype))
            core_suf, final = rec_fn(
                query[end:], key[end:], value[end:],
                beta[offset + end:offset + count], decay_g[offset + end:offset + count],
                s_mid, scale, out_dtype)
            core_rows[offset:offset + end] = core_pre
            core_rows[offset + end:offset + count] = core_suf
        else:
            core, final = rec_fn(
                query, key, value, beta[offset:offset + count],
                decay_g[offset:offset + count], s0, scale, out_dtype)
            core_rows[offset:offset + count] = core
            if internal is not None and internal[1] == count and internal[0] > 0:
                recurrent_state[internal[0]].copy_(final.to(recurrent_state.dtype))
        if slot > 0:
            conv_state[slot].copy_(new_hist)
            recurrent_state[slot].copy_(final.to(recurrent_state.dtype))
