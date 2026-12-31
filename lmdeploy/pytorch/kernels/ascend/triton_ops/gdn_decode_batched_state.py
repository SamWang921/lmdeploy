# Copyright (c) OpenMMLab. All rights reserved.
"""Fused GDN decode with one program per request and key head.

Each program reads the packed convolution history, computes Q/K once and streams the replicated
value heads through the recurrent update. Slot zero is reserved for padding.
"""
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['row_stride', 'conv_stride', 'query_scale', 'eps'])
def gdn_decode_batched_state_kernel(
    state_ptr,    # [slots, H, V, K] bf16 recurrent state bank (in-place)
    conv_ptr,     # [slots, C, 3] bf16 conv history bank (in-place)
    idx_ptr,      # [R] slot ids (0 = dummy row)
    raw_ptr,      # [R, C] bf16 projected qkv input
    wt_ptr,       # [4, C] fp32 conv weight, PRE-TRANSPOSED
    g_ptr,        # [R, H] fp32 decay gate (exp)
    beta_ptr,     # [R, H] fp32 beta
    core_ptr,     # [R, H, V] bf16 out
    row_stride,
    conv_stride,
    query_scale,
    eps,
    H: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    NK: tl.constexpr,
    RATIO: tl.constexpr,
    C: tl.constexpr,
    BV: tl.constexpr,
):
    r = tl.program_id(0)
    qh = tl.program_id(1)
    r64 = r.to(tl.int64)
    slot = tl.maximum(tl.load(idx_ptr + r), 0)
    slot64 = slot.to(tl.int64)
    valid = slot != 0
    ar_k = tl.arange(0, K)
    ar_bv = tl.arange(0, BV)
    BLK: tl.constexpr = 4 * K  # K == V; dense channel*3 block padded to pow2
    ar_bl = tl.arange(0, BLK)
    ch_all = ar_bl // 3
    tp_all = ar_bl % 3
    ch_safe = tl.minimum(ch_all, K - 1)
    dense_mask_k = (ar_bl < 3 * K) & valid
    raw_row = raw_ptr + r64 * C
    hb = conv_ptr + slot64 * conv_stride

    q_off = qh * K + ar_k
    k_off = (NK + qh) * K + ar_k
    idx0 = ar_k * 3

    # ---- q head: dense history load -> gather taps -> conv -> silu(bf16) ----
    qflat = tl.load(hb + qh * (3 * K) + ar_bl, mask=dense_mask_k, other=0.0)
    q0 = tl.gather(qflat, idx0, axis=0).to(tl.float32)
    q1b = tl.gather(qflat, idx0 + 1, axis=0)
    q2b = tl.gather(qflat, idx0 + 2, axis=0)
    q1 = q1b.to(tl.float32)
    q2 = q2b.to(tl.float32)
    rq = tl.load(raw_row + q_off).to(tl.float32)
    accq = (q0 * tl.load(wt_ptr + q_off) + q1 * tl.load(wt_ptr + C + q_off)) \
        + (q2 * tl.load(wt_ptr + 2 * C + q_off) + rq * tl.load(wt_ptr + 3 * C + q_off))
    cq = (accq * tl.sigmoid(accq)).to(tl.bfloat16).to(tl.float32)
    qo = (cq * tl.rsqrt(tl.sum(cq * cq, axis=0) + eps)).to(tl.bfloat16)
    qf = qo.to(tl.float32)

    # ---- k head: dense history load -> gather taps -> conv -> silu(bf16) ----
    kbase = (NK + qh) * (3 * K)
    kflat = tl.load(hb + kbase + ar_bl, mask=dense_mask_k, other=0.0)
    k0 = tl.gather(kflat, idx0, axis=0).to(tl.float32)
    k1b = tl.gather(kflat, idx0 + 1, axis=0)
    k2b = tl.gather(kflat, idx0 + 2, axis=0)
    k1 = k1b.to(tl.float32)
    k2 = k2b.to(tl.float32)
    rk = tl.load(raw_row + k_off).to(tl.float32)
    acck = (k0 * tl.load(wt_ptr + k_off) + k1 * tl.load(wt_ptr + C + k_off)) \
        + (k2 * tl.load(wt_ptr + 2 * C + k_off) + rk * tl.load(wt_ptr + 3 * C + k_off))
    ck = (acck * tl.sigmoid(acck)).to(tl.bfloat16).to(tl.float32)
    ko = (ck * tl.rsqrt(tl.sum(ck * ck, axis=0) + eps)).to(tl.bfloat16)
    kf = ko.to(tl.float32)

    # ---- q/k shifted-history write-back (dense re-interleaved store) ----
    if valid:
        rqb = tl.load(raw_row + q_off)
        rkb = tl.load(raw_row + k_off)
        q1h = tl.gather(q1b, ch_safe, axis=0)
        q2h = tl.gather(q2b, ch_safe, axis=0)
        rqh = tl.gather(rqb, ch_safe, axis=0)
        qout = tl.where(tp_all == 0, q1h, tl.where(tp_all == 1, q2h, rqh))
        tl.store(hb + qh * (3 * K) + ar_bl, qout, mask=ar_bl < 3 * K)
        k1h = tl.gather(k1b, ch_safe, axis=0)
        k2h = tl.gather(k2b, ch_safe, axis=0)
        rkh = tl.gather(rkb, ch_safe, axis=0)
        kout = tl.where(tp_all == 0, k1h, tl.where(tp_all == 1, k2h, rkh))
        tl.store(hb + kbase + ar_bl, kout, mask=ar_bl < 3 * K)

    if slot == 0:
        # Dummy row: zero recurrent state -> delta = value * beta,
        # recurrent_new = key * delta, core = sum(recurrent_new * query) *
        # scale (baseline garbage core); the state banks are never written.
        for rep in tl.static_range(RATIO):
            h = qh * RATIO + rep
            head_base = r64 * H + h
            beta = tl.load(beta_ptr + head_base).to(tl.float32)
            v_ch = (2 * NK + h) * V
            vflat = tl.load(hb + v_ch * 3 + ar_bl, mask=dense_mask_k,
                            other=0.0)
            vh0 = tl.gather(vflat, idx0, axis=0).to(tl.float32)
            vh1 = tl.gather(vflat, idx0 + 1, axis=0).to(tl.float32)
            vh2 = tl.gather(vflat, idx0 + 2, axis=0).to(tl.float32)
            rv = tl.load(raw_row + v_ch + ar_k).to(tl.float32)
            accv = (vh0 * tl.load(wt_ptr + v_ch + ar_k) + vh1 * tl.load(wt_ptr + C + v_ch + ar_k)) \
                + (vh2 * tl.load(wt_ptr + 2 * C + v_ch + ar_k) + rv * tl.load(wt_ptr + 3 * C + v_ch + ar_k))
            vo = (accv * tl.sigmoid(accv)).to(tl.bfloat16).to(tl.float32)
            delta = vo * beta
            rn = kf[None, :] * delta[:, None]
            core = tl.sum(rn * qf[None, :], axis=1) * query_scale
            tl.store(core_ptr + head_base * V + ar_k, core.to(tl.bfloat16))
    else:
        for rep in tl.static_range(RATIO):
            h = qh * RATIO + rep
            head_base = r64 * H + h
            g = tl.load(g_ptr + head_base).to(tl.float32)
            beta = tl.load(beta_ptr + head_base).to(tl.float32)
            core_base = core_ptr + head_base * V
            v_ch = (2 * NK + h) * V
            state_base = state_ptr + slot64 * row_stride + h * V * K
            # dense value history block (stays in registers for all tiles)
            vflat = tl.load(hb + v_ch * 3 + ar_bl, mask=ar_bl < 3 * V,
                            other=0.0)
            # shifted value history write-back (dense re-interleaved store)
            v1b = tl.gather(vflat, idx0 + 1, axis=0)
            v2b = tl.gather(vflat, idx0 + 2, axis=0)
            rvb = tl.load(raw_row + v_ch + ar_k)
            v1h = tl.gather(v1b, ch_safe, axis=0)
            v2h = tl.gather(v2b, ch_safe, axis=0)
            rvh = tl.gather(rvb, ch_safe, axis=0)
            vout = tl.where(tp_all == 0, v1h, tl.where(tp_all == 1, v2h, rvh))
            tl.store(hb + v_ch * 3 + ar_bl, vout, mask=ar_bl < 3 * V)
            for v0 in range(0, V, BV):
                v_idx = v0 + ar_bv
                v_off = v_ch + v_idx
                # gather taps for this V tile from the dense block
                vh0 = tl.gather(vflat, v_idx * 3, axis=0).to(tl.float32)
                vh1 = tl.gather(vflat, v_idx * 3 + 1, axis=0).to(tl.float32)
                vh2 = tl.gather(vflat, v_idx * 3 + 2, axis=0).to(tl.float32)
                rv = tl.load(raw_row + v_off).to(tl.float32)
                accv = (vh0 * tl.load(wt_ptr + v_off) + vh1 * tl.load(wt_ptr + C + v_off)) \
                    + (vh2 * tl.load(wt_ptr + 2 * C + v_off) + rv * tl.load(wt_ptr + 3 * C + v_off))
                vo = (accv * tl.sigmoid(accv)).to(tl.bfloat16).to(tl.float32)
                # single-pass recurrent tile: [BV, K] state loaded once
                rec = tl.load(
                    state_base + v_idx[:, None] * K + ar_k[None, :]
                ).to(tl.float32)
                decayed = rec * g
                prediction = tl.sum(decayed * kf[None, :], axis=1)
                delta = (vo - prediction) * beta
                rn = decayed + kf[None, :] * delta[:, None]
                tl.store(state_base + v_idx[:, None] * K + ar_k[None, :],
                         rn.to(state_ptr.dtype.element_ty))
                core = tl.sum(rn * qf[None, :], axis=1) * query_scale
                tl.store(core_base + v_idx, core.to(tl.bfloat16))


def gdn_decode_batched_state_update(recurrent_state: torch.Tensor,
                                    conv_state: torch.Tensor,
                                    idx: torch.Tensor,
                                    raw: torch.Tensor,
                                    conv_weight_t_f32: torch.Tensor,
                                    g_t: torch.Tensor,
                                    beta_t: torch.Tensor,
                                    core_rows: torch.Tensor,
                                    query_scale: float,
                                    eps: float,
                                    nk: int, nv: int, kd: int, vd: int,
                                    bv: int = 128, num_warps: int = 4) -> None:
    """Fused decode layer state update (conv front-end + recurrent update).

    ``recurrent_state``: [slots, NV, VD, KD] bf16 or fp32 contiguous, updated in place
    for rows whose slot id != 0. ``conv_state``: [slots, C, 3] bf16 contiguous,
    updated in place (shifted history) for slot id != 0. ``idx``: [R] slot ids.
    ``raw``: [R, C] bf16 projected qkv. ``conv_weight_t_f32``: [4, C] fp32
    pre-transposed conv weight. ``g_t``/``beta_t``: [R, NV] fp32. ``core_rows``:
    [R, NV, VD] bf16 output. ``kd`` must equal ``vd`` and conv history length
    exactly 3 (NCP kernel size 4).
    """
    rows = idx.shape[0]
    _, h, v, k = recurrent_state.shape
    if bv <= 0 or bv > v or v % bv != 0:
        bv = min(max(1, triton.next_power_of_2(v)), 128)
        while bv > 1 and v % bv != 0:
            bv //= 2
    channels = raw.shape[1]
    grid = (rows, nk)
    gdn_decode_batched_state_kernel[grid](
        recurrent_state, conv_state, idx, raw, conv_weight_t_f32,
        g_t, beta_t, core_rows,
        recurrent_state.stride(0), conv_state.stride(0),
        float(query_scale), float(eps),
        H=h, V=v, K=k, NK=nk, RATIO=nv // nk, C=channels, BV=bv,
        num_warps=num_warps)


@triton.jit
def _gdn_finish_norm_gate_kernel(core, z, gain, out, eps, n, z_stride, H: tl.constexpr, V: tl.constexpr,
                                 BLOCK_R: tl.constexpr):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    v = tl.arange(0, V)
    offsets = r[:, None] * V + v[None, :]
    mask = r[:, None] < n
    c = tl.load(core + offsets, mask=mask, other=0.).to(tl.float32)
    # z is a strided slice of the packed projection.
    z_base = (r // H) * z_stride + (r % H) * V
    gate = tl.load(z + z_base[:, None] + v[None, :], mask=mask, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(c * c, axis=1) / V + eps)
    g = tl.load(gain + v)
    norm = (c * inv[:, None] * g[None, :]).to(tl.bfloat16).to(tl.float32)
    tl.store(out + offsets, (norm * (gate * tl.sigmoid(gate))).to(tl.bfloat16), mask=mask)


def gdn_finish_norm_gate(core, z, gain, eps):
    tokens, heads, width = core.shape
    rows = tokens * heads
    tile = 32 if rows >= 1024 else 8
    out = torch.empty_like(core)
    _gdn_finish_norm_gate_kernel[(triton.cdiv(rows, tile),)](
        core, z, gain, out, eps, rows, z.stride(0), heads, width, tile)
    return out
