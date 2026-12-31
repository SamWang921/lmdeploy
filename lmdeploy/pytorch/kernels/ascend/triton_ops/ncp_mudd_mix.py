# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton kernel for the NCP MUDD probability-weighted source mix.

Replaces the eager loop in ``backends/default/mudd.py``::

    mix = zeros((T, R, D), fp32)
    for i in range(num_sources):
        mix = mix + normed[i].unsqueeze(1) * probs[:, :, i].unsqueeze(-1)

which launches 2*num_sources elementwise kernels over the [T, R, D] fp32
``mix`` (64 MB per pass at T=1024, R=4, D=4096) plus a zeros init, with one
kernel per source regardless of size.  The fused kernel does the identical
fp32 arithmetic (mul then add, sequential source order) in one kernel and
writes each output element exactly once (no zeros init needed).

Bit-exactness: per element the eager chain computes
``acc = acc + probs[t,r,i] * normed_i[t,d]`` with fp32 mul and fp32 add in
source order; the kernel performs the same two fp32 ops in the same order.
Verified at op level by the ut script (see results dir).

Graph capture safe: no host sync, grid depends on shapes only.
"""
import torch
import triton
import triton.language as tl

MAX_SOURCES = tl.constexpr(8)


@triton.jit(do_not_specialize=['T', 'R', 'S', 'width'])
def mudd_mix_kernel(
    probs_ptr,
    out_ptr,
    n0_ptr,
    n1_ptr,
    n2_ptr,
    n3_ptr,
    n4_ptr,
    n5_ptr,
    n6_ptr,
    n7_ptr,
    T,
    R,
    S,
    width,
    BLOCK_D: tl.constexpr,
):
    """out[t, r, :] = sum_{s<S} probs[t, r, s] * normed_s[t, :]  (fp32)."""
    pid_d = tl.program_id(0)
    pid_t = tl.program_id(1)
    pid_r = tl.program_id(2)
    t = pid_t
    d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    dmask = d < width
    acc = tl.zeros((BLOCK_D, ), dtype=tl.float32)
    for s in tl.static_range(MAX_SOURCES):
        if s < S:
            if s == 0:
                ptr = n0_ptr
            elif s == 1:
                ptr = n1_ptr
            elif s == 2:
                ptr = n2_ptr
            elif s == 3:
                ptr = n3_ptr
            elif s == 4:
                ptr = n4_ptr
            elif s == 5:
                ptr = n5_ptr
            elif s == 6:
                ptr = n6_ptr
            else:
                ptr = n7_ptr
            p = tl.load(probs_ptr + t * R * S + pid_r * S + s)
            v = tl.load(ptr + t * width + d, mask=dmask, other=0.0)
            acc += p.to(tl.float32) * v.to(tl.float32)
    tl.store(out_ptr + (t * R + pid_r) * width + d, acc, mask=dmask)


def fused_mudd_mix(normed: list[torch.Tensor], probs: torch.Tensor) -> torch.Tensor:
    """mix[T, R, D] fp32 from normed sources ([T, D] fp32 each) and
    probs ([T, R, S] fp32).  Sequential source order, bit-exact vs eager."""
    T, R, S = probs.shape
    width = normed[0].shape[-1]
    out = torch.empty((T, R, width), dtype=torch.float32, device=probs.device)
    block_d = 1024 if width >= 1024 else triton.next_power_of_2(max(width, 1))
    ptrs = []
    for s in range(MAX_SOURCES):
        ptrs.append(normed[s] if s < S else probs)  # dummy pointer, never loaded
    grid = (triton.cdiv(width, block_d), T, R)
    mudd_mix_kernel[grid](
        probs,
        out,
        *ptrs,
        T,
        R,
        S,
        width,
        BLOCK_D=block_d,
        num_warps=4,
    )
    return out


@triton.jit
def _mudd_accumulate(s0, s1, s2, s3, s4, s5, src_gain, probs, row, src_row, eps,
                     K: tl.constexpr, R: tl.constexpr, D: tl.constexpr):
    d = tl.arange(0, D)
    gain = tl.load(src_gain + d)
    a = tl.zeros((D,), tl.float32)
    b = tl.zeros((D,), tl.float32)
    c = tl.zeros((D,), tl.float32)
    e = tl.zeros((D,), tl.float32)
    base = src_row * D + d
    p_row = row * R * K

    x = tl.load(s0 + base).to(tl.float32)
    n = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps) * gain
    a = a + n * tl.load(probs + p_row + 0)
    if R == 4:
        b = b + n * tl.load(probs + p_row + K + 0)
        c = c + n * tl.load(probs + p_row + 2 * K + 0)
        e = e + n * tl.load(probs + p_row + 3 * K + 0)

    x = tl.load(s1 + base).to(tl.float32)
    n = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps) * gain
    a = a + n * tl.load(probs + p_row + 1)
    if R == 4:
        b = b + n * tl.load(probs + p_row + K + 1)
        c = c + n * tl.load(probs + p_row + 2 * K + 1)
        e = e + n * tl.load(probs + p_row + 3 * K + 1)

    if K > 2:
        x = tl.load(s2 + base).to(tl.float32)
        n = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps) * gain
        a = a + n * tl.load(probs + p_row + 2)
        if R == 4:
            b = b + n * tl.load(probs + p_row + K + 2)
            c = c + n * tl.load(probs + p_row + 2 * K + 2)
            e = e + n * tl.load(probs + p_row + 3 * K + 2)

    if K > 3:
        x = tl.load(s3 + base).to(tl.float32)
        n = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps) * gain
        a = a + n * tl.load(probs + p_row + 3)
        if R == 4:
            b = b + n * tl.load(probs + p_row + K + 3)
            c = c + n * tl.load(probs + p_row + 2 * K + 3)
            e = e + n * tl.load(probs + p_row + 3 * K + 3)

    if K > 4:
        x = tl.load(s4 + base).to(tl.float32)
        n = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps) * gain
        a = a + n * tl.load(probs + p_row + 4)
        if R == 4:
            b = b + n * tl.load(probs + p_row + K + 4)
            c = c + n * tl.load(probs + p_row + 2 * K + 4)
            e = e + n * tl.load(probs + p_row + 3 * K + 4)

    if K > 5:
        x = tl.load(s5 + base).to(tl.float32)
        n = x * tl.rsqrt(tl.sum(x * x, 0) / D + eps) * gain
        a = a + n * tl.load(probs + p_row + 5)
        if R == 4:
            b = b + n * tl.load(probs + p_row + K + 5)
            c = c + n * tl.load(probs + p_row + 2 * K + 5)
            e = e + n * tl.load(probs + p_row + 3 * K + 5)

    return a, b, c, e, x


@triton.jit
def _self_mudd_fused_kernel(s0, s1, s2, s3, s4, s5, src_gain, probs, post, out, rows, eps,
                            K: tl.constexpr, R: tl.constexpr, D: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    m0, m1, m2, m3, x = _mudd_accumulate(s0, s1, s2, s3, s4, s5, src_gain, probs, t, t, eps, K, R, D)
    inv0 = tl.rsqrt(tl.sum(m0 * m0, 0) / D + eps)
    # Only the numerator is rounded for four-source self routing.
    mp0 = m0.to(tl.bfloat16).to(tl.float32) if K == 4 else m0
    tl.store(out + t * D + d, (x + (mp0 * inv0) * tl.load(post + d)).to(tl.bfloat16))
    if R == 4:
        inv1 = tl.rsqrt(tl.sum(m1 * m1, 0) / D + eps)
        mp1 = m1.to(tl.bfloat16).to(tl.float32) if K == 4 else m1
        tl.store(out + (rows + t) * D + d, (x + (mp1 * inv1) * tl.load(post + D + d)).to(tl.bfloat16))
        inv2 = tl.rsqrt(tl.sum(m2 * m2, 0) / D + eps)
        mp2 = m2.to(tl.bfloat16).to(tl.float32) if K == 4 else m2
        tl.store(out + (2 * rows + t) * D + d, (x + (mp2 * inv2) * tl.load(post + 2 * D + d)).to(tl.bfloat16))
        inv3 = tl.rsqrt(tl.sum(m3 * m3, 0) / D + eps)
        mp3 = m3.to(tl.bfloat16).to(tl.float32) if K == 4 else m3
        tl.store(out + (3 * rows + t) * D + d, (x + (mp3 * inv3) * tl.load(post + 3 * D + d)).to(tl.bfloat16))


@triton.jit
def _cross_mudd_fused_kernel(s0, s1, s2, s3, s4, s5, src_gain, probs, post, gate, src_rows,
                             b0, b1, b2, b3, out, rows, eps,
                             K: tl.constexpr, D: tl.constexpr, HAS_SRC_ROWS: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    src = tl.load(src_rows + t).to(tl.int64) if HAS_SRC_ROWS else t
    m0, m1, m2, m3, _ = _mudd_accumulate(s0, s1, s2, s3, s4, s5, src_gain, probs, t, src, eps, K, 4, D)
    off = t * D + d
    inv0 = tl.rsqrt(tl.sum(m0 * m0, 0) / D + eps)
    y0 = tl.load(b0 + off).to(tl.float32) + tl.load(gate + 0) * ((m0 * inv0) * tl.load(post + d))
    tl.store(out + off, y0.to(tl.bfloat16))
    inv1 = tl.rsqrt(tl.sum(m1 * m1, 0) / D + eps)
    y1 = tl.load(b1 + off).to(tl.float32) + tl.load(gate + 1) * ((m1 * inv1) * tl.load(post + D + d))
    tl.store(out + (rows + t) * D + d, y1.to(tl.bfloat16))
    inv2 = tl.rsqrt(tl.sum(m2 * m2, 0) / D + eps)
    y2 = tl.load(b2 + off).to(tl.float32) + tl.load(gate + 2) * ((m2 * inv2) * tl.load(post + 2 * D + d))
    tl.store(out + (2 * rows + t) * D + d, y2.to(tl.bfloat16))
    inv3 = tl.rsqrt(tl.sum(m3 * m3, 0) / D + eps)
    y3 = tl.load(b3 + off).to(tl.float32) + tl.load(gate + 3) * ((m3 * inv3) * tl.load(post + 3 * D + d))
    tl.store(out + (3 * rows + t) * D + d, y3.to(tl.bfloat16))


def _source_args(sources, width):
    args = [s.reshape(-1, width).contiguous() for s in sources]
    return args + [args[-1]] * (6 - len(args))


def fused_self_mudd(sources, probs, src_gain, post_gain, eps):
    rows, roles, count = probs.shape
    current = sources[-1]
    width = current.size(-1)
    out = current.new_empty((roles, rows, width))
    _self_mudd_fused_kernel[(rows,)](
        *_source_args(sources, width), src_gain.contiguous(), probs.contiguous(), post_gain.contiguous(),
        out, rows, eps, count, roles, width)
    streams = tuple(x.view_as(current) for x in out.unbind())
    return streams * 4 if roles == 1 else streams


def fused_cross_mudd(sources, probs, src_gain, post_gain, gate, streams, eps, source_rows=None):
    rows, _, count = probs.shape
    width = streams[0].size(-1)
    bases = [s.reshape(-1, width).contiguous() for s in streams]
    out = streams[0].new_empty((4, rows, width))
    _cross_mudd_fused_kernel[(rows,)](
        *_source_args(sources, width), src_gain.contiguous(), probs.contiguous(), post_gain.contiguous(),
        gate.contiguous(), source_rows.contiguous() if source_rows is not None else probs, *bases,
        out, rows, eps, count, width, source_rows is not None)
    return tuple(x.view_as(s) for x, s in zip(out.unbind(), streams))


@triton.jit
def _inverse_rms_kernel(x_ptr, out_ptr, eps, D: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    x = tl.load(x_ptr + r * D + d).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 0) / D + eps)
    tl.store(out_ptr + r, inv.to(tl.bfloat16))


@triton.jit
def _cross_router_norm_kernel(x_ptr, inv_ptr, gain_ptr, out_ptr, D: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    off = r * D + d
    x = tl.load(x_ptr + off).to(tl.float32)
    inv = tl.load(inv_ptr + r).to(tl.float32)
    g = tl.load(gain_ptr + d).to(tl.float32)
    tl.store(out_ptr + off, ((x * inv) * g).to(tl.bfloat16))


@triton.jit
def _mudd_router_tail_kernel(hidden_ptr, w2_ptr, static_ptr, probs_ptr,
                             R: tl.constexpr, K: tl.constexpr, W: tl.constexpr,
                             ROUND_PROB_BF16: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 32)
    mask_w = col < W
    h = tl.load(hidden_ptr + r * W + col, mask=mask_w, other=0.0).to(tl.float32)
    act = ((h * 0.5) * (tl.math.erf(h * 0.7071067811865476) + 1.0)).to(tl.bfloat16).to(tl.float32)
    kk = tl.arange(0, 8)
    mask_k = kk < K
    for role in tl.static_range(R):
        w_row = role * K + kk
        w2 = tl.load(w2_ptr + w_row[:, None] * W + col[None, :],
                     mask=mask_k[:, None] & mask_w[None, :], other=0.0).to(tl.float32)
        sc = tl.sum(w2 * act[None, :], axis=1).to(tl.bfloat16).to(tl.float32)
        st = tl.load(static_ptr + role * K + kk, mask=mask_k, other=0.0).to(tl.float32)
        lg = tl.where(mask_k, sc + st, -float('inf'))
        pk = tl.max(lg, 0)
        ex = tl.where(mask_k, tl.exp(lg - pk), 0.0)
        pr = ex / tl.sum(ex, 0)
        if ROUND_PROB_BF16:
            pr = pr.to(tl.bfloat16).to(tl.float32)
        tl.store(probs_ptr + (r * R + role) * K + kk, pr, mask=mask_k)


def fused_inverse_rms(rows: torch.Tensor, eps: float) -> torch.Tensor:
    width = rows.size(-1)
    n = rows.numel() // width
    out = rows.new_empty((n, 1))
    if n > 0:
        _inverse_rms_kernel[(n,)](rows.reshape(n, width).contiguous(), out, eps, width)
    return out.view(*rows.shape[:-1], 1)


def fused_cross_router_norm(x: torch.Tensor, reciprocal: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    rows, width = x.shape
    out = torch.empty_like(x)
    if rows > 0:
        _cross_router_norm_kernel[(rows,)](x.contiguous(), reciprocal.reshape(rows).contiguous(),
                                           gain.contiguous(), out, width)
    return out


def fused_mudd_router_tail(hidden: torch.Tensor, w2: torch.Tensor, static: torch.Tensor,
                           roles: int, sources: int, round_prob_bf16: bool = False) -> torch.Tensor:
    rows, width = hidden.shape
    probs = torch.empty((rows, roles, sources), dtype=torch.float32, device=hidden.device)
    if rows > 0:
        _mudd_router_tail_kernel[(rows,)](
            hidden.contiguous(), w2.contiguous(), static.contiguous(), probs,
            roles, sources, width, round_prob_bf16)
    return probs
