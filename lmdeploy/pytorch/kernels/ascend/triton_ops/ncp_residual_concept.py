# Copyright (c) OpenMMLab. All rights reserved.
"""Fused Triton kernels for NCP ResidualMLP norms/residuals and ConceptInjection."""
import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_streams_kernel(s0, s1, s2, gain, o0, o1, o2, eps, N: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    off = r * D + d
    g = tl.load(gain + d).to(tl.float32)
    x0 = tl.load(s0 + off).to(tl.float32)
    tl.store(o0 + off, (x0 * tl.rsqrt(tl.sum(x0 * x0, 0) / D + eps) * g).to(tl.bfloat16))
    if N >= 2:
        x1 = tl.load(s1 + off).to(tl.float32)
        tl.store(o1 + off, (x1 * tl.rsqrt(tl.sum(x1 * x1, 0) / D + eps) * g).to(tl.bfloat16))
    if N >= 3:
        x2 = tl.load(s2 + off).to(tl.float32)
        tl.store(o2 + off, (x2 * tl.rsqrt(tl.sum(x2 * x2, 0) / D + eps) * g).to(tl.bfloat16))


@triton.jit
def _residual_mlp_pre_kernel(att_ptr, res_ptr, att_scale_ptr, post_scale_ptr, comb_ptr, norm_ptr, eps,
                             D: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    off = r * D + d
    att = tl.load(att_ptr + off).to(tl.float32)
    res = tl.load(res_ptr + off).to(tl.float32)
    att_norm = att * tl.rsqrt(tl.sum(att * att, 0) / D + eps)
    comb = res + att_norm * tl.load(att_scale_ptr + d).to(tl.float32)
    tl.store(comb_ptr + off, comb)
    post_inv = tl.rsqrt(tl.sum(comb * comb, 0) / D + eps)
    norm = (comb * post_inv) * tl.load(post_scale_ptr + d).to(tl.float32)
    tl.store(norm_ptr + off, norm.to(tl.bfloat16))


@triton.jit
def _residual_mlp_post_kernel(proj_ptr, comb_ptr, mlp_scale_ptr, out_ptr, eps, D: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    off = r * D + d
    proj = tl.load(proj_ptr + off).to(tl.float32)
    comb = tl.load(comb_ptr + off)
    proj_inv = tl.rsqrt(tl.sum(proj * proj, 0) / D + eps)
    out = comb + (proj * proj_inv) * tl.load(mlp_scale_ptr + d).to(tl.float32)
    tl.store(out_ptr + off, out.to(tl.bfloat16))


@triton.jit
def _concept_inject_kernel(hidden_ptr, scale_ptr, diag_ptr, s0, s1, s2, s3, out_ptr, rows, eps,
                           N: tl.constexpr, D: tl.constexpr):
    r = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    off = r * D + d
    h = tl.load(hidden_ptr + off).to(tl.float32)
    inv = tl.rsqrt(tl.sum(h * h, 0) / D + eps)
    delta = ((h * inv * tl.load(scale_ptr + d).to(tl.float32)) * tl.load(diag_ptr + d).to(tl.float32)).to(tl.bfloat16)
    if N == 0:
        tl.store(out_ptr + off, delta)
        return
    df = delta.to(tl.float32)
    tl.store(out_ptr + off, (tl.load(s0 + off).to(tl.float32) + df).to(tl.bfloat16))
    if N == 4:
        tl.store(out_ptr + (rows + r) * D + d, (tl.load(s1 + off).to(tl.float32) + df).to(tl.bfloat16))
        tl.store(out_ptr + (2 * rows + r) * D + d, (tl.load(s2 + off).to(tl.float32) + df).to(tl.bfloat16))
        tl.store(out_ptr + (3 * rows + r) * D + d, (tl.load(s3 + off).to(tl.float32) + df).to(tl.bfloat16))


def can_fuse_width(x: torch.Tensor) -> bool:
    width = x.size(-1)
    return x.device.type == 'npu' and x.dtype == torch.bfloat16 and 0 < width <= 4096 and width & (width - 1) == 0


def fused_normalize_streams(streams: tuple[torch.Tensor, ...], gain: torch.Tensor, eps: float):
    count = len(streams)
    first = streams[0]
    width = first.size(-1)
    rows = first.numel() // width
    if rows == 0:
        return tuple(torch.empty_like(s) for s in streams)
    ins = [s.reshape(rows, width).contiguous() for s in streams]
    outs = [torch.empty_like(x) for x in ins]
    pad_in = ins + [ins[-1]] * (3 - count)
    pad_out = outs + [outs[-1]] * (3 - count)
    _rms_norm_streams_kernel[(rows,)](*pad_in, gain.contiguous(), *pad_out, eps, count, width)
    return tuple(o.view_as(s) for o, s in zip(outs, streams))


def fused_residual_mlp_pre(attention: torch.Tensor, residual: torch.Tensor,
                           att_scale: torch.Tensor, post_scale: torch.Tensor, eps: float):
    width = attention.size(-1)
    rows = attention.numel() // width
    att_2d = attention.reshape(rows, width).contiguous()
    res_2d = residual.reshape(rows, width).contiguous()
    combined = torch.empty((rows, width), dtype=torch.float32, device=attention.device)
    normalized = torch.empty_like(att_2d)
    _residual_mlp_pre_kernel[(rows,)](
        att_2d, res_2d, att_scale.contiguous(), post_scale.contiguous(), combined, normalized, eps, width)
    return combined, normalized.view_as(attention)


def fused_residual_mlp_post(projected: torch.Tensor, combined: torch.Tensor, mlp_scale: torch.Tensor, eps: float):
    width = projected.size(-1)
    rows = projected.numel() // width
    proj_2d = projected.reshape(rows, width).contiguous()
    out = torch.empty_like(proj_2d)
    _residual_mlp_post_kernel[(rows,)](proj_2d, combined, mlp_scale.contiguous(), out, eps, width)
    return out.view_as(projected)


def fused_concept_inject(hidden: torch.Tensor, scale: torch.Tensor, diag: torch.Tensor, eps: float = 1e-5,
                         streams: tuple[torch.Tensor, ...] | None = None):
    width = hidden.size(-1)
    rows = hidden.numel() // width
    h2d = hidden.reshape(rows, width).contiguous()
    if streams is None:
        out = torch.empty_like(h2d)
        _concept_inject_kernel[(rows,)](
            h2d, scale.contiguous(), diag.contiguous(), h2d, h2d, h2d, h2d, out, rows, eps, 0, width)
        return out.view_as(hidden)
    count = len(streams)
    ins = [s.reshape(rows, width).contiguous() for s in streams]
    pad = ins + [ins[-1]] * (4 - count)
    out = h2d.new_empty((count, rows, width))
    _concept_inject_kernel[(rows,)](
        h2d, scale.contiguous(), diag.contiguous(), *pad, out, rows, eps, count, width)
    return tuple(o.view_as(s) for o, s in zip(out.unbind(0), streams))
