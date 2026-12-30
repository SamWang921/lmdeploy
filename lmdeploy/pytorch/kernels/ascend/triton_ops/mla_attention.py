# Copyright (c) OpenMMLab. All rights reserved.
"""Paged compact MLA kernels for Ascend prefill and static or dynamic decode."""
import torch
import triton
import triton.language as tl


@triton.jit
def _mla_scores_kernel(
    qa_ptr, idx_ptr, pages_ptr, scales_ptr, tokend_ptr, out_ptr,
    stride_qa_r, stride_qa_h, stride_idx_r, stride_pg_s, stride_sc_s, stride_sc_h,
    stride_o_r, stride_o_h, kv_len,
    SCALE: tl.constexpr, RANK: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr, MASKED: tl.constexpr, CAUSAL: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_n = tl.program_id(2)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    if MASKED:
        end = tl.load(tokend_ptr + pid_r)
        # Skip paged gathers for lanes masked by tokend: their score is forced
        # to -1e30 below, so the loaded values are dead. Avoids issueing the
        # (often heavily repeated-slot) gather traffic for padded window lanes,
        # which dominates the concept-clock refresh-step MLA kernel time.
        active = in_win & (offs_n <= end)
    else:
        active = in_win
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
    offs_lat = tl.arange(0, RANK)
    rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    qa = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + offs_lat).to(tl.float32)
    acc_lat = tl.sum(qa[None, :] * rec_lat, axis=1)
    sc = tl.load(scales_ptr + slot * stride_sc_s + pid_h * stride_sc_h, mask=active, other=0.0)
    offs_pos = tl.arange(0, D - RANK)
    rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + RANK + offs_pos).to(tl.float32)
    acc_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
    score = (acc_lat * sc + acc_pos) * SCALE
    if MASKED:
        score = tl.where(active, score, -1e30)
    tl.store(out_ptr + pid_r * stride_o_r + pid_h * stride_o_h + offs_n, score, mask=in_win)


@triton.jit
def _mla_dyn_sk_partial_kernel(
    # Dynamic-length decode split-K phase 1. Unlike the static-window SK
    # kernel, the per-row sequence length is read from the device
    # ``kv_seqlens`` buffer inside the kernel and slots are computed from the
    # refreshed device block table on the fly. Grid is fixed by (rows, heads,
    # NUM_SPLITS), so an NPUGraph captured once replays for any sequence length
    # that fits the captured page-table width (vllm-ascend full-graph model).
    qa_ptr, blocks_ptr, pages_ptr, scales_ptr, kv_seqlens_ptr, part_ptr,
    stride_qa_r, stride_qa_h, stride_blocks_r,
    stride_pg_s, stride_sc_s, stride_sc_h,
    stride_part_r, stride_part_h, stride_part_b,
    SCALE: tl.constexpr, RANK: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr, PAGE_SIZE: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_s = tl.program_id(2)
    offs_lat = tl.arange(0, RANK)
    offs_pos = tl.arange(0, D - RANK)
    qa_lat = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + offs_lat).to(tl.float32)
    qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + pid_h * stride_qa_h + RANK + offs_pos).to(tl.float32)
    kv_len = tl.load(kv_seqlens_ptr + pid_r).to(tl.int32)
    total_blocks = (kv_len + BLOCK_N - 1) // BLOCK_N
    q = total_blocks // NUM_SPLITS
    r = total_blocks - q * NUM_SPLITS
    b_start = pid_s * q + tl.minimum(pid_s, r)
    b_end = b_start + q + tl.where(pid_s < r, 1, 0)
    m = -1.0e30
    l = 0.0
    acc = tl.zeros((RANK,), dtype=tl.float32)
    for blk in tl.range(b_start, b_end):
        offs_n = blk * BLOCK_N + tl.arange(0, BLOCK_N)
        active = offs_n < kv_len
        page_cols = offs_n // PAGE_SIZE
        in_page = offs_n - page_cols * PAGE_SIZE
        block_ids = tl.load(blocks_ptr + pid_r * stride_blocks_r + page_cols,
                            mask=active, other=0)
        slot = block_ids.to(tl.int64) * PAGE_SIZE + in_page.to(tl.int64)
        rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                          mask=active[:, None], other=0.0).to(tl.float32)
        s_lat = tl.sum(qa_lat[None, :] * rec_lat, axis=1)
        sc = tl.load(scales_ptr + slot * stride_sc_s + pid_h * stride_sc_h,
                     mask=active, other=0.0)
        rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos[None, :],
                          mask=active[:, None], other=0.0).to(tl.float32)
        s_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
        score = (s_lat * sc + s_pos) * SCALE
        score = tl.where(active, score, -1.0e30)
        m_b = tl.max(score, axis=0)
        p = tl.where(active, tl.exp(score - m_b), 0.0)
        l_b = tl.sum(p, axis=0)
        acc_b = tl.sum(p[:, None] * rec_lat, axis=0)
        m_new = tl.maximum(m, m_b)
        corr = tl.exp(m - m_new)
        corr_b = tl.exp(m_b - m_new)
        l = l * corr + l_b * corr_b
        acc = acc * corr + acc_b * corr_b
        m = m_new
    base = pid_r * stride_part_r + pid_h * stride_part_h + pid_s * stride_part_b
    tl.store(part_ptr + base + offs_lat, acc)
    tl.store(part_ptr + base + RANK, m)
    tl.store(part_ptr + base + RANK + 1, l)


@triton.jit
def _mla_sk_merge_kernel(
    # Phase A-SK phase 2 kernel, grid (rows, heads): online-merge of the
    # per-block partials (standard flash-attention rescale, one pass, no
    # second record gather). Fully-masked leading partials are absorbed
    # exactly (l=0, acc=0, corr=0); all-masked rows end with l == 0 and hit
    # the same guarded divide as the fused kernel -- the caller's live-row
    # where-mask zeroes padding rows, matching the eager total <= 0 branch.
    part_ptr, latent_ptr,
    stride_part_r, stride_part_h, stride_part_b,
    stride_o_r, stride_o_h,
    nblk,
    RANK: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_lat = tl.arange(0, RANK)
    base_rh = pid_r * stride_part_r + pid_h * stride_part_h
    m = float('-inf')
    l = 0.0
    acc = tl.zeros((RANK,), dtype=tl.float32)
    for b in tl.range(0, nblk):
        base = base_rh + b * stride_part_b
        m_b = tl.load(part_ptr + base + RANK)
        l_b = tl.load(part_ptr + base + RANK + 1)
        acc_b = tl.load(part_ptr + base + offs_lat)
        m_new = tl.maximum(m, m_b)
        corr = tl.exp(m - m_new)
        corr_b = tl.exp(m_b - m_new)
        l = l * corr + l_b * corr_b
        acc = acc * corr + acc_b * corr_b
        m = m_new
    acc = acc / tl.where(l > 0.0, l, 1.0)
    tl.store(latent_ptr + pid_r * stride_o_r + pid_h * stride_o_h + offs_lat,
             acc.to(tl.bfloat16))


@triton.jit
def _mla_latent_kernel(
    probs_ptr,        # [rows, heads, window] fp32 (softmax out; masked lanes exactly 0)
    idx_ptr,          # [rows, window] int64 flat slots
    pages_ptr,        # [nslots, D] bf16 records
    tokend_ptr,       # [rows] (or [rows//HEADS] if CAUSAL) int32 last attended pos
    out_ptr,          # [rows, heads, RANK] bf16 latent
    stride_p_r, stride_p_h,
    stride_idx_r,
    stride_pg_s,
    stride_o_r, stride_o_h,
    kv_len,
    RANK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    CAUSAL: tl.constexpr,
    HEADS: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    end = tl.load(tokend_ptr + pid_r)
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for n0 in tl.range(0, kv_len, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        in_win = offs_n < kv_len
        # Lanes past tokend have exactly-0 softmax prob (and are masked in the
        # scores kernel); skip their record gather — repeated-slot gathers on
        # padded lanes dominate the concept-clock refresh-step kernel time.
        active = in_win & (offs_n <= end)
        slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
        p = tl.load(probs_ptr + pid_r * stride_p_r + pid_h * stride_p_h + offs_n,
                    mask=active, other=0.0)
        rec = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_d[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(p[:, None] * rec, axis=0)
    tl.store(out_ptr + pid_r * stride_o_r + pid_h * stride_o_h + offs_d,
             acc.to(tl.bfloat16))


@triton.jit
def _mla_scores_headinner_kernel(
    # E3b head-inner reuse (direction c1_headinner_tiling_retune): grid
    # (rows, window/BLOCK_N) -- each program loads/converts the [BLOCK_N, D]
    # record tile ONCE and computes all HEADS dot products inside the program,
    # instead of HEADS programs each re-loading+converting the same record
    # tile (16x24x2048x576 bf16->fp32 converts/layer -> 16x2048x576).
    # Per-(row, head, block) fp32 math and reduction order are identical to
    # _mla_scores_kernel, so live-lane scores are bit-identical; masked lanes
    # are exactly -1e30 like the default kernel.
    qa_ptr, idx_ptr, pages_ptr, scales_ptr, tokend_ptr, out_ptr,
    stride_qa_r, stride_idx_r, stride_pg_s, stride_sc_s, stride_sc_h,
    stride_o_r, stride_o_h, kv_len,
    SCALE: tl.constexpr, RANK: tl.constexpr, HEADS: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_n = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    end = tl.load(tokend_ptr + pid_r)
    active = in_win & (offs_n <= end)
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
    offs_lat = tl.arange(0, RANK)
    rec_lat = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_lat[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    offs_pos = tl.arange(0, D - RANK)
    rec_pos = tl.load(pages_ptr + slot[:, None] * stride_pg_s + RANK + offs_pos[None, :],
                      mask=active[:, None], other=0.0).to(tl.float32)
    for h in tl.range(0, HEADS):
        qa_lat = tl.load(qa_ptr + pid_r * stride_qa_r + h * D + offs_lat).to(tl.float32)
        acc_lat = tl.sum(qa_lat[None, :] * rec_lat, axis=1)
        sc = tl.load(scales_ptr + slot * stride_sc_s + h * stride_sc_h, mask=active, other=0.0)
        qa_pos = tl.load(qa_ptr + pid_r * stride_qa_r + h * D + RANK + offs_pos).to(tl.float32)
        acc_pos = tl.sum(qa_pos[None, :] * rec_pos, axis=1)
        score = tl.where(active, (acc_lat * sc + acc_pos) * SCALE, -1e30)
        tl.store(out_ptr + pid_r * stride_o_r + h * stride_o_h + offs_n, score, mask=in_win)


@triton.jit
def _mla_latent_headinner_partial_kernel(
    # E3b head-inner latent, phase 1: grid (rows, window/BLOCK_N, rank/BLOCK_D)
    # -- record slice loaded/converted once, all HEADS prob-weighted partial
    # sums written to an fp32 scratch [rows, heads, nblk, rank]. Probs are
    # already the global-max fp32 softmax, so block partials combine LINEARLY
    # (masked lanes carry exactly 0 prob) -- the merge is a plain fp32 sum, no
    # online rescale, unlike the SK split-K scratch.
    probs_ptr, idx_ptr, pages_ptr, tokend_ptr, part_ptr,
    stride_p_r, stride_p_h, stride_idx_r, stride_pg_s,
    stride_part_r, stride_part_h, stride_part_b,
    kv_len,
    RANK: tl.constexpr, HEADS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    pid_r = tl.program_id(0)
    pid_b = tl.program_id(1)
    pid_d = tl.program_id(2)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    offs_n = pid_b * BLOCK_N + tl.arange(0, BLOCK_N)
    in_win = offs_n < kv_len
    end = tl.load(tokend_ptr + pid_r)
    active = in_win & (offs_n <= end)
    slot = tl.load(idx_ptr + pid_r * stride_idx_r + offs_n, mask=active, other=0)
    rec = tl.load(pages_ptr + slot[:, None] * stride_pg_s + offs_d[None, :],
                  mask=active[:, None], other=0.0).to(tl.float32)
    base_r = pid_r * stride_part_r + pid_b * stride_part_b
    for h in tl.range(0, HEADS):
        p = tl.load(probs_ptr + pid_r * stride_p_r + h * stride_p_h + offs_n,
                    mask=active, other=0.0)
        acc = tl.sum(p[:, None] * rec, axis=0)
        tl.store(part_ptr + base_r + h * stride_part_h + offs_d, acc)


def _cdiv(a, b):
    return (a + b - 1) // b


def batched_mla_attention_dynamic_decode(q_all, gain, content_key_weight, value_weight_t,
                                         blocks, pages_flat, scales_flat, kv_seqlens,
                                         scale_factor, rank, qk_dim, v_dim, heads, dtype,
                                         *, page_size, num_splits=16, block_n=16):
    """Sequence-length-independent decode MLA attention for full-graph replay.

    ``kv_seqlens`` and ``blocks`` are fixed-address device buffers refreshed by
    the decode graph fill kernel every replay; the Triton kernel reads them on
    device, so one captured NPUGraph serves any history length that fits the
    captured page-table width. Returns [rows, heads, v_dim] bf16 with padding
    rows (kv_seqlens == 0) exactly zero.
    """
    if q_all.dtype == torch.bfloat16 and pages_flat.size(0) % page_size == 0:
        pages_3d = pages_flat.view(-1, page_size, pages_flat.size(-1))
        scales_3d = scales_flat.view(-1, page_size, heads)
        return batched_mla_attention_cube_decode(
            q_all, gain, content_key_weight, value_weight_t, blocks, pages_3d, scales_3d, kv_seqlens,
            scale_factor, rank, qk_dim, v_dim, heads, dtype, page_size=page_size)
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    q_scaled = q_all[:, :, :qk_dim] * gain
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()
    part = q_all.new_empty((rows, heads, num_splits, rank + 2), dtype=torch.float32)
    _mla_dyn_sk_partial_kernel[(rows, heads, num_splits)](
        qa, blocks, pages_flat, scales_flat, kv_seqlens, part,
        qa.stride(0), qa.stride(1), blocks.stride(0),
        pages_flat.stride(0), scales_flat.stride(0), scales_flat.stride(1),
        part.stride(0), part.stride(1), part.stride(2),
        SCALE=scale_factor, RANK=rank, D=d, BLOCK_N=block_n, PAGE_SIZE=page_size,
        NUM_SPLITS=num_splits, num_warps=4)
    latent = q_all.new_empty((rows, heads, rank), dtype=dtype)
    _mla_sk_merge_kernel[(rows, heads)](
        part, latent, part.stride(0), part.stride(1), part.stride(2),
        latent.stride(0), latent.stride(1), num_splits, RANK=rank, num_warps=4)
    out = torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)
    live = (kv_seqlens > 0).unsqueeze(-1).unsqueeze(-1)
    return torch.where(live, out, torch.zeros_like(out))


def batched_mla_attention(q_all, gain, content_key_weight, value_weight_t, idx,
                          pages_flat, scales_flat, tokend, window, scale_factor,
                          rank, qk_dim, v_dim, heads, dtype, *, causal=False,
                          block_n_scores=32, block_n_latent=64, block_d=128):
    """Batched compact-MLA attention over rows (decode rows or prefill tokens).

    q_all      [rows, heads, qk_dim + pos_dim] bf16
    gain       [qk_dim] bf16 k-content norm gain
    content_key_weight [heads, qk_dim, rank] bf16
    value_weight_t     [heads, rank, v_dim] bf16 (kv_up value part transposed)
    idx        [rows, window] int64 flat record slots (invalid lanes -> slot 0)
    pages_flat [nslots, rank + pos_dim] bf16 records (latent|pos layout)
    scales_flat[nslots, heads] fp32 per-position key scales
    tokend     [rows] int32 last attended position (decode: kv_seqlens-1;
               prefill causal: history + token index); lanes past it masked
    Returns [rows, heads, v_dim] bf16.

    Numerics: q_scaled/absorbed keep the eager bf16 quantization (golden
    contract); inside the kernels fp32 score accumulation per (row, head,
    block), one whole-window torch softmax and fp32 prob-weighted latent
    accumulation — same semantics as the eager path (whole-window fp32
    softmax), different fp32 reduction order only (non-bit-exact, fp64-oracle
    gated like E2c)."""
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    # Preserve BF16 rounding in both the gain product and the absorbed query.
    q_scaled = q_all[:, :, :qk_dim] * gain
    # [heads, rows, qk] @ [heads, qk, rank] -> [heads, rows, rank]
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()

    scores = q_all.new_empty((rows, heads, window), dtype=torch.float32)
    grid = (rows, heads, _cdiv(window, block_n_scores))
    _mla_scores_kernel[grid](
        qa, idx, pages_flat, scales_flat, tokend, scores,
        qa.stride(0), qa.stride(1), idx.stride(0), pages_flat.stride(0),
        scales_flat.stride(0), scales_flat.stride(1),
        scores.stride(0), scores.stride(1), window,
        SCALE=scale_factor, RANK=rank, HEADS=heads, D=d,
        BLOCK_N=block_n_scores, MASKED=True, CAUSAL=causal, num_warps=4)
    probs = torch.softmax(scores, dim=-1)

    latent = q_all.new_empty((rows, heads, rank), dtype=dtype)
    grid2 = (rows, heads, rank // block_d)
    _mla_latent_kernel[grid2](
        probs, idx, pages_flat, tokend, latent,
        probs.stride(0), probs.stride(1), idx.stride(0), pages_flat.stride(0),
        latent.stride(0), latent.stride(1), window,
        RANK=rank, BLOCK_D=block_d, BLOCK_N=block_n_latent,
        CAUSAL=causal, HEADS=heads, num_warps=4)
    # [heads, rows, rank] @ [heads, rank, v_dim] -> [heads, rows, v_dim]
    # (bf16 x bf16 like the eager per-row matmul; NPU bmm accumulates fp32)
    out = torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)
    return out


def batched_mla_attention_headinner(q_all, gain, content_key_weight, value_weight_t, idx,
                                    pages_flat, scales_flat, tokend, window, scale_factor,
                                    rank, qk_dim, v_dim, heads, dtype, *,
                                    block_n_scores=32, block_n_latent=64, block_d=128):
    """Share each record tile across all heads and reduce FP32 latent partials."""
    rows = q_all.shape[0]
    d = rank + q_all.shape[-1] - qk_dim
    q_scaled = q_all[:, :, :qk_dim] * gain
    absorbed = torch.matmul(q_scaled.transpose(0, 1), content_key_weight).transpose(0, 1)
    qa = torch.cat((absorbed, q_all[:, :, qk_dim:]), dim=-1).float().contiguous()

    scores = q_all.new_empty((rows, heads, window), dtype=torch.float32)
    grid = (rows, _cdiv(window, block_n_scores))
    _mla_scores_headinner_kernel[grid](
        qa, idx, pages_flat, scales_flat, tokend, scores,
        qa.stride(0), idx.stride(0), pages_flat.stride(0),
        scales_flat.stride(0), scales_flat.stride(1),
        scores.stride(0), scores.stride(1), window,
        SCALE=scale_factor, RANK=rank, HEADS=heads, D=d,
        BLOCK_N=block_n_scores, num_warps=4)
    probs = torch.softmax(scores, dim=-1)

    nblk = _cdiv(window, block_n_latent)
    part = q_all.new_empty((rows, heads, nblk, rank), dtype=torch.float32)
    grid2 = (rows, nblk, rank // block_d)
    _mla_latent_headinner_partial_kernel[grid2](
        probs, idx, pages_flat, tokend, part,
        probs.stride(0), probs.stride(1), idx.stride(0), pages_flat.stride(0),
        part.stride(0), part.stride(1), part.stride(2), window,
        RANK=rank, HEADS=heads, BLOCK_N=block_n_latent, BLOCK_D=block_d, num_warps=4)
    # Probs are the global-max fp32 softmax: masked lanes carry exactly 0, so
    # window-block partials combine linearly (plain fp32 sum, no rescale).
    latent = part.sum(dim=2).to(dtype)
    out = torch.matmul(latent.transpose(0, 1), value_weight_t).transpose(0, 1)
    return out


@triton.jit
def _mla_write_kv_decode_kernel(records, gains, blocks, positions, lengths, pages, scales,
                                stride_b, page_size, D: tl.constexpr, H: tl.constexpr,
                                BLOCK_D: tl.constexpr, BLOCK_H: tl.constexpr):
    b = tl.program_id(0)
    if tl.load(lengths + b) <= 0:
        return
    pos = tl.load(positions + b)
    col = pos // page_size
    page = tl.load(blocks + b * stride_b + col).to(tl.int64)
    slot = page * page_size + (pos - col * page_size)
    d = tl.arange(0, BLOCK_D)
    h = tl.arange(0, BLOCK_H)
    record = tl.load(records + b * D + d, mask=d < D, other=0.)
    gain = tl.load(gains + b * H + h, mask=h < H, other=0.)
    tl.store(pages + slot * D + d, record, mask=d < D)
    tl.store(scales + slot * H + h, gain, mask=h < H)


def write_kv_decode_masked(record_all, scale_new, blocks, positions, kv_seqlens, pages_flat, scales_flat, page_size):
    batch, width = record_all.shape
    heads = scale_new.size(1)
    _mla_write_kv_decode_kernel[(batch,)](
        record_all, scale_new, blocks, positions, kv_seqlens, pages_flat, scales_flat, blocks.stride(0), page_size,
        width, heads, triton.next_power_of_2(width), triton.next_power_of_2(heads))


@triton.jit
def _mla_gather_pages_split_kernel(
    table_ptr, pages_ptr, scales_ptr, lengths_ptr, keys_ptr, pos_ptr, sc_ptr,
    stride_tbl_b, stride_tbl_p, stride_pg_p, stride_pg_t, stride_sc_p, stride_sc_t,
    width, start_tok,
    PAGE_SIZE: tl.constexpr, RANK: tl.constexpr, POS_DIM: tl.constexpr, HEADS: tl.constexpr,
    BLOCK_T: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_H: tl.constexpr,
):
    b = tl.program_id(0)
    p_idx = tl.program_id(1)
    kv_len = tl.load(lengths_ptr + b)
    base_tok = start_tok + p_idx * PAGE_SIZE
    out_tok_base = p_idx * PAGE_SIZE
    offs_p = tl.arange(0, BLOCK_P)
    mask_p = offs_p < POS_DIM
    if base_tok >= kv_len:
        zero_r = tl.zeros((BLOCK_T, BLOCK_R), dtype=tl.bfloat16)
        zero_p = tl.zeros((BLOCK_T, BLOCK_P), dtype=tl.bfloat16)
        for t0 in range(0, PAGE_SIZE, BLOCK_T):
            offs_t = t0 + tl.arange(0, BLOCK_T)
            in_page = offs_t < PAGE_SIZE
            w_idx = b * width + out_tok_base + offs_t
            for r0 in range(0, RANK, BLOCK_R):
                offs_r = r0 + tl.arange(0, BLOCK_R)
                tl.store(keys_ptr + w_idx[:, None] * RANK + offs_r[None, :],
                         zero_r, mask=in_page[:, None] & (offs_r[None, :] < RANK))
            tl.store(pos_ptr + w_idx[:, None] * POS_DIM + offs_p[None, :],
                     zero_p, mask=in_page[:, None] & mask_p[None, :])
        return
    page_id = tl.load(table_ptr + b * stride_tbl_b + p_idx * stride_tbl_p).to(tl.int64)
    pg_base = pages_ptr + page_id * stride_pg_p
    sc_in_base = scales_ptr + page_id * stride_sc_p
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < HEADS
    for t0 in range(0, PAGE_SIZE, BLOCK_T):
        offs_t = t0 + tl.arange(0, BLOCK_T)
        in_page = offs_t < PAGE_SIZE
        valid_t = in_page & (base_tok + offs_t < kv_len)
        w_idx = b * width + out_tok_base + offs_t
        for r0 in range(0, RANK, BLOCK_R):
            offs_r = r0 + tl.arange(0, BLOCK_R)
            mask_r = offs_r < RANK
            k_tile = tl.load(pg_base + offs_t[:, None] * stride_pg_t + offs_r[None, :],
                             mask=valid_t[:, None] & mask_r[None, :], other=0.0)
            tl.store(keys_ptr + w_idx[:, None] * RANK + offs_r[None, :],
                     k_tile, mask=in_page[:, None] & mask_r[None, :])
        p_tile = tl.load(pg_base + offs_t[:, None] * stride_pg_t + RANK + offs_p[None, :],
                         mask=valid_t[:, None] & mask_p[None, :], other=0.0)
        tl.store(pos_ptr + w_idx[:, None] * POS_DIM + offs_p[None, :],
                 p_tile, mask=in_page[:, None] & mask_p[None, :])
        sc_tile = tl.load(sc_in_base + offs_t[:, None] * stride_sc_t + offs_h[None, :],
                          mask=valid_t[:, None] & mask_h[None, :], other=0.0)
        tl.store(sc_ptr + b * (HEADS * width) + offs_h[:, None] * width + (out_tok_base + offs_t[None, :]),
                 tl.trans(sc_tile), mask=mask_h[:, None] & in_page[None, :])


@triton.jit
def _mla_scores(lat, pos, sc, idx, sc_idx, valid, scale):
    x = tl.load(lat + idx, mask=valid, other=0.)
    y = tl.load(pos + idx, mask=valid, other=0.)
    g = tl.load(sc + sc_idx, mask=valid, other=0.)
    return tl.where(valid, (x * g + y) * scale, -float('inf'))


@triton.jit
def _split_prob(hi, lo, hi_idx, lo_idx, mask, p):
    high = p.to(tl.bfloat16)
    tl.store(hi + hi_idx, high, mask=mask)
    tl.store(lo + lo_idx, (p - high.to(tl.float32)).to(tl.bfloat16), mask=mask)


@triton.jit
def _decode_exp(lat, pos, sc, lengths, scale, start, W: tl.constexpr, H: tl.constexpr, BLOCK_L: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(lengths + row // H)
    col = tl.arange(0, BLOCK_L)
    idx = row * W + col
    valid = (col < W) & (start + col < length)
    scores = _mla_scores(lat, pos, sc, idx, idx, valid, scale)
    peak = tl.max(scores, 0)
    safe = tl.where(start < length, peak, 0.)
    p = tl.where(valid, tl.exp(scores - safe), 0.)
    return p, peak, tl.sum(p, 0)


@triton.jit
def _mla_contig_score_softmax_split_kernel(lat, pos, sc, lengths, p_hilo, scale,
                                           W: tl.constexpr, H: tl.constexpr, BLOCK_L: tl.constexpr):
    row = tl.program_id(0)
    p, _, mass = _decode_exp(lat, pos, sc, lengths, scale, 0, W, H, BLOCK_L)
    col = tl.arange(0, BLOCK_L)
    prob = p * tl.where(mass > 0., 1. / mass, 0.)
    hi_base = ((row // H) * (2 * H) + (row % H)) * W
    _split_prob(p_hilo, p_hilo, hi_base + col, hi_base + H * W + col, col < W, prob)


@triton.jit
def _mla_chunk_score_exp_split_kernel(lat, pos, sc, lengths, peaks, masses, p_hilo, scale, start,
                                      W: tl.constexpr, H: tl.constexpr, BLOCK_L: tl.constexpr):
    row = tl.program_id(0)
    p, peak, mass = _decode_exp(lat, pos, sc, lengths, scale, start, W, H, BLOCK_L)
    tl.store(peaks + row, peak)
    tl.store(masses + row, mass)
    col = tl.arange(0, BLOCK_L)
    hi_base = ((row // H) * (2 * H) + (row % H)) * W
    _split_prob(p_hilo, p_hilo, hi_base + col, hi_base + H * W + col, col < W, p)


def _absorb(q, gain, key_weight, qk_dim):
    # Preserve both BF16 rounding boundaries before accumulating scores in FP32.
    scaled = (q[:, :, :qk_dim] * gain).to(q.dtype)
    latent = torch.bmm(scaled.transpose(0, 1), key_weight).transpose(0, 1)
    return latent.contiguous(), q[:, :, qk_dim:].contiguous()


def batched_mla_attention_cube_decode(q_all, gain, content_key_weight, value_weight_t, blocks, pages_3d,
                                      scales_3d, kv_seqlens, scale_factor, rank, qk_dim, v_dim, heads, dtype,
                                      *, page_size):
    qa, qp = _absorb(q_all, gain, content_key_weight, qk_dim)
    batch, n_pages = blocks.shape
    pos_dim = pages_3d.size(-1) - rank
    chunk_pages = max(1, 2048 // page_size)
    grid = (batch * heads,)
    block_r = min(512, max(16, triton.next_power_of_2(rank)))
    block_p = max(16, triton.next_power_of_2(pos_dim))
    block_h = max(16, triton.next_power_of_2(heads))
    for pg0 in range(0, n_pages, chunk_pages):
        table = blocks[:, pg0:pg0 + chunk_pages]
        chunk_p = table.size(1)
        width = chunk_p * page_size
        keys = pages_3d.new_empty((batch, width, rank))
        pos_k = pages_3d.new_empty((batch, width, pos_dim))
        sc = scales_3d.new_empty((batch, heads, width), dtype=torch.float32)
        _mla_gather_pages_split_kernel[(batch, chunk_p)](
            table, pages_3d, scales_3d, kv_seqlens, keys, pos_k, sc,
            table.stride(0), table.stride(1),
            pages_3d.stride(0), pages_3d.stride(1),
            scales_3d.stride(0), scales_3d.stride(1),
            width, pg0 * page_size,
            page_size, rank, pos_dim, heads,
            16, block_r, block_p, block_h)
        lat = torch.bmm(qa, keys.transpose(1, 2), out_dtype=torch.float32)
        pos = torch.bmm(qp, pos_k.transpose(1, 2), out_dtype=torch.float32)
        p_hilo = torch.empty((batch, 2 * heads, width), device=lat.device, dtype=torch.bfloat16)
        block = min(2048, triton.next_power_of_2(max(64, width)))
        if n_pages <= chunk_pages:
            _mla_contig_score_softmax_split_kernel[grid](
                lat, pos, sc, kv_seqlens, p_hilo, scale_factor, width, heads, block)
        else:
            peak = lat.new_empty((batch, heads))
            mass = torch.empty_like(peak)
            _mla_chunk_score_exp_split_kernel[grid](
                lat, pos, sc, kv_seqlens, peak, mass, p_hilo, scale_factor, pg0 * page_size, width, heads, block)
        pv = torch.bmm(p_hilo, keys, out_dtype=torch.float32)
        part = pv[:, :heads] + pv[:, heads:]
        if n_pages <= chunk_pages:
            result = part
            break
        if pg0 == 0:
            maximum, total, result = peak, mass, part
        else:
            # An empty tile has peak -inf. Avoid -inf - (-inf) for a padded row.
            merged = torch.maximum(maximum, peak)
            safe = torch.where(merged > -1e29, merged, 0.)
            left, right = (maximum - safe).exp(), (peak - safe).exp()
            total = total * left + mass * right
            result = result * left.unsqueeze(-1) + part * right.unsqueeze(-1)
            maximum = merged
    if n_pages > chunk_pages:
        result = result * torch.where(total > 0., total.reciprocal(), 0.).unsqueeze(-1)
    out = torch.bmm(result.to(dtype).transpose(0, 1), value_weight_t).transpose(0, 1)
    return torch.where(kv_seqlens[:, None, None] > 0, out, 0.)


@triton.jit
def _mla_prefill_causal_softmax_split_kernel(lat, pos, sc, hi, lo, scale, base, width, stride,
                                             H: tl.constexpr, BLOCK_W: tl.constexpr):
    row = tl.program_id(0)
    limit = base + row // H
    offset = row * width
    sc_offset = (row % H) * stride
    peak = -float('inf')
    mass = 0.
    # Each query can see at least its own token in the first pass.
    for start in range(0, width, BLOCK_W):
        col = start + tl.arange(0, BLOCK_W)
        valid = (col < width) & (col <= limit)
        scores = _mla_scores(lat, pos, sc, offset + col, sc_offset + col, valid, scale)
        new_peak = tl.maximum(peak, tl.max(scores, 0))
        safe_peak = tl.where(new_peak > -1e29, new_peak, 0.)
        alpha = tl.where(peak > -1e29, tl.exp(peak - safe_peak), 0.)
        mass = mass * alpha + tl.sum(tl.where(valid, tl.exp(scores - safe_peak), 0.), 0)
        peak = new_peak
    safe_peak = tl.where(peak > -1e29, peak, 0.)
    inv = tl.where(mass > 0., 1. / mass, 0.)
    for start in range(0, width, BLOCK_W):
        col = start + tl.arange(0, BLOCK_W)
        valid = (col < width) & (col <= limit)
        scores = _mla_scores(lat, pos, sc, offset + col, sc_offset + col, valid, scale)
        _split_prob(hi, lo, offset + col, offset + col, col < width,
                    tl.where(valid, tl.exp(scores - safe_peak) * inv, 0.))


def prefill_mla_attention_cube(q, history, records, scales, gain, key_weight, value_weight, rank, qk_dim,
                               scale_factor, bt_max=256):
    count, heads = q.shape[:2]
    qa, qp = _absorb(q, gain, key_weight, qk_dim)
    keys = records[:, :rank].contiguous()
    positions = records[:, rank:].contiguous()
    sc = scales.float().T.contiguous()
    result = torch.empty_like(qa)
    for start in range(0, count, bt_max):
        end = min(count, start + bt_max)
        rows = (end - start) * heads
        width = history + end
        lat = torch.mm(qa[start:end].view(rows, rank), keys[:width].T, out_dtype=torch.float32)
        pos = torch.mm(qp[start:end].view(rows, -1), positions[:width].T, out_dtype=torch.float32)
        p_hilo = torch.empty((2 * rows, width), device=lat.device, dtype=torch.bfloat16)
        _mla_prefill_causal_softmax_split_kernel[(rows,)](
            lat, pos, sc, p_hilo[:rows], p_hilo[rows:], scale_factor, history + start, width, sc.stride(0), heads, 1024)
        pv = torch.mm(p_hilo, keys[:width], out_dtype=torch.float32)
        part = pv[:rows] + pv[rows:]
        result[start:end] = part.view(-1, heads, rank).to(q.dtype)
    return torch.bmm(result.transpose(0, 1), value_weight).transpose(0, 1)
