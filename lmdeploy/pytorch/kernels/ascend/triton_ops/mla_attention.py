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
