# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend NCP sampling uses FP32 logits and per-request Philox seeds."""
import torch

from ...kernels.ascend.triton_ops.categorical_sample import categorical_sample
from ..ncp_sampling import NCPSamplingImpl

_K_FAST = 64


def _try_nucleus(scores, k, p):
    p = p.to(device=scores.device, dtype=torch.float32)
    vals, ids = torch.topk(scores, _K_FAST, dim=-1)
    probs = (vals.float() - torch.logsumexp(scores.float(), dim=-1, keepdim=True)).exp()
    mass = probs.cumsum(-1)
    before = mass - probs
    keep = before < p[:, None]
    keep[:, 0] = True
    covered = (before[:, -1] >= p) & (p < 1.)
    # A tie split by the cutoff may select different IDs in topk and sort.
    split = keep[:, :-1] & ~keep[:, 1:]
    covered &= ~(split & (vals[:, :-1] == vals[:, 1:])).any(-1)
    if k is not None:
        # Top-k renormalizes. Its mass lies between the first 64 tokens' mass and 1.
        # Accept only when both endpoints retain the same prefix.
        k = k.to(scores.device)
        lower = p * mass[:, -1]
        stable = (~keep[:, 1:] | (before[:, 1:] < lower[:, None])).all(-1)
        covered &= (k >= _K_FAST) & ((k >= scores.size(1)) | stable)
    if not covered.all().item():
        return None
    out = torch.full_like(scores, -float('inf'))
    return out.scatter_(1, ids, torch.where(keep, vals, -float('inf')))


class AscendNCPSamplingImpl(NCPSamplingImpl):
    """Ascend implementation of the NCP V2 temperature/filter/sampler contract."""

    def apply_temperature(self, scores, temperature):
        t = temperature.to(device=scores.device, dtype=torch.float32)
        return scores.div_(torch.where(t == 0, 1.0, t).unsqueeze(-1))

    def filter_top_k_top_p(self, scores: torch.Tensor, k: torch.Tensor | None,
                           p: torch.Tensor | None) -> torch.Tensor:
        if k is None and p is None:
            return scores
        if scores.device.type == 'npu' and scores.ndim == 2 and scores.size(1) > 256 and p is not None:
            result = _try_nucleus(scores, k, p)
            if result is not None:
                return result
        k_i32 = None if k is None else k.to(torch.int32).contiguous()
        p_cast = None if p is None else p.to(scores.dtype).contiguous()
        return torch.ops.npu.npu_top_k_top_p(scores, k=k_i32, p=p_cast)

    def sample_gumbel(self, scores: torch.Tensor, seeds: torch.Tensor,
                      offsets: torch.Tensor) -> torch.Tensor:
        rows = scores.size(0)
        if rows == 0:
            return torch.empty(0, dtype=torch.int64, device=scores.device)
        mapping = torch.arange(rows, device=scores.device, dtype=torch.int64)
        # Temperature scaling is applied earlier by apply_temperature(); a
        # non-zero temperature here only selects random (non-greedy) rows.
        temperature = torch.ones(rows, device=scores.device, dtype=torch.float32)
        pos = (offsets.to(device=scores.device, dtype=torch.int64) - 1).contiguous()
        return categorical_sample(
            scores,
            mapping,
            temperature,
            seeds.to(device=scores.device, dtype=torch.int64).contiguous(),
            pos,
            False,
            False,
        )
