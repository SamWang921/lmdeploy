# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend NCP depth routing with fused source and residual updates."""
import torch

from ...kernels.ascend.triton_ops.ncp_mudd_epilogue import fused_cross_mudd_epilogue, fused_self_mudd_epilogue
from ...kernels.ascend.triton_ops.ncp_mudd_mix import (
    MAX_SOURCES,
    fused_cross_mudd,
    fused_cross_router_norm,
    fused_inverse_rms,
    fused_mudd_mix,
    fused_mudd_router_tail,
    fused_self_mudd,
)
from ...kernels.ascend.triton_ops.ncp_residual_concept import can_fuse_width, fused_normalize_streams
from ..default.mudd import _gain, _inv_rms
from ..mudd import CrossMuddImpl, MuddStreams, SelfMuddImpl, SelfMuddWeights
from .norm_fusion import fused_rms_norm, ones, refresh_f32


def _can_fuse(x, count, roles):
    width = x.size(-1)
    return (x.device.type == 'npu' and x.dtype == torch.bfloat16 and 2 <= count <= 6
            and roles in (1, 4) and 0 < width <= 4096 and width & (width - 1) == 0)


def _mix(normed, probs):
    if len(normed) <= MAX_SOURCES.value:
        return fused_mudd_mix(normed, probs)
    mix = probs.new_zeros((*probs.shape[:2], normed[0].shape[-1]))
    for i, source in enumerate(normed):
        mix = mix + source.unsqueeze(1) * probs[:, :, i].unsqueeze(-1)
    return mix


class AscendSelfMuddImpl(SelfMuddImpl):
    def __init__(self, spec):
        self.spec = spec
        self._router_w1_f32 = None
        self._router_w2_f32 = None
        self._router_gain_f32 = None
        self._source_gain_f32 = None
        self._post_gain_f32 = None
        self._static_f32 = None

    def prepare_weights(self, router_w1, router_w2):
        self._router_w1_f32 = refresh_f32(router_w1, self._router_w1_f32)
        self._router_w2_f32 = refresh_f32(router_w2, self._router_w2_f32)

    def prepare_route_weights(self, weights):
        self.prepare_weights(weights.router_w1, weights.router_w2)
        width = weights.router_w1.shape[-1]
        self._router_gain_f32 = refresh_f32(
            _gain(weights.router_gain, weights.router_norm), self._router_gain_f32)
        self._source_gain_f32 = refresh_f32(
            _gain(weights.source_gain, weights.source_norm), self._source_gain_f32)
        self._post_gain_f32 = refresh_f32(
            _gain(weights.post_gain, weights.post_norm), self._post_gain_f32,
            shape=(self.spec.compute_streams, width))
        self._static_f32 = refresh_f32(weights.static_weight, self._static_f32)

    def forward(self, current: torch.Tensor, history: tuple[torch.Tensor, ...], weights: SelfMuddWeights,
                decoding: bool = False, input_norm=None) -> MuddStreams:
        spec = self.spec
        num_sources, compute_streams = spec.num_sources, spec.compute_streams
        if len(history) + 1 != num_sources:
            raise ValueError('Self-MUDD history must contain the configured depth sources.')
        if not len(current):
            empty = current.new_empty(current.shape)
            return (empty,) * 4
        dtype = current.dtype
        width = current.shape[-1]
        x = current.reshape(-1, width)
        eps = spec.eps
        router_gain = (self._router_gain_f32 if self._router_gain_f32 is not None
                       else _gain(weights.router_gain, weights.router_norm).float())
        source_gain = (self._source_gain_f32 if self._source_gain_f32 is not None
                       else _gain(weights.source_gain, weights.source_norm).float())
        post_gain = (self._post_gain_f32 if self._post_gain_f32 is not None
                     else _gain(weights.post_gain, weights.post_norm).float().reshape(compute_streams, width))
        static_f = (self._static_f32 if self._static_f32 is not None
                    else weights.static_weight.detach().float())
        router_w1_f = (self._router_w1_f32 if self._router_w1_f32 is not None
                       else weights.router_w1.detach().float())
        router_w2_f = (self._router_w2_f32 if self._router_w2_f32 is not None
                       else weights.router_w2.detach().float())

        if (_can_fuse(x, num_sources, compute_streams) and router_w1_f.shape[0] <= 32
                and compute_streams * num_sources <= 32):
            norm = fused_normalize_streams((x,), router_gain, eps)[0]
            hidden = (norm.float() @ router_w1_f.t()).to(dtype)
            probs = fused_mudd_router_tail(hidden, router_w2_f, static_f, compute_streams, num_sources,
                                           round_prob_bf16=num_sources == 2)
            return fused_self_mudd((*history, current), probs, source_gain, post_gain, eps)

        x_f = x.float()
        norm = fused_rms_norm(x_f, router_gain, eps).to(dtype)
        hidden = (norm.float() @ router_w1_f.t()).to(dtype)
        hidden = torch.ops.npu.npu_gelu(hidden.float(), approximate='none').to(dtype)
        scores = (hidden.float() @ router_w2_f.transpose(-1, -2)).to(dtype).view(-1, compute_streams,
                                                                                 num_sources)
        logits = scores.float() + static_f
        probs = torch.softmax(logits, dim=-1)
        if num_sources == 2:
            probs = probs.to(dtype).float()

        sources = (*history, current)
        if _can_fuse(x, num_sources, compute_streams):
            return fused_self_mudd(sources, probs, source_gain, post_gain, eps)
        normed = []
        for source in sources:
            source_f = source.reshape(-1, width).float()
            normed.append(fused_rms_norm(source_f, source_gain, eps))

        mix = _mix(normed, probs)
        if num_sources == 4:
            mixed = mix.to(dtype).float() * _inv_rms(mix, eps)
        else:
            mixed = fused_rms_norm(mix, ones(width, x.device), eps)
            ep = fused_self_mudd_epilogue(mixed, x_f, post_gain)
            if ep is not None:
                outputs = tuple(out.reshape(current.shape) for out in ep)
                return outputs * 4 if compute_streams == 1 else outputs
        out = (x_f.unsqueeze(1) + mixed * post_gain).to(dtype)
        outputs = tuple(row.reshape(current.shape).contiguous() for row in out.unbind(1))
        return outputs * 4 if compute_streams == 1 else outputs


class AscendCrossMuddImpl(CrossMuddImpl):
    def __init__(self, spec):
        self.spec = spec
        self._router_w1_f32 = None
        self._router_w2_f32 = None
        self._router_gain_f32 = None
        self._source_gain_f32 = None
        self._post_gain_f32 = None
        self._static_logits_f32 = None
        self._gate_tanh_f32 = None

    def prepare_weights(self, router_w1, router_w2):
        self._router_w1_f32 = refresh_f32(router_w1, self._router_w1_f32)
        self._router_w2_f32 = refresh_f32(router_w2, self._router_w2_f32)

    def prepare_route_weights(self, weights):
        self.prepare_weights(weights.router_w1, weights.router_w2)
        width = weights.router_w1.shape[-1]
        self._router_gain_f32 = refresh_f32(
            _gain(weights.router_gain, weights.router_norm), self._router_gain_f32)
        self._source_gain_f32 = refresh_f32(
            _gain(weights.source_gain, weights.source_norm), self._source_gain_f32)
        self._post_gain_f32 = refresh_f32(
            _gain(weights.post_gain, weights.post_norm), self._post_gain_f32, shape=(4, width))
        self._static_logits_f32 = refresh_f32(weights.static_logits, self._static_logits_f32)
        self._gate_tanh_f32 = refresh_f32(
            torch.tanh(weights.gate.detach().float()), self._gate_tanh_f32)

    def inverse_rms(self, rows: torch.Tensor) -> torch.Tensor:
        if can_fuse_width(rows):
            return fused_inverse_rms(rows, self.spec.eps)
        unit = ones(rows.shape[-1], rows.device)
        return torch.ops.npu.npu_rms_norm(rows.float().contiguous(), unit, self.spec.eps)[1].to(rows.dtype)

    def forward(self, current: torch.Tensor, sources: tuple[torch.Tensor, ...], streams: MuddStreams,
                reciprocal: torch.Tensor, weights, decoding: bool = False,
                source_rows: torch.Tensor | None = None) -> MuddStreams:
        spec = self.spec
        num_sources = len(sources)
        if num_sources < 2:
            raise ValueError('Cross-MUDD requires at least two sources.')
        if not len(current):
            return tuple(stream.new_empty(stream.shape) for stream in streams)
        dtype = current.dtype
        width = current.shape[-1]
        x = current.reshape(-1, width)
        eps = spec.eps
        router_gain = (self._router_gain_f32 if self._router_gain_f32 is not None
                       else _gain(weights.router_gain, weights.router_norm).float())
        source_gain = (self._source_gain_f32 if self._source_gain_f32 is not None
                       else _gain(weights.source_gain, weights.source_norm).float())
        post_gain = (self._post_gain_f32 if self._post_gain_f32 is not None
                     else _gain(weights.post_gain, weights.post_norm).float().reshape(4, width))

        router_w1_f = (self._router_w1_f32 if self._router_w1_f32 is not None
                       else weights.router_w1.detach().float())
        router_w2_f = (self._router_w2_f32 if self._router_w2_f32 is not None
                       else weights.router_w2.detach().float())
        static_logits_f = (self._static_logits_f32 if self._static_logits_f32 is not None
                           else weights.static_logits.detach().float())
        gate = (self._gate_tanh_f32 if self._gate_tanh_f32 is not None
                else torch.tanh(weights.gate.detach().float()))
        if _can_fuse(x, num_sources, 4) and router_w1_f.shape[0] <= 32 and 4 * num_sources <= 32:
            norm = fused_cross_router_norm(x, reciprocal, router_gain)
            hidden = (norm.float() @ router_w1_f.t()).to(dtype)
            probs = fused_mudd_router_tail(hidden, router_w2_f, static_logits_f, 4, num_sources, False)
            return fused_cross_mudd(sources, probs, source_gain, post_gain, gate, streams, eps, source_rows)

        norm = ((x.float() * reciprocal.float()) * router_gain).to(dtype)
        hidden = (norm.float() @ router_w1_f.t()).to(dtype)
        hidden = torch.ops.npu.npu_gelu(hidden.float(), approximate='none').to(dtype)
        scores = (hidden.float() @ router_w2_f.transpose(-1, -2)).to(dtype).view(-1, 4, num_sources)
        probs = torch.softmax(scores.float() + static_logits_f, dim=-1)
        if _can_fuse(x, num_sources, 4):
            return fused_cross_mudd(sources, probs, source_gain, post_gain, gate, streams, eps, source_rows)

        normed = []
        for source in sources:
            if source_rows is not None:
                source = source.index_select(0, source_rows)
            source_f = source.reshape(-1, width).float()
            normed.append(fused_rms_norm(source_f, source_gain, eps))

        mix = _mix(normed, probs)
        if len(current) <= 128:
            mixed = fused_rms_norm(mix, ones(width, x.device), eps)
            bases = [stream.reshape(-1, width) for stream in streams]
            ep = fused_cross_mudd_epilogue(mixed, bases, post_gain, gate)
            if ep is not None:
                return tuple(o.reshape(stream.shape) for o, stream in zip(ep, streams))
            base = torch.stack(bases, dim=1).float()
        else:
            mixed = mix * _inv_rms(mix, eps)
            base = torch.empty_like(mix)
            for role, stream in enumerate(streams):
                base[:, role] = stream.reshape(-1, width)
        out = (base + gate.reshape(1, 4, 1) * (mixed * post_gain)).to(dtype)
        return tuple(row.reshape(stream.shape).contiguous() for row, stream in zip(out.unbind(1), streams))
