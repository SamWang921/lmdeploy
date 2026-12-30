# Copyright (c) OpenMMLab. All rights reserved.
"""Real-NPU GDN integration: long decode, slot reuse, and state isolation."""
import pytest
import torch

from lmdeploy.pytorch.backends.ascend.gated_delta_chunk import (
    AscendGatedDeltaChunkImpl,
)
from lmdeploy.pytorch.backends.gated_delta_chunk import (
    GatedDeltaChunkBuildSpec,
    GatedDeltaChunkState,
    GatedDeltaChunkWeights,
    GatedDeltaDecodeMetadata,
)

pytest.importorskip('torch_npu')
if not torch.npu.is_available():
    pytest.skip('Ascend NPU is required', allow_module_level=True)


def _make_weights(impl, spec, hidden, seed=13):
    gen = torch.Generator().manual_seed(seed)
    projection = (torch.randn((sum(impl.split_sizes), hidden), generator=gen).bfloat16() * 0.02).to('npu')
    channels = 2 * spec.num_key_heads * spec.key_head_dim + spec.num_value_heads * spec.value_head_dim
    convolution = (torch.randn((channels, spec.conv_kernel_size), generator=gen).bfloat16() * 0.02).to('npu')
    a_log = (torch.randn((spec.num_value_heads, ), generator=gen).bfloat16() * 0.02).to('npu')
    dt_bias = (torch.randn((spec.num_value_heads, ), generator=gen).bfloat16() * 0.02).to('npu')
    output_norm = (torch.randn((spec.value_head_dim, ), generator=gen).bfloat16() * 0.02).to('npu')
    output = (torch.randn((hidden, spec.num_value_heads * spec.value_head_dim),
                          generator=gen).bfloat16() * 0.02).to('npu')
    return GatedDeltaChunkWeights(projection, convolution, a_log, dt_bias,
                                  output_norm, output, None)


def _prefill(impl, weights, state, slot, tokens, hidden, seed):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn((tokens, hidden), generator=gen).bfloat16().to('npu') * 0.1
    k = torch.randn((tokens, hidden), generator=gen).bfloat16().to('npu') * 0.1
    v = torch.randn((tokens, hidden), generator=gen).bfloat16().to('npu') * 0.1
    metadata = impl.build_metadata((0,), (0, tokens), (slot,), q.device)
    out = impl.forward(q, k, v, weights, state, metadata, None)
    return out


def _decode_steps(impl, weights, state, slot, steps, hidden, seed):
    gen = torch.Generator().manual_seed(seed)
    meta = GatedDeltaDecodeMetadata(slots=torch.tensor([slot], dtype=torch.long, device='npu'))
    outputs = []
    for _ in range(steps):
        q = torch.randn((1, hidden), generator=gen).bfloat16().to('npu') * 0.1
        k = torch.randn((1, hidden), generator=gen).bfloat16().to('npu') * 0.1
        v = torch.randn((1, hidden), generator=gen).bfloat16().to('npu') * 0.1
        out = impl.forward(q, k, v, weights, state, meta, None)
        assert torch.isfinite(out.float()).all()
        outputs.append(out.float().cpu())
    return torch.cat(outputs, 0)


def test_gdn_npu_long_decode_slot_reuse_and_isolation():
    # Real NCP 9B GDN head geometry, small hidden to keep the integration test fast.
    nk, nv, kd, vd, conv_k = 16, 32, 128, 128, 4
    hidden = 64
    spec = GatedDeltaChunkBuildSpec(nk, nv, kd, vd, conv_k, 1e-6)
    impl = AscendGatedDeltaChunkImpl(spec)
    weights = _make_weights(impl, spec, hidden)
    # State cache: pad slot 0 + request slots 1..3; default fp32 recurrent + bf16 conv.
    channels = 2 * nk * kd + nv * vd
    conv_state = torch.zeros((4, channels, conv_k - 1), dtype=torch.bfloat16, device='npu')
    recurrent_state = torch.zeros((4, nv, vd, kd), dtype=torch.float32, device='npu')
    state = GatedDeltaChunkState(conv_state=conv_state, recurrent_state=recurrent_state)
    slot0_conv = conv_state[0].clone()
    slot0_rec = recurrent_state[0].clone()

    # Request A: prefill + 128 decode steps.
    _prefill(impl, weights, state, 1, 4, hidden, seed=101)
    out_a = _decode_steps(impl, weights, state, 1, 128, hidden, seed=201)
    assert out_a.shape == (128, hidden) and torch.isfinite(out_a).all()
    assert state.conv_state.dtype == torch.bfloat16 and state.recurrent_state.dtype == torch.float32

    # Request B on slot 2; A stays resident in slot 1.
    _prefill(impl, weights, state, 2, 4, hidden, seed=102)
    out_b = _decode_steps(impl, weights, state, 2, 64, hidden, seed=202)
    assert out_b.shape == (64, hidden) and torch.isfinite(out_b).all()
    slot2_conv_ref = conv_state[2].clone()
    slot2_rec_ref = recurrent_state[2].clone()

    # Request A continues; request B state in slot 2 must remain bit-unchanged.
    out_a_more = _decode_steps(impl, weights, state, 1, 8, hidden, seed=203)
    assert out_a_more.shape == (8, hidden) and torch.isfinite(out_a_more).all()
    assert torch.equal(conv_state[2], slot2_conv_ref)
    assert torch.equal(recurrent_state[2], slot2_rec_ref)
    assert torch.equal(conv_state[0], slot0_conv)
    assert torch.equal(recurrent_state[0], slot0_rec)

    # A finishes; its slot 1 is reused by request C. Prefill start=0 resets state.
    _prefill(impl, weights, state, 1, 4, hidden, seed=301)
    out_c = _decode_steps(impl, weights, state, 1, 32, hidden, seed=401)
    # Reference: same C tokens on a fresh slot 3 (starting from zero state).
    _prefill(impl, weights, state, 3, 4, hidden, seed=301)
    out_c_fresh = _decode_steps(impl, weights, state, 3, 32, hidden, seed=401)
    torch.testing.assert_close(out_c, out_c_fresh, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(recurrent_state[1].cpu(), recurrent_state[3].cpu(),
                               rtol=1e-2, atol=1e-2)
    # Reused slot C decode with fresh tokens must not disturb resident request B.
    assert torch.equal(conv_state[2], slot2_conv_ref)
    assert torch.equal(recurrent_state[2], slot2_rec_ref)


@pytest.mark.parametrize('checkpoint_end', [64, 17, 2])
def test_gdn_npu_chunked_prefill_with_interior_checkpoint(checkpoint_end):
    from lmdeploy.pytorch.backends.default.gated_delta_chunk import DefaultGatedDeltaChunkImpl

    nk, nv, kd, vd, conv_k = 16, 32, 128, 128, 4
    hidden = 64
    tokens = 96
    spec = GatedDeltaChunkBuildSpec(nk, nv, kd, vd, conv_k, 1e-6)
    ascend_impl = AscendGatedDeltaChunkImpl(spec)
    default_impl = DefaultGatedDeltaChunkImpl(spec)
    weights = _make_weights(ascend_impl, spec, hidden, seed=29)
    channels = 2 * nk * kd + nv * vd

    gen = torch.Generator().manual_seed(77)
    q = torch.randn((tokens, hidden), generator=gen).bfloat16().to('npu') * 0.1
    k = torch.randn((tokens, hidden), generator=gen).bfloat16().to('npu') * 0.1
    v = torch.randn((tokens, hidden), generator=gen).bfloat16().to('npu') * 0.1

    def _new_state():
        return GatedDeltaChunkState(
            conv_state=torch.zeros((4, channels, conv_k - 1), dtype=torch.bfloat16, device='npu'),
            recurrent_state=torch.zeros((4, nv, vd, kd), dtype=torch.bfloat16, device='npu'),
        )

    st_ckpt = _new_state()
    meta_ckpt = ascend_impl.build_metadata((0,), (0, tokens), (1,), q.device, checkpoints={1: (checkpoint_end, 2)})
    out_ckpt = ascend_impl.forward(q, k, v, weights, st_ckpt, meta_ckpt, None)

    st_plain = _new_state()
    meta_plain = ascend_impl.build_metadata((0,), (0, tokens), (1,), q.device)
    out_plain = ascend_impl.forward(q, k, v, weights, st_plain, meta_plain, None)

    st_ref = _new_state()
    meta_ref = default_impl.build_metadata((0,), (0, tokens), (1,), q.device, checkpoints={1: (checkpoint_end, 2)})
    out_ref = default_impl.forward(q, k, v, weights, st_ref, meta_ref, None)

    torch.testing.assert_close(out_ckpt.float().cpu(), out_ref.float().cpu(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(st_ckpt.conv_state[1].float().cpu(), st_ref.conv_state[1].float().cpu(),
                               rtol=0, atol=0)
    torch.testing.assert_close(st_ckpt.conv_state[2].float().cpu(), st_ref.conv_state[2].float().cpu(),
                               rtol=0, atol=0)
    torch.testing.assert_close(st_ckpt.recurrent_state[1].float().cpu(), st_ref.recurrent_state[1].float().cpu(),
                               rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(st_ckpt.recurrent_state[2].float().cpu(), st_ref.recurrent_state[2].float().cpu(),
                               rtol=2e-2, atol=2e-2)
    if checkpoint_end % 64 == 0:
        assert torch.equal(out_ckpt, out_plain)
        assert torch.equal(st_ckpt.recurrent_state[1], st_plain.recurrent_state[1])

    # Warm continuation from checkpoint slot 2 over remaining tokens matches full prefill.
    meta_cont = ascend_impl.build_metadata((checkpoint_end,), (0, tokens - checkpoint_end), (2,), q.device)
    out_cont = ascend_impl.forward(q[checkpoint_end:], k[checkpoint_end:], v[checkpoint_end:],
                                   weights, st_ckpt, meta_cont, None)
    torch.testing.assert_close(out_cont.float().cpu(), out_ckpt[checkpoint_end:].float().cpu(),
                               rtol=2e-2, atol=2e-2)
