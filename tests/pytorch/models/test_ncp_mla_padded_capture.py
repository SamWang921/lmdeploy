# Copyright (c) OpenMMLab. All rights reserved.
"""Padded compact decode must use all captured rows and current device lengths."""
import pytest
import torch
from test_ncp_default_ops import _mla_weights

from lmdeploy.pytorch.backends.ascend import mla_projection as mp


@pytest.mark.parametrize('dynamic', [True, False])
def test_padded_decode_graph_capacity_enters_batched_mla_attention(monkeypatch, dynamic):
    heads, qk_dim, pos_dim, v_dim, rank = 2, 4, 64, 4, 128
    capacity, live = 4, 3
    page_size, page_cols = 64, 64
    q = torch.zeros((capacity, heads, qk_dim + pos_dim), dtype=torch.bfloat16)
    blocks = torch.zeros((capacity, page_cols), dtype=torch.int32)
    lengths = torch.tensor([3001 if dynamic else 33, 33, 33, 0], dtype=torch.int32)
    pages = torch.zeros((64, rank + pos_dim), dtype=torch.bfloat16)
    scales = torch.zeros((64, heads), dtype=torch.float32)
    weights = _mla_weights(torch.Generator(), heads, qk_dim, pos_dim, v_dim, rank, 8, 8)
    key = weights.kv_up.view(heads, qk_dim + v_dim, rank)[:, :qk_dim].contiguous()
    calls = []

    def dynamic_decode(query, gain, key, value, table, pages, scales, kv_lengths, *args, **kwargs):
        calls.append(query.shape[0])
        assert table is blocks and kv_lengths is lengths
        assert kwargs['page_size'] == page_size
        return query.new_ones((len(query), heads, v_dim)) * (kv_lengths[:, None, None] > 0)

    monkeypatch.setenv('NCP_MLA_DYN_WINDOW', str(int(dynamic)))
    monkeypatch.setattr(mp, 'batched_mla_attention_dynamic_decode', dynamic_decode)
    impl = mp.AscendMLAProjectionImpl()
    out = impl._attend_compact_decode(q, weights, key, pages, scales, blocks, lengths,
                                      page_size, (32,) * live, capturing=True)
    assert out.shape == (capacity, heads, v_dim)
    assert calls == ([capacity] if dynamic else [])
    assert torch.equal(out[live:], torch.zeros_like(out[live:]))
