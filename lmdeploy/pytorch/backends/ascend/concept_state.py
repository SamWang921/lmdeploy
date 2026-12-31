# Copyright (c) OpenMMLab. All rights reserved.
"""Ascend NCP pooling, causal alignment and codebook composition."""
import torch

from ...kernels.ascend.triton_ops.ncp_concept_state import (
    fused_align_source,
    fused_pool_source,
    fused_update_carry,
    fused_update_latest,
)
from ..concept_state import ConceptStateImpl


class AscendConceptStateImpl(ConceptStateImpl):
    def compose_codebooks(self, logits, codebooks):
        books, size, width = codebooks.shape
        projected = logits.reshape(len(logits), books, size).permute(1, 0, 2)
        return torch.bmm(projected, codebooks).permute(1, 0, 2).reshape(len(logits), books * width)

    def pool(self, hidden, sources, state, metadata):
        bank = state.encoder_bank_pool
        carries = (state.encoder_pool, *bank.unbind(2))
        inputs = (hidden, *sources)
        # Read old carries first. Steps without a completed group still advance each request's tail.
        outputs = tuple(fused_pool_source(value, carry, metadata.pool_rows, metadata.pool_slots)
                        for value, carry in zip(inputs, carries))
        for value, carry in zip(inputs, carries):
            fused_update_carry(value, carry, metadata.carry_rows, metadata.carry_slots)
        return outputs[0], outputs[1:]

    def align(self, concepts, sources, state, metadata):
        latest = (state.latest_concept, *state.latest_predictor_bank.unbind(1))
        inputs = (concepts, *sources)
        outputs = tuple(fused_align_source(value, old, metadata.aligned_rows)
                        for value, old in zip(inputs, latest))
        for value, old in zip(inputs, latest):
            fused_update_latest(value, old, metadata.last_rows, metadata.latest_slots)
        return outputs[0], outputs[1:]
