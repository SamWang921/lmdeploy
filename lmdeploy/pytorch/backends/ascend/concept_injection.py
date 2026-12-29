# Copyright (c) OpenMMLab. All rights reserved.
from ..concept_injection import ConceptInjectionImpl
from .norm_fusion import fused_rms_norm, refresh_f32


class AscendConceptInjectionImpl(ConceptInjectionImpl):
    def __init__(self):
        self._scale_f32 = None
        self._diag_f32 = None

    def prepare_weights(self, weight, diagonal, *, prepared_scale=False):
        scale = weight if prepared_scale else weight + 1.0
        self._scale_f32 = refresh_f32(scale, self._scale_f32)
        self._diag_f32 = refresh_f32(diagonal, self._diag_f32)

    def forward(self, hidden, weight, diagonal, *, prepared_scale=False):
        if not hidden.numel():
            return hidden.new_empty(hidden.shape)
        scale = self._scale_f32
        if scale is None:
            scale = (weight if prepared_scale else weight + 1.0).float()
        diag = self._diag_f32 if self._diag_f32 is not None else diagonal.float()
        # Rounding before the diagonal multiplication changes BF16 output.
        return (fused_rms_norm(hidden.float(), scale, 1e-5) * diag).to(hidden.dtype)
