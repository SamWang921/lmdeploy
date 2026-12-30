# Copyright (c) OpenMMLab. All rights reserved.
from ..concept_injection import ConceptInjectionImpl
from .norm_fusion import fused_rms_norm, refresh_f32

try:
    from ...kernels.ascend.triton_ops.ncp_residual_concept import can_fuse_width, fused_concept_inject
except ImportError:
    can_fuse_width = fused_concept_inject = None


class AscendConceptInjectionImpl(ConceptInjectionImpl):
    def __init__(self):
        self._scale_f32 = None
        self._diag_f32 = None

    def prepare_weights(self, weight, diagonal, *, prepared_scale=False):
        scale = weight if prepared_scale else weight + 1.0
        self._scale_f32 = refresh_f32(scale, self._scale_f32)
        self._diag_f32 = refresh_f32(diagonal, self._diag_f32)

    def _scales(self, weight, diagonal, prepared_scale):
        scale = self._scale_f32
        if scale is None:
            scale = (weight if prepared_scale else weight + 1.0).float()
        diag = self._diag_f32 if self._diag_f32 is not None else diagonal.float()
        return scale, diag

    def forward(self, hidden, weight, diagonal, *, prepared_scale=False):
        if not hidden.numel():
            return hidden.new_empty(hidden.shape)
        scale, diag = self._scales(weight, diagonal, prepared_scale)
        if fused_concept_inject is not None and can_fuse_width(hidden):
            return fused_concept_inject(hidden, scale, diag, 1e-5)
        # Rounding before the diagonal multiplication changes BF16 output.
        return (fused_rms_norm(hidden.float(), scale, 1e-5) * diag).to(hidden.dtype)

    def forward_add(self, streams, hidden, weight, diagonal, *, prepared_scale=False):
        if (hidden.numel() and fused_concept_inject is not None and can_fuse_width(hidden)
                and len(streams) in (1, 4) and all(s.shape == hidden.shape for s in streams)):
            scale, diag = self._scales(weight, diagonal, prepared_scale)
            return fused_concept_inject(hidden, scale, diag, 1e-5, streams=streams)
        return super().forward_add(streams, hidden, weight, diagonal, prepared_scale=prepared_scale)
