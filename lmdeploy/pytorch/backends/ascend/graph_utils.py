# Copyright (c) OpenMMLab. All rights reserved.
"""Shared Ascend graph capture and static decode limits."""
import torch

from lmdeploy.pytorch import envs as _envs


def stream_capturing(tensor: torch.Tensor) -> bool:
    return tensor.device.type == 'npu' and torch.npu.graphs.is_current_stream_capturing()


def graph_read_window() -> int:
    """Maximum history including the new token for static decode graphs."""
    return max(1, _envs.ncp_graph_window)
