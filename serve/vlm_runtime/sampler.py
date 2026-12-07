"""Outputs of the visual slice sampler."""

from typing import NamedTuple

import torch


class SamplerOutput(NamedTuple):
    """Tensor container that DeepSpeed ZeRO-3 can traverse recursively."""

    pixel_values: torch.Tensor
    grid_sizes: torch.Tensor
    sample_lengths: torch.Tensor
    hard_k: torch.Tensor
    selected_indices: list[torch.Tensor]
