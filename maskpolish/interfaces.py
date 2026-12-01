"""Interfaces for MaskPolish backbone adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Union

import torch


@dataclass
class MaskPolishAdapterOutput:
    """Backbone outputs needed by MaskPolishFramework."""

    segmentation: Union[torch.Tensor, List[torch.Tensor]]
    polish_features: List[torch.Tensor]
    feature_channels: List[int]
    feature_sizes: List[int]


__all__ = ["MaskPolishAdapterOutput"]
