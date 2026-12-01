"""Coordinate Attention for 2-D feature maps.

Based on Hou et al., CVPR 2021, and their official CoordAttention design.
"""

import torch
import torch.nn as nn


class CoordinateAttention(nn.Module):
    """Encode height and width context separately, then gate both directions."""

    def __init__(self, channels: int, reduction: int = 32) -> None:
        super().__init__()
        if channels <= 0 or reduction <= 0:
            raise ValueError("channels and reduction must be positive.")
        hidden = max(8, channels // reduction)
        self.reduce = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.BatchNorm2d(hidden),
            nn.Hardswish(),
        )
        self.height_gate = nn.Conv2d(hidden, channels, kernel_size=1)
        self.width_gate = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2:]
        height_context = x.mean(dim=3, keepdim=True)
        width_context = x.mean(dim=2, keepdim=True).transpose(2, 3)
        merged = self.reduce(torch.cat((height_context, width_context), dim=2))
        height_features, width_features = torch.split(merged, (height, width), dim=2)
        height_scale = self.height_gate(height_features).sigmoid()
        width_scale = self.width_gate(width_features.transpose(2, 3)).sigmoid()
        return x * height_scale * width_scale
