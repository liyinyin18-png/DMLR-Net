"""Squeeze-and-Excitation attention block."""

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Standard 2D Squeeze-and-Excitation block.

    Follows the SENet squeeze -> excitation -> scale pattern:
    global average pooling, a two-layer channel MLP with reduction ratio r,
    sigmoid gating, then channel-wise feature recalibration.
    """

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        if channels <= 0:
            raise ValueError(f"SEBlock channels must be positive, got {channels}.")
        if reduction <= 0:
            raise ValueError(f"SEBlock reduction must be positive, got {reduction}.")

        hidden = max(channels // reduction, 1)
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.excitation(self.squeeze(x))
        return x * scale


class SqueezeExcitation(SEBlock):
    """Alias for SEBlock."""


class SELayer(SEBlock):
    """Alias for SEBlock."""
