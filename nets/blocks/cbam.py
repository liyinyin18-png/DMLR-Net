"""CBAM attention block."""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """Standard CBAM channel attention with a shared 1x1 Conv MLP."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use reduce ops instead of AdaptiveMaxPool2d; amax has a deterministic backward.
        avg = x.mean(dim=(2, 3), keepdim=True)
        mx  = x.amax(dim=(2, 3), keepdim=True)
        attn = self.mlp(avg) + self.mlp(mx)
        return self.gate(attn)


class SpatialAttention(nn.Module):
    """Standard CBAM spatial attention."""

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError(f"SpatialAttention kernel_size must be 3 or 7, got {kernel_size}.")
        padding = 3 if kernel_size == 7 else 1
        self.proj = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = x.mean(dim=1, keepdim=True)
        max_map = x.max(dim=1, keepdim=True).values
        attn = self.proj(torch.cat([avg_map, max_map], dim=1))
        return self.gate(attn)


class CBAM(nn.Module):
    """Standard CBAM block: channel attention followed by spatial attention."""

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel_size: int = 7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=spatial_kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel_attn(x)
        x = x * self.spatial_attn(x)
        return x
