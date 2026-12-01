"""Mamba-based attention block."""

from typing import Tuple, Union

import torch
import torch.nn as nn

def _make_mamba(implementation, **kwargs):
    if implementation is None:
        try:
            from mamba_ssm import Mamba
        except ImportError as exc:
            raise ImportError("CUDA MBAM requires a compatible mamba-ssm installation.") from exc
        implementation = Mamba
    return implementation(**kwargs)


class MambaChannelAttention(nn.Module):
    """Mamba channel attention from paired average and maximum descriptors.

    The pooled descriptor keeps its native 2D form: [avg, max]. These two
    statistics are fed directly to Mamba, relying on Mamba's own internal
    projection. The two output channels are then summed to produce one gate
    value per input channel.
    """

    def __init__(
        self,
        channels: int,
        mamba_dim: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        mamba_impl=None,
    ):
        super().__init__()
        if mamba_dim != 2:
            raise ValueError(
                "MambaChannelAttention expects mamba_dim=2 so avg/max can be "
                f"fed directly into Mamba, got {mamba_dim}."
            )

        self.mamba = _make_mamba(mamba_impl, d_model=2, d_state=d_state, d_conv=d_conv, expand=expand)
        self.gate = nn.Sigmoid()

    def _build_tokens(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        # avg_token/max_token: (B, C)
        avg_token = x.mean(dim=(2, 3), keepdim=False)
        max_token = torch.amax(x, dim=(2, 3), keepdim=False)
        # tokens: (B, C, 2), where the last dim is [avg, max]
        return torch.stack([avg_token, max_token], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # tokens: (B, C, 2)
        tokens = self._build_tokens(x)
        # tokens after Mamba: (B, C, 2)
        tokens = self.mamba(tokens)
        # attn: (B, C, 1, 1)
        attn = tokens.sum(dim=-1, keepdim=False).unsqueeze(-1).unsqueeze(-1)
        return self.gate(attn)


class _SpatialGate(nn.Module):
    """Project channel-average and channel-maximum maps to a spatial gate."""

    def __init__(self, kernel_size: int):
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("The spatial gate expects a 3x3 or 7x7 kernel.")
        self.proj = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.max(dim=1, keepdim=True).values
        return self.proj(torch.cat([average, maximum], dim=1)).sigmoid()


class MBAM(nn.Module):
    """Attention block with Mamba channel attention and standard spatial attention."""

    def __init__(
        self,
        channels: int,
        spatial_kernel_size: int = 7,
        mamba_dim: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        mamba_impl=None,
    ):
        super().__init__()
        self.channel_attn = MambaChannelAttention(
            channels=channels,
            mamba_dim=mamba_dim,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            mamba_impl=mamba_impl,
        )
        self.spatial_attn = _SpatialGate(spatial_kernel_size)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]]:
        channel_map = self.channel_attn(x)
        x = x * channel_map
        spatial_map = self.spatial_attn(x)
        x = x * spatial_map

        if return_attention:
            return x, (channel_map, spatial_map)
        return x
