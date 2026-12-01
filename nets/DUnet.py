"""Lightweight residual U-Net using depthwise-separable convolutions.

The DMLR-Net backbone combines depthwise-separable residual units, dense
context stages, and MBAM. A feature interface exposes tensors reused by LAPIS.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks.mbam import MBAM
from .blocks.cbam import CBAM
from .blocks.seblock import SEBlock
from .blocks.coord_attention import CoordinateAttention


def group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Return GroupNorm with the largest valid group count up to max_groups."""
    groups = min(max_groups, num_channels)
    while num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class DepthwiseSeparableConv(nn.Module):
    """3x3 depthwise convolution followed by 1x1 pointwise convolution."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            group_norm(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            group_norm(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DoubleConv(nn.Module):
    """Two depthwise-separable residual units used at one U-Net stage."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: int | None = None,
    ) -> None:
        super().__init__()
        if mid_channels is None:
            mid_channels = out_channels

        self.conv1 = DepthwiseSeparableConv(in_channels, mid_channels)
        self.conv2 = DepthwiseSeparableConv(mid_channels, out_channels)
        self.shortcut1 = (
            nn.Identity()
            if in_channels == mid_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
                group_norm(mid_channels),
            )
        )
        self.shortcut2 = (
            nn.Identity()
            if mid_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
                group_norm(out_channels),
            )
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.relu(self.conv1(x) + self.shortcut1(x))
        return self.relu(self.conv2(x1) + self.shortcut2(x1))


class Down(nn.Module):
    """Max-pooling followed by a lightweight residual double-convolution block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DenseSepLayer(nn.Module):
    """DenseNet-BC style layer built from lightweight separable convolutions."""

    def __init__(
        self,
        in_channels: int,
        growth_rate: int,
        bottleneck_multiplier: int = 4,
    ) -> None:
        super().__init__()
        if growth_rate <= 0:
            raise ValueError(f"growth_rate must be positive, got {growth_rate}.")
        hidden_channels = int(growth_rate) * int(bottleneck_multiplier)
        self.reduce = nn.Sequential(
            group_norm(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
        )
        self.spatial = nn.Sequential(
            group_norm(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=3,
                padding=1,
                groups=hidden_channels,
                bias=False,
            ),
            nn.Conv2d(hidden_channels, growth_rate, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        new_features = self.spatial(self.reduce(x))
        return torch.cat([x, new_features], dim=1)


class DenseAttentionBottleneck(nn.Module):
    """Downsampled dense bottleneck with a residual shortcut.

    The dense path appends ``growth_rate`` channels per layer and compresses
    them to ``out_channels``. A projected pooled shortcut keeps the transition
    to the decoder stable.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 3,
        growth_rate: int = 64,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")

        self.pool = nn.MaxPool2d(2)
        dense_layers = []
        dense_channels = int(in_channels)
        for _ in range(int(num_layers)):
            dense_layers.append(DenseSepLayer(dense_channels, int(growth_rate)))
            dense_channels += int(growth_rate)
        self.dense_layers = nn.ModuleList(dense_layers)
        self.compress = nn.Sequential(
            group_norm(dense_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(dense_channels, out_channels, kernel_size=1, bias=False),
            group_norm(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            group_norm(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        shortcut = self.shortcut(x)
        dense = x
        for layer in self.dense_layers:
            dense = layer(dense)
        main = self.compress(dense)
        return self.relu(main + shortcut)


class DenseAttentionFusion(nn.Module):
    """Dense residual fusion for an already aligned decoder skip concatenation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int = 3,
        growth_rate: int = 64,
    ) -> None:
        super().__init__()
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        dense_layers = []
        dense_channels = int(in_channels)
        for _ in range(int(num_layers)):
            dense_layers.append(DenseSepLayer(dense_channels, int(growth_rate)))
            dense_channels += int(growth_rate)
        self.dense_layers = nn.ModuleList(dense_layers)
        self.compress = nn.Sequential(
            group_norm(dense_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(dense_channels, out_channels, kernel_size=1, bias=False),
            group_norm(out_channels),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            group_norm(out_channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = self.shortcut(x)
        dense = x
        for layer in self.dense_layers:
            dense = layer(dense)
        return self.relu(self.compress(dense) + shortcut)


class Up(nn.Module):
    """Upsample, concatenate the matching skip feature, then fuse it."""

    def __init__(self, in_channels: int, out_channels: int, bilinear: bool = False) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x_decoder: torch.Tensor, x_skip: torch.Tensor) -> torch.Tensor:
        x_decoder = self.up(x_decoder)
        diff_y = x_skip.size(2) - x_decoder.size(2)
        diff_x = x_skip.size(3) - x_decoder.size(3)
        x_decoder = F.pad(
            x_decoder,
            [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
        )
        return self.conv(torch.cat([x_skip, x_decoder], dim=1))


class DenseAttentionUp(Up):
    """Top decoder stage with dense fusion after skip concatenation."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_layers: int,
        growth_rate: int,
    ) -> None:
        super().__init__(in_channels, out_channels, bilinear=False)
        self.conv = DenseAttentionFusion(
            in_channels=in_channels,
            out_channels=out_channels,
            num_layers=num_layers,
            growth_rate=growth_rate,
        )


class DUNet(nn.Module):
    """D-Unet for 2-D semantic segmentation."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 64,
        bilinear: bool = False,
        bottleneck_type: str = "standard",
        bottleneck_dense_layers: int = 3,
        bottleneck_growth_rate: int = 64,
        dense_context_encoder: bool = False,
        dense_context_decoder: bool = False,
        context_dense_layers: int = 3,
        context_growth_rate: int = 48,
        use_encoder_mbam: bool = False,
        use_decoder_mbam: bool = False,
        context_attention_type: str = "mbam",
        mbam_d_state: int = 16,
        mbam_d_conv: int = 4,
        mbam_expand: int = 2,
        mamba_impl=None,
    ) -> None:
        super().__init__()
        channels = int(base_channels)
        if channels <= 0:
            raise ValueError(f"base_channels must be positive, got {base_channels}.")
        attention_type = str(context_attention_type).lower()
        if attention_type not in {"mbam", "se", "cbam", "ca"}:
            raise ValueError(
                f"Unknown context_attention_type={context_attention_type!r}; "
                "use 'mbam', 'se', 'cbam', or 'ca'."
            )

        def make_context_attention(num_channels: int) -> nn.Module:
            if attention_type == "mbam":
                return MBAM(
                    channels=num_channels,
                    d_state=mbam_d_state,
                    d_conv=mbam_d_conv,
                    expand=mbam_expand,
                    mamba_impl=mamba_impl,
                )
            if attention_type == "se":
                return SEBlock(channels=num_channels)
            if attention_type == "cbam":
                return CBAM(channels=num_channels)
            return CoordinateAttention(channels=num_channels)

        factor = 2 if bilinear else 1
        self.inc = DoubleConv(in_channels, channels)
        self.down1 = Down(channels, channels * 2)
        self.down2 = Down(channels * 2, channels * 4)
        if dense_context_encoder:
            self.down3 = DenseAttentionBottleneck(
                in_channels=channels * 4,
                out_channels=channels * 8,
                num_layers=context_dense_layers,
                growth_rate=context_growth_rate,
            )
        else:
            self.down3 = Down(channels * 4, channels * 8)
        # Keep the historical attribute name so existing MBAM checkpoints retain
        # their state-dict keys; the module may now be SEBlock or CBAM.
        self.encoder_context_mbam = (
            make_context_attention(channels * 8) if use_encoder_mbam else nn.Identity()
        )
        bottleneck_type = str(bottleneck_type).lower()
        if bottleneck_type == "standard":
            self.down4 = Down(channels * 8, channels * 16 // factor)
        elif bottleneck_type == "dense_attention":
            if bilinear:
                raise ValueError(
                    "dense_attention bottleneck requires bilinear=false because "
                    "the decoder expects a full-width bottleneck."
                )
            self.down4 = DenseAttentionBottleneck(
                in_channels=channels * 8,
                out_channels=channels * 16,
                num_layers=bottleneck_dense_layers,
                growth_rate=bottleneck_growth_rate,
            )
        else:
            raise ValueError(
                f"Unknown bottleneck_type={bottleneck_type!r}; use 'standard' "
                "or 'dense_attention'."
            )
        if dense_context_decoder:
            if bilinear:
                raise ValueError("dense_context_decoder requires bilinear=false.")
            self.up1 = DenseAttentionUp(
                in_channels=channels * 16,
                out_channels=channels * 8,
                num_layers=context_dense_layers,
                growth_rate=context_growth_rate,
            )
        else:
            self.up1 = Up(channels * 16, channels * 8 // factor, bilinear)
        self.decoder_context_mbam = (
            make_context_attention(channels * 8 // factor)
            if use_decoder_mbam else nn.Identity()
        )
        self.up2 = Up(channels * 8, channels * 4 // factor, bilinear)
        self.up3 = Up(channels * 4, channels * 2 // factor, bilinear)
        self.up4 = Up(channels * 2, channels, bilinear)
        self.outc = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward_with_mask_polish_features(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Return logits plus the detail and final decoder features for FGLR."""
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.encoder_context_mbam(self.down3(x3))
        x5 = self.down4(x4)
        x = self.decoder_context_mbam(self.up1(x5, x4))
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        dec_out = self.up4(x, x1)
        return self.outc(dec_out), [x1, dec_out]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_mask_polish_features(x)
        return logits


def build_dunet(
    in_channels: int,
    num_classes: int,
    deep_supervision: bool = False,
    base_channels: int = 64,
    bilinear: bool = False,
    bottleneck_type: str = "standard",
    bottleneck_dense_layers: int = 3,
    bottleneck_growth_rate: int = 64,
    dense_context_encoder: bool = False,
    dense_context_decoder: bool = False,
    context_dense_layers: int = 3,
    context_growth_rate: int = 48,
    use_encoder_mbam: bool = False,
    use_decoder_mbam: bool = False,
    context_attention_type: str = "mbam",
    mbam_d_state: int = 16,
    mbam_d_conv: int = 4,
    mbam_expand: int = 2,
    **kwargs,
) -> DUNet:
    """Build DUNet through the project's unified model factory."""
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise TypeError(f"Unknown DUNet options: {unknown}")
    if deep_supervision:
        raise ValueError("DUNet has one output head; set model.deep_supervision to false.")
    return DUNet(
        in_channels=in_channels,
        num_classes=num_classes,
        base_channels=base_channels,
        bilinear=bilinear,
        bottleneck_type=bottleneck_type,
        bottleneck_dense_layers=bottleneck_dense_layers,
        bottleneck_growth_rate=bottleneck_growth_rate,
        dense_context_encoder=dense_context_encoder,
        dense_context_decoder=dense_context_decoder,
        context_dense_layers=context_dense_layers,
        context_growth_rate=context_growth_rate,
        use_encoder_mbam=use_encoder_mbam,
        use_decoder_mbam=use_decoder_mbam,
        context_attention_type=context_attention_type,
        mbam_d_state=mbam_d_state,
        mbam_d_conv=mbam_d_conv,
        mbam_expand=mbam_expand,
    )


__all__ = [
    "DUNet",
    "DenseAttentionBottleneck",
    "DenseAttentionFusion",
    "DenseAttentionUp",
    "DenseSepLayer",
    "build_dunet",
]
