"""DUNet adapter for the feature-guided MaskPolish framework."""

from __future__ import annotations

import torch
import torch.nn as nn

from maskpolish.interfaces import MaskPolishAdapterOutput
from nets.DUnet import DUNet


class DUNetMaskPolishAdapter(nn.Module):
    """Expose DUNet logits and its detail/final-decoder features to FGLR."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        deep_supervision: bool = False,
        base_channels: int = 64,
        bilinear: bool = False,
        crop_size: int = 256,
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
        if deep_supervision:
            raise ValueError("DUNetMaskPolishAdapter requires deep_supervision=false.")

        self.model = DUNet(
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
            mamba_impl=mamba_impl,
        )
        # DUNet supplies x1 and dec_out; both have base_channels at input size.
        self.feature_channels = [int(base_channels), int(base_channels)]
        self.feature_sizes = [int(crop_size), int(crop_size)]

    def forward(self, x: torch.Tensor) -> MaskPolishAdapterOutput:
        segmentation, features = self.model.forward_with_mask_polish_features(x)
        return MaskPolishAdapterOutput(
            segmentation=segmentation,
            polish_features=features,
            feature_channels=self.feature_channels,
            feature_sizes=self.feature_sizes,
        )


__all__ = ["DUNetMaskPolishAdapter"]
