"""Simple feature-guided ROI mask polishing block.

Main idea:
  1. Use the model's own prediction to find foreground instance boxes.
  2. Crop two feature maps for each box:
       - low-level feature: early detail feature;
       - head feature: feature right before the final 1x1 segmentation head.
  3. Fuse the two cropped features with a tiny ROI head.
  4. Stitch the predicted crop logits or delta logits back to the full canvas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


from .mask_polish import _valid_num_groups


SpatialSize = Union[int, str, Sequence[int], torch.Size]


@dataclass
class FeatureMaskPolishOutput:
    """Outputs from feature-guided mask polishing."""

    refined_logits: torch.Tensor
    delta_logits: torch.Tensor
    instance_boxes: List[torch.Tensor]
    stage_logits: List[torch.Tensor]
    moe_balance_loss: torch.Tensor
    moe_expert_load: torch.Tensor
    moe_expert_importance: torch.Tensor


def _resolve_crop_size(crop_size: SpatialSize, input_size: Tuple[int, int]) -> Tuple[int, int]:
    if crop_size == "input":
        return int(input_size[0]), int(input_size[1])
    if isinstance(crop_size, int):
        return int(crop_size), int(crop_size)
    if isinstance(crop_size, str):
        raise ValueError(f"Unsupported crop_size={crop_size!r}; use 'input', int, or (H, W).")
    if len(crop_size) != 2:
        raise ValueError(f"crop_size must be int, 'input', or length-2 sequence, got {crop_size}.")
    return int(crop_size[0]), int(crop_size[1])


def _foreground_probability(logits: torch.Tensor, foreground_channel: int) -> torch.Tensor:
    if logits.dim() != 4:
        raise ValueError(f"logits must be BCHW, got shape {tuple(logits.shape)}.")
    if logits.shape[1] == 1:
        return torch.sigmoid(logits[:, 0])
    if foreground_channel < 0 or foreground_channel >= logits.shape[1]:
        raise ValueError(
            f"foreground_channel={foreground_channel} is invalid for logits with "
            f"{logits.shape[1]} channels."
        )
    return torch.softmax(logits, dim=1)[:, foreground_channel]


def _boxes_from_binary_mask(
    mask: np.ndarray,
    min_area: int,
    margin_ratio: float,
    height: int,
    width: int,
) -> List[Tuple[int, int, int, int]]:
    """Convert one binary prediction mask into instance boxes.

    The connected-component operation is intentionally outside the gradient
    graph. Boxes are geometry only; the network learns from the stitched logits.
    """
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes: List[Tuple[int, int, int, int]] = []
    for label_idx in range(1, n_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0_raw = int(stats[label_idx, cv2.CC_STAT_LEFT])
        y0_raw = int(stats[label_idx, cv2.CC_STAT_TOP])
        w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
        margin = int(round(max(h, w) * margin_ratio))
        y0 = max(0, y0_raw - margin)
        x0 = max(0, x0_raw - margin)
        y1 = min(height, y0_raw + h + margin)
        x1 = min(width, x0_raw + w + margin)
        if y1 > y0 and x1 > x0:
            boxes.append((y0, x0, y1, x1))
    return boxes


def _flatten_boxes(boxes: Sequence[torch.Tensor], device: torch.device) -> torch.Tensor:
    rows = []
    for batch_idx, batch_boxes in enumerate(boxes):
        if batch_boxes.numel() == 0:
            continue
        batch_col = torch.full(
            (batch_boxes.shape[0], 1),
            float(batch_idx),
            dtype=batch_boxes.dtype,
            device=batch_boxes.device,
        )
        rows.append(torch.cat([batch_col, batch_boxes], dim=1))
    if not rows:
        return torch.empty((0, 5), dtype=torch.float32, device=device)
    return torch.cat(rows, dim=0).to(device=device, dtype=torch.float32)


def _roi_grid(
    boxes_yxyx: torch.Tensor,
    output_size: Tuple[int, int],
    reference_size: Tuple[int, int],
) -> torch.Tensor:
    """Build a grid_sample grid for boxes in full-logits coordinates.

    The same normalized grid can sample tensors with different spatial sizes.
    That is how a bbox from 256x256 logits can crop both H/2 low-level features
    and H head features at aligned image locations.
    """
    crop_h, crop_w = int(output_size[0]), int(output_size[1])
    ref_h, ref_w = int(reference_size[0]), int(reference_size[1])
    if ref_h <= 1 or ref_w <= 1:
        raise ValueError(f"reference_size must be larger than 1 pixel, got {reference_size}.")

    y0, x0, y1, x1 = boxes_yxyx.unbind(dim=1)
    y1 = torch.maximum(y1 - 1.0, y0)
    x1 = torch.maximum(x1 - 1.0, x0)
    ys = torch.linspace(0.0, 1.0, crop_h, device=boxes_yxyx.device, dtype=boxes_yxyx.dtype)
    xs = torch.linspace(0.0, 1.0, crop_w, device=boxes_yxyx.device, dtype=boxes_yxyx.dtype)
    yy = y0[:, None] * (1.0 - ys[None, :]) + y1[:, None] * ys[None, :]
    xx = x0[:, None] * (1.0 - xs[None, :]) + x1[:, None] * xs[None, :]
    yy = yy[:, :, None].expand(-1, crop_h, crop_w)
    xx = xx[:, None, :].expand(-1, crop_h, crop_w)
    grid_x = (2.0 * xx / float(ref_w - 1)) - 1.0
    grid_y = (2.0 * yy / float(ref_h - 1)) - 1.0
    return torch.stack([grid_x, grid_y], dim=-1)


def _sample_rois(
    source: torch.Tensor,
    boxes_batched: torch.Tensor,
    crop_size: Tuple[int, int],
    reference_size: Tuple[int, int],
) -> torch.Tensor:
    """Bilinearly crop all boxes from a feature/logit tensor."""
    if boxes_batched.numel() == 0:
        return source.new_zeros((0, source.shape[1], crop_size[0], crop_size[1]))
    batch_idx = boxes_batched[:, 0].long()
    source_per_box = source[batch_idx]
    grid = _roi_grid(boxes_batched[:, 1:], crop_size, reference_size)
    return F.grid_sample(
        source_per_box,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )


class MedNeXtLiteBlock(nn.Module):
    """DWConv + 1×1 扩展/压缩 + GroupNorm + 残差。"""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion_ratio: int = 2,
        kernel_size: int = 3,
        norm_groups: int = 8,
    ):
        super().__init__()

        hidden_channels = in_channels * expansion_ratio
        padding = kernel_size // 2

        self.dw_conv = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.norm = nn.GroupNorm(
            _valid_num_groups(in_channels, norm_groups),
            in_channels,
        )
        self.expand = nn.Conv2d(
            in_channels, hidden_channels,
            kernel_size=1,
            bias=False,
        )
        self.act = nn.GELU()
        self.project = nn.Conv2d(
            hidden_channels, out_channels,
            kernel_size=1,
            bias=False,
        )

        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.GroupNorm(
                    _valid_num_groups(out_channels, norm_groups),
                    out_channels,
                ),
            )
        )

    def forward(self, x):
        identity = self.shortcut(x)

        x = self.dw_conv(x)
        x = self.norm(x)
        x = self.expand(x)
        x = self.act(x)
        x = self.project(x)

        return x + identity

class ConvGNAct(nn.Module):
    """Conv2d followed by GroupNorm and GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        kernel_size = int(kernel_size)
        if kernel_size <= 0 or kernel_size % 2 != 1:
            raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}.")
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(
                int(in_channels),
                int(out_channels),
                kernel_size=kernel_size,
                stride=int(stride),
                padding=padding,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=_valid_num_groups(int(out_channels), norm_groups),
                num_channels=int(out_channels),
            ),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class TransposeConvGNAct(nn.Module):
    """ConvTranspose2d upsampling followed by GroupNorm and GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_groups: int = 8,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                int(in_channels),
                int(out_channels),
                kernel_size=2,
                stride=2,
                bias=False,
            ),
            nn.GroupNorm(
                num_groups=_valid_num_groups(int(out_channels), norm_groups),
                num_channels=int(out_channels),
            ),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DownsampleFeatureBranch(nn.Module):
    """ROI 特征的轻量残差下采样支路。"""

    def __init__(self, in_channels, hidden_channels, norm_groups=8):
        super().__init__()

        branch_channels = 2 * hidden_channels

        self.block = nn.Sequential(
            MedNeXtLiteBlock(
                in_channels,
                branch_channels,
                stride=2,
                expansion_ratio=2,
                kernel_size=3,
                norm_groups=norm_groups,
            ),
            MedNeXtLiteBlock(
                branch_channels,
                branch_channels,
                stride=1,
                expansion_ratio=2,
                kernel_size=3,
                norm_groups=norm_groups,
            ),
        )
        self.out_channels = branch_channels

    def forward(self, x):
        return self.block(x)
    

class FuseUpsampleBlock(nn.Module):
    """双分支融合、轻量残差处理、转置卷积上采样。"""

    def __init__(self, in_channels, hidden_channels, norm_groups=8):
        super().__init__()

        reduced_channels = in_channels // 2

        self.fuse = nn.Sequential(
            MedNeXtLiteBlock(
                in_channels,
                reduced_channels,
                stride=1,
                expansion_ratio=2,
                kernel_size=3,
                norm_groups=norm_groups,
            ),
            MedNeXtLiteBlock(
                reduced_channels,
                reduced_channels,
                stride=1,
                expansion_ratio=2,
                kernel_size=3,
                norm_groups=norm_groups,
            ),
        )

        self.up = nn.Sequential(
            nn.ConvTranspose2d(
                reduced_channels,
                hidden_channels,
                kernel_size=2,
                stride=2,
                bias=False,
            ),
            nn.GroupNorm(
                _valid_num_groups(hidden_channels, norm_groups),
                hidden_channels,
            ),
            nn.GELU(),
        )

        self.finish = MedNeXtLiteBlock(
            hidden_channels,
            hidden_channels,
            stride=1,
            expansion_ratio=2,
            kernel_size=3,
            norm_groups=norm_groups,
        )

    def forward(self, x):
        x = self.fuse(x)
        x = self.up(x)
        return self.finish(x)

ConvNormAct = ConvGNAct


def _conv_gn_act_params(
    in_channels: int,
    out_channels: int,
    kernel_size: int,
    include_norm: bool = True,
) -> int:
    total = int(in_channels) * int(out_channels) * int(kernel_size) * int(kernel_size)
    if include_norm:
        total += 2 * int(out_channels)
    return int(total)


def _branch_params(in_channels: int, hidden_channels: int, include_norm: bool = True) -> int:
    expanded = 2 * int(hidden_channels)
    return int(
        _conv_gn_act_params(in_channels, expanded, 1, include_norm)
        + _conv_gn_act_params(expanded, expanded, 3, include_norm)
        + _conv_gn_act_params(expanded, expanded, 5, include_norm)
    )


def _aspp_params(channels: int, rates: Sequence[int], include_norm: bool = True) -> int:
    channels = int(channels)
    num_rates = len(tuple(rates))
    total = channels * channels * (num_rates * 10 + 3)
    if include_norm:
        total += 2 * channels * (num_rates + 3)
    return int(total)


def _fuse_params(hidden_channels: int, include_norm: bool = True) -> int:
    hidden = int(hidden_channels)
    branch_channels = 2 * hidden
    in_channels = 2 * branch_channels
    reduced = in_channels // 2
    transposed = reduced * hidden * 2 * 2 + (2 * hidden if include_norm else 0)
    return int(
        _aspp_params(in_channels, FUSE_ASPP_RATES, include_norm)
        + _conv_gn_act_params(in_channels, reduced, 1, include_norm)
        + _conv_gn_act_params(reduced, reduced, 5, include_norm)
        + transposed
        + _conv_gn_act_params(hidden, hidden, 3, include_norm)
    )


def estimate_feature_mask_polish_params(
    num_classes: int,
    feature_channels: Sequence[int],
    hidden_channels: int = 16,
    kernel_size: int = 3,
    include_norm: bool = True,
    output_mode: str = "delta_logits",
) -> int:
    """Estimate parameters for the two-feature ROI polish head."""
    if len(feature_channels) != 2:
        raise ValueError(f"feature_channels must contain [low_channels, head_channels], got {feature_channels}.")
    low_c, head_c = [int(c) for c in feature_channels]
    n_cls = int(num_classes)
    hidden = int(hidden_channels)
    del kernel_size
    branch = _branch_params(low_c, hidden, include_norm)
    branch += _branch_params(head_c, hidden, include_norm)
    fuse = _fuse_params(hidden, include_norm)
    head = hidden * n_cls + n_cls
    scale = 1 if str(output_mode).lower() == "delta_logits" else 0
    return int(branch + fuse + head + scale)


def estimate_feature_mask_polish_macs(
    spatial_size: SpatialSize,
    num_classes: int,
    feature_channels: Sequence[int],
    hidden_channels: int = 16,
    kernel_size: int = 3,
) -> int:
    """Estimate MACs for one instance crop."""
    if len(feature_channels) != 2:
        raise ValueError(f"feature_channels must contain [low_channels, head_channels], got {feature_channels}.")
    crop_h, crop_w = _resolve_crop_size(spatial_size, (1, 1))
    low_c, head_c = [int(c) for c in feature_channels]
    n_cls = int(num_classes)
    hidden = int(hidden_channels)
    del kernel_size
    down_h = (crop_h + 1) // 2
    down_w = (crop_w + 1) // 2
    expanded = 2 * hidden
    concat_c = 2 * expanded
    reduced = concat_c // 2
    num_aspp_rates = len(FUSE_ASPP_RATES)
    aspp_macs = (
        down_h * down_w * concat_c * concat_c * (num_aspp_rates * 10 + 3)
        + concat_c * concat_c
    )
    branch_macs = (
        crop_h * crop_w * low_c * expanded
        + down_h * down_w * expanded * expanded * 3 * 3
        + down_h * down_w * expanded * expanded * 5 * 5
        + crop_h * crop_w * head_c * expanded
        + down_h * down_w * expanded * expanded * 3 * 3
        + down_h * down_w * expanded * expanded * 5 * 5
    )
    fuse_macs = (
        down_h * down_w * concat_c * reduced
        + aspp_macs
        + down_h * down_w * reduced * reduced * 5 * 5
        + down_h * down_w * reduced * hidden * 2 * 2
        + crop_h * crop_w * hidden * hidden * 3 * 3
    )
    head_macs = crop_h * crop_w * hidden * n_cls
    return int(branch_macs + fuse_macs + head_macs)


class FeatureGuidedMaskPolishExpert(nn.Module):
    """One independent FGLR ROI prediction head used by the MoE refiner."""

    def __init__(
        self,
        num_classes: int,
        feature_channels: Sequence[int],
        hidden_channels: int,
        norm_groups: int,
    ) -> None:
        super().__init__()
        low_channels, head_channels = [int(v) for v in feature_channels]
        self.low_branch = DownsampleFeatureBranch(low_channels, hidden_channels, norm_groups=norm_groups)
        self.head_branch = DownsampleFeatureBranch(head_channels, hidden_channels, norm_groups=norm_groups)
        branch_channels = 2 * int(hidden_channels)
        self.fuse = FuseUpsampleBlock(2 * branch_channels, hidden_channels, norm_groups=norm_groups)
        self.mask_head = nn.Conv2d(int(hidden_channels), int(num_classes), kernel_size=1)

    def forward(self, low_crop: torch.Tensor, head_crop: torch.Tensor) -> torch.Tensor:
        low_state = self.low_branch(low_crop)
        head_state = self.head_branch(head_crop)
        fused = self.fuse(torch.cat([low_state, head_state], dim=1))
        if fused.shape[-2:] != low_crop.shape[-2:]:
            fused = F.interpolate(fused, size=low_crop.shape[-2:], mode="bilinear", align_corners=True)
        return self.mask_head(fused)


class Top1FGLRRouter(nn.Module):
    """DWConv + pointwise-conv + GAP + MLP router for ROI-level Top-1 MoE."""

    def __init__(
        self,
        in_channels: int,
        router_channels: int,
        hidden_channels: int,
        num_experts: int,
        norm_groups: int,
    ) -> None:
        super().__init__()
        in_channels = int(in_channels)
        router_channels = int(router_channels)
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels, bias=False),
            nn.GroupNorm(_valid_num_groups(in_channels, norm_groups), in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, router_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_valid_num_groups(router_channels, norm_groups), router_channels),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
        )
        self.mlp = nn.Sequential(
            nn.Linear(router_channels, int(hidden_channels)),
            nn.GELU(),
            nn.Linear(int(hidden_channels), int(num_experts)),
        )

    def forward(self, low_crop: torch.Tensor, head_crop: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.features(torch.cat([low_crop, head_crop], dim=1)))


class FeatureGuidedMaskPolishRefiner(nn.Module):
    """Refine predicted instance ROIs using low-level and head-level features.

    ``features`` must contain exactly two tensors:
      1. low-level feature from the first image feature stage;
      2. head feature immediately before the final 1x1 segmentation head.
    """

    def __init__(
        self,
        num_classes: int,
        feature_channels: Sequence[int],
        crop_size: SpatialSize = "input",
        hidden_channels: int = 16,
        kernel_size: int = 3,
        threshold: float = 0.5,
        min_area: int = 16,
        margin_ratio: float = 0.15,
        overlap_mode: str = "mean",
        instance_batch_size: int = 16,
        foreground_channel: int = 1,
        allow_feature_gradients: bool = True,
        use_checkpoint: bool = True,
        output_mode: str = "delta_logits",
        norm_groups: int = 8,
        residual_scale_init: float = 0.1,
        zero_init_output: bool = True,
        return_stage_logits: bool = False,
        moe_num_experts: int = 1,
        moe_router_channels: int = 32,
        moe_router_hidden_channels: int = 64,
        moe_temperature: float = 1.0,
        moe_router_jitter: float = 0.0,
    ) -> None:
        super().__init__()
        if len(feature_channels) != 2:
            raise ValueError(
                "FeatureGuidedMaskPolishRefiner expects exactly two feature channels: "
                f"[low_level_channels, head_feature_channels], got {feature_channels}."
            )
        self.num_classes = int(num_classes)
        self.feature_channels = [int(feature_channels[0]), int(feature_channels[1])]
        self.crop_size = crop_size
        self.hidden_channels = int(hidden_channels)
        self.kernel_size = int(kernel_size)
        self.threshold = float(threshold)
        self.min_area = int(min_area)
        self.margin_ratio = float(margin_ratio)
        self.overlap_mode = str(overlap_mode).lower()
        self.instance_batch_size = max(int(instance_batch_size), 1)
        self.foreground_channel = int(foreground_channel)
        self.allow_feature_gradients = bool(allow_feature_gradients)
        self.use_checkpoint = bool(use_checkpoint)
        self.output_mode = str(output_mode).lower()
        self.return_stage_logits = bool(return_stage_logits)
        self.moe_num_experts = int(moe_num_experts)
        self.moe_temperature = float(moe_temperature)
        self.moe_router_jitter = float(moe_router_jitter)

        if self.num_classes <= 0:
            raise ValueError(f"num_classes must be positive, got {num_classes}.")
        if self.hidden_channels <= 0:
            raise ValueError(f"hidden_channels must be positive, got {hidden_channels}.")
        if self.moe_num_experts <= 0:
            raise ValueError(f"moe_num_experts must be positive, got {moe_num_experts}.")
        if self.moe_temperature <= 0:
            raise ValueError(f"moe_temperature must be positive, got {moe_temperature}.")
        if self.overlap_mode != "mean":
            raise ValueError(f"Unsupported overlap_mode={overlap_mode!r}; only 'mean' is implemented.")
        if self.output_mode not in {"delta_logits", "direct_logits"}:
            raise ValueError(
                f"Unsupported output_mode={output_mode!r}; use 'delta_logits' or 'direct_logits'."
            )

        self.experts = nn.ModuleList([
            FeatureGuidedMaskPolishExpert(
                num_classes=self.num_classes,
                feature_channels=self.feature_channels,
                hidden_channels=self.hidden_channels,
                norm_groups=norm_groups,
            )
            for _ in range(self.moe_num_experts)
        ])
        self.router = (
            Top1FGLRRouter(
                in_channels=sum(self.feature_channels),
                router_channels=moe_router_channels,
                hidden_channels=moe_router_hidden_channels,
                num_experts=self.moe_num_experts,
                norm_groups=norm_groups,
            )
            if self.moe_num_experts > 1 else None
        )
        if self.output_mode == "delta_logits":
            self.residual_scale = nn.Parameter(
                torch.tensor(float(residual_scale_init), dtype=torch.float32)
            )
        else:
            self.register_buffer(
                "residual_scale",
                torch.tensor(float(residual_scale_init), dtype=torch.float32),
                persistent=False,
            )
        # Zero-init makes delta_logits mode start as identity:
        # refined_logits == base_logits before the refiner learns anything.
        if zero_init_output:
            for expert in self.experts:
                nn.init.zeros_(expert.mask_head.weight)
                if expert.mask_head.bias is not None:
                    nn.init.zeros_(expert.mask_head.bias)

    @torch.no_grad()
    def extract_instance_boxes(self, logits: torch.Tensor) -> List[torch.Tensor]:
        """Extract all predicted foreground connected-component boxes per image."""
        probs = _foreground_probability(logits.detach().float(), self.foreground_channel)
        binary = (probs >= self.threshold).to(torch.uint8).cpu().numpy()
        height, width = int(logits.shape[-2]), int(logits.shape[-1])
        boxes: List[torch.Tensor] = []
        for sample_mask in binary:
            sample_boxes = _boxes_from_binary_mask(
                sample_mask,
                min_area=self.min_area,
                margin_ratio=self.margin_ratio,
                height=height,
                width=width,
            )
            if sample_boxes:
                boxes.append(torch.tensor(sample_boxes, dtype=torch.float32, device=logits.device))
            else:
                boxes.append(torch.empty((0, 4), dtype=torch.float32, device=logits.device))
        return boxes

    def forward(
        self,
        logits: torch.Tensor,
        features: Sequence[torch.Tensor],
    ) -> FeatureMaskPolishOutput:
        self._check_inputs(logits, features)
        reference_size = (int(logits.shape[-2]), int(logits.shape[-1]))
        crop_hw = _resolve_crop_size(self.crop_size, reference_size)

        # Step 1: turn base logits into predicted instance boxes.
        # This uses threshold + connected components and does not carry gradients.
        instance_boxes = self.extract_instance_boxes(logits)
        boxes_batched = _flatten_boxes(instance_boxes, logits.device)

        if boxes_batched.numel() == 0:
            # No foreground prediction means there is no ROI to polish.
            # Keep a zero dependency on parameters for DDP/no-unused-param safety.
            refined_logits = logits + self._zero_parameter_dependency(logits)
            return FeatureMaskPolishOutput(
                refined_logits=refined_logits,
                delta_logits=torch.zeros_like(logits),
                instance_boxes=instance_boxes,
                stage_logits=[],
                moe_balance_loss=logits.new_zeros(()),
                moe_expert_load=logits.new_zeros((self.moe_num_experts,)),
                moe_expert_importance=logits.new_zeros((self.moe_num_experts,)),
            )

        low_feature, head_feature = list(features)
        if not self.allow_feature_gradients:
            low_feature = low_feature.detach()
            head_feature = head_feature.detach()

        # Step 2: crop the same predicted boxes from both feature maps.
        # instance_batch_size only chunks ROIs for memory; it must not affect math.
        crop_outputs = []
        router_prob_chunks = []
        router_assignment_chunks = []
        for start in range(0, boxes_batched.shape[0], self.instance_batch_size):
            end = min(start + self.instance_batch_size, boxes_batched.shape[0])
            box_chunk = boxes_batched[start:end]
            low_crop = _sample_rois(low_feature, box_chunk, crop_hw, reference_size)
            head_crop = _sample_rois(head_feature, box_chunk, crop_hw, reference_size)

            # Step 3: predict one crop-level mask/logit correction per ROI.
            crop_logits_chunk, probs_chunk, assignments_chunk = self._predict_crop_with_optional_checkpoint(
                low_crop, head_crop,
            )
            crop_outputs.append(crop_logits_chunk)
            router_prob_chunks.append(probs_chunk)
            router_assignment_chunks.append(assignments_chunk)
        crop_logits = torch.cat(crop_outputs, dim=0)
        router_probs = torch.cat(router_prob_chunks, dim=0)
        router_assignments = torch.cat(router_assignment_chunks, dim=0)
        expert_importance = router_probs.mean(dim=0)
        expert_load = router_assignments.mean(dim=0)
        # Switch-style importance/load balancing. It is zero when all experts
        # receive equal traffic, and approaches E-1 under a single-expert collapse.
        moe_balance_loss = self.moe_num_experts * (expert_importance * expert_load.detach()).sum() - 1.0

        # Step 4: use the ROI output either as a residual delta or as direct
        # replacement logits inside each box.
        if self.output_mode == "delta_logits":
            crop_delta = self.residual_scale.to(crop_logits.dtype) * crop_logits
            refined_logits, delta_logits = self._stitch_delta(logits, boxes_batched, crop_delta)
        else:
            refined_logits = self._stitch_direct(logits, boxes_batched, crop_logits)
            delta_logits = refined_logits - logits

        return FeatureMaskPolishOutput(
            refined_logits=refined_logits,
            delta_logits=delta_logits,
            instance_boxes=instance_boxes,
            stage_logits=[refined_logits] if self.return_stage_logits else [],
            moe_balance_loss=moe_balance_loss,
            moe_expert_load=expert_load.detach(),
            moe_expert_importance=expert_importance.detach(),
        )

    def _predict_crop_with_optional_checkpoint(
        self,
        low_crop: torch.Tensor,
        head_crop: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the ROI head with checkpointing during training.

        ROI crops can be large because crop_size defaults to the input size.
        Checkpointing keeps ROI-head peak memory close to input/output tensors
        and recomputes intermediate conv activations during backward.
        """
        if not self.training or not self.use_checkpoint:
            return self._predict_crop(low_crop, head_crop)
        if not (low_crop.requires_grad or head_crop.requires_grad):
            return self._predict_crop(low_crop, head_crop)
        try:
            return checkpoint(self._predict_crop, low_crop, head_crop, use_reentrant=False)
        except TypeError:
            return checkpoint(self._predict_crop, low_crop, head_crop)

    def _predict_crop(
        self,
        low_crop: torch.Tensor,
        head_crop: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route each ROI to one expert and return logits, probabilities, and load.

        Only the selected expert runs for each ROI. The straight-through scale is
        exactly one in the forward pass, but supplies a useful segmentation-loss
        gradient to the router in addition to the load-balancing objective.
        """
        batch_size = low_crop.shape[0]
        if self.router is None:
            probs = low_crop.new_ones((batch_size, 1))
            assignments = probs
            return self.experts[0](low_crop, head_crop), probs, assignments

        router_logits = self.router(low_crop, head_crop)
        if self.training and self.moe_router_jitter > 0:
            router_logits = router_logits + torch.randn_like(router_logits) * self.moe_router_jitter
        probs = torch.softmax(router_logits / self.moe_temperature, dim=1)
        expert_ids = probs.argmax(dim=1)
        assignments = F.one_hot(expert_ids, num_classes=self.moe_num_experts).to(dtype=probs.dtype)

        crop_logits = low_crop.new_zeros(
            (batch_size, self.num_classes, low_crop.shape[-2], low_crop.shape[-1])
        )
        for expert_idx, expert in enumerate(self.experts):
            roi_indices = torch.nonzero(expert_ids == expert_idx, as_tuple=False).flatten()
            if roi_indices.numel() == 0:
                continue
            expert_logits = expert(low_crop.index_select(0, roi_indices), head_crop.index_select(0, roi_indices))
            selected_probs = probs.index_select(0, roi_indices)[:, expert_idx]
            # Forward value is 1; backward behaves as the selected soft route.
            straight_through_scale = 1.0 + selected_probs - selected_probs.detach()
            crop_logits.index_copy_(0, roi_indices, expert_logits * straight_through_scale[:, None, None, None])
        # Top-1 routing intentionally skips non-selected experts. Attach all
        # parameters through a zero-valued path so DDP still receives a (zero)
        # gradient for each expert on every rank and step.
        crop_logits = crop_logits + self._zero_parameter_dependency(crop_logits)
        return crop_logits, probs, assignments

    def _check_inputs(self, logits: torch.Tensor, features: Sequence[torch.Tensor]) -> None:
        if logits.dim() != 4:
            raise ValueError(f"logits must be BCHW, got shape {tuple(logits.shape)}.")
        if logits.shape[1] != self.num_classes:
            raise ValueError(f"Expected logits with {self.num_classes} channels, got {logits.shape[1]}.")
        if len(features) != 2:
            raise ValueError(
                "FeatureGuidedMaskPolishRefiner expects exactly two features: "
                "[low_level_feature, head_feature]."
            )
        for idx, (feature, channels) in enumerate(zip(features, self.feature_channels)):
            if feature.dim() != 4:
                raise ValueError(f"features[{idx}] must be BCHW, got {tuple(feature.shape)}.")
            if feature.shape[0] != logits.shape[0]:
                raise ValueError(
                    f"features[{idx}] batch size {feature.shape[0]} does not match "
                    f"logits batch size {logits.shape[0]}."
                )
            if feature.shape[1] != channels:
                raise ValueError(
                    f"features[{idx}] expected {channels} channels, got {feature.shape[1]}."
                )

    def _zero_parameter_dependency(self, logits: torch.Tensor) -> torch.Tensor:
        """Return scalar zero that still touches all refiner parameters.

        Without this, batches with zero predicted instances can make DDP think
        the refiner parameters are unused.
        """
        zero = logits.new_zeros(())
        for param in self.parameters():
            zero = zero + param.sum().to(dtype=logits.dtype) * 0.0
        return zero

    def _stitch_delta(
        self,
        base_logits: torch.Tensor,
        boxes_batched: torch.Tensor,
        delta_crops: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Stitch crop deltas and add them to the original full logits."""
        delta_full = self._stitch_crops(base_logits, boxes_batched, delta_crops, default=None)
        return base_logits + delta_full, delta_full

    def _stitch_direct(
        self,
        base_logits: torch.Tensor,
        boxes_batched: torch.Tensor,
        crop_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Stitch direct crop logits; outside predicted boxes keep base logits."""
        return self._stitch_crops(base_logits, boxes_batched, crop_logits, default=base_logits)

    def _stitch_crops(
        self,
        base_logits: torch.Tensor,
        boxes_batched: torch.Tensor,
        crop_values: torch.Tensor,
        default: torch.Tensor | None,
    ) -> torch.Tensor:
        """Resize crop outputs back to bbox size and merge overlaps by mean."""
        full = torch.zeros_like(base_logits)
        count = base_logits.new_zeros(
            (base_logits.shape[0], 1, base_logits.shape[-2], base_logits.shape[-1])
        )
        boxes_int = boxes_batched.round().long()
        for crop_idx in range(boxes_int.shape[0]):
            b, y0, x0, y1, x1 = boxes_int[crop_idx].tolist()
            y0 = max(0, min(y0, base_logits.shape[-2]))
            y1 = max(0, min(y1, base_logits.shape[-2]))
            x0 = max(0, min(x0, base_logits.shape[-1]))
            x1 = max(0, min(x1, base_logits.shape[-1]))
            if y1 <= y0 or x1 <= x0:
                continue
            # The ROI head works on a fixed crop size; here we resize each ROI
            # prediction back to its original bbox size before writing it back.
            patch = F.interpolate(
                crop_values[crop_idx : crop_idx + 1],
                size=(y1 - y0, x1 - x0),
                mode="bilinear",
                align_corners=True,
            )[0]
            full[b, :, y0:y1, x0:x1] += patch
            count[b, :, y0:y1, x0:x1] += 1.0
        has_value = count > 0
        # Mean fusion for overlapping boxes.
        full = full / count.clamp_min(1.0)
        if default is not None:
            # direct_logits mode: pixels outside all boxes keep base logits.
            full = torch.where(has_value.expand_as(full), full, default)
        return full

    def estimate_macs(self, spatial_size: SpatialSize) -> int:
        return estimate_feature_mask_polish_macs(
            spatial_size=spatial_size,
            num_classes=self.num_classes,
            feature_channels=self.feature_channels,
            hidden_channels=self.hidden_channels,
            kernel_size=self.kernel_size,
        )


__all__ = [
    "ConvNormAct",
    "ConvGNAct",
    "DownsampleFeatureBranch",
    "FeatureGuidedMaskPolishRefiner",
    "FeatureMaskPolishOutput",
    "FuseUpsampleBlock",
    "TransposeConvGNAct",
    "estimate_feature_mask_polish_macs",
    "estimate_feature_mask_polish_params",
]
