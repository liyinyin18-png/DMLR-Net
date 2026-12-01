"""Local refinement using shared shallow and decoder features."""

from collections.abc import Sequence

import cv2
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .DUnet import group_norm


class _ResidualBlock(nn.Module):
    """Depthwise convolution with channel expansion and a residual shortcut."""

    def __init__(self, in_channels, out_channels, stride=1, norm_groups=8):
        super().__init__()
        hidden = 2 * in_channels
        self.dw_conv = nn.Conv2d(
            in_channels, in_channels, 3, stride=stride, padding=1, groups=in_channels, bias=False
        )
        self.norm = group_norm(in_channels, norm_groups)
        self.expand = nn.Conv2d(in_channels, hidden, 1, bias=False)
        self.act = nn.GELU()
        self.project = nn.Conv2d(hidden, out_channels, 1, bias=False)
        self.shortcut = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                group_norm(out_channels, norm_groups),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.dw_conv(x)
        x = self.norm(x)
        x = self.expand(x)
        x = self.act(x)
        return self.project(x) + identity


class _CropBranch(nn.Module):
    def __init__(self, in_channels, out_channels, norm_groups):
        super().__init__()
        self.block = nn.Sequential(
            _ResidualBlock(in_channels, out_channels, stride=2, norm_groups=norm_groups),
            _ResidualBlock(out_channels, out_channels, norm_groups=norm_groups),
        )

    def forward(self, x):
        return self.block(x)


class _CropFusion(nn.Module):
    def __init__(self, branch_channels, hidden_channels, norm_groups):
        super().__init__()
        self.fuse = nn.Sequential(
            _ResidualBlock(2 * branch_channels, branch_channels, norm_groups=norm_groups),
            _ResidualBlock(branch_channels, branch_channels, norm_groups=norm_groups),
        )
        self.up = nn.Sequential(
            nn.ConvTranspose2d(branch_channels, hidden_channels, 2, stride=2, bias=False),
            group_norm(hidden_channels, norm_groups),
            nn.GELU(),
        )
        self.finish = _ResidualBlock(hidden_channels, hidden_channels, norm_groups=norm_groups)

    def forward(self, x):
        return self.finish(self.up(self.fuse(x)))


def _roi_grid(boxes, crop_size, image_size):
    """Use one normalized sampling grid for both feature maps."""
    crop_h, crop_w = crop_size
    image_h, image_w = image_size
    y0, x0, y1, x1 = boxes.unbind(dim=1)
    y1 = (y1 - 1).maximum(y0)
    x1 = (x1 - 1).maximum(x0)
    ys = torch.linspace(0, 1, crop_h, device=boxes.device, dtype=boxes.dtype)
    xs = torch.linspace(0, 1, crop_w, device=boxes.device, dtype=boxes.dtype)
    yy = y0[:, None] * (1 - ys) + y1[:, None] * ys
    xx = x0[:, None] * (1 - xs) + x1[:, None] * xs
    grid_x = 2 * xx[:, None, :].expand(-1, crop_h, crop_w) / (image_w - 1) - 1
    grid_y = 2 * yy[:, :, None].expand(-1, crop_h, crop_w) / (image_h - 1) - 1
    return torch.stack([grid_x, grid_y], dim=-1)


def _stitch(coarse, rows, crops):
    """Replace logits inside ROIs and average overlapping predictions."""
    full = torch.zeros_like(coarse)
    count = torch.zeros_like(coarse[:, :1])
    for index, (batch, y0, x0, y1, x1) in enumerate(rows):
        patch = F.interpolate(
            crops[index : index + 1], size=(y1 - y0, x1 - x0), mode="bilinear", align_corners=True
        )[0]
        full[batch, :, y0:y1, x0:x1] += patch
        count[batch, :, y0:y1, x0:x1] += 1
    return torch.where(count > 0, full / count.clamp_min(1), coarse)


class LAPIS(nn.Module):
    """Crop predicted ROIs, refine paired features, and stitch the logits."""

    def __init__(
        self,
        feature_channels: int,
        num_classes: int = 2,
        crop_size: int | str | Sequence[int] = 128,
        hidden_channels: int = 32,
        threshold: float = 0.5,
        min_area: int = 16,
        margin_ratio: float = 0.1,
        instance_batch_size: int = 16,
        foreground_channel: int = 1,
        allow_feature_gradients: bool = True,
        use_checkpoint: bool = True,
        norm_groups: int = 8,
    ):
        super().__init__()
        if crop_size != "input":
            if isinstance(crop_size, int):
                crop_size = (crop_size, crop_size)
            if isinstance(crop_size, str) or len(crop_size) != 2 or min(crop_size) < 1:
                raise ValueError("crop_size must be a positive integer, (height, width), or 'input'.")
        if not 0 <= foreground_channel < num_classes:
            raise ValueError("foreground_channel must identify an output class.")
        self.crop_size = crop_size
        self.threshold = threshold
        self.min_area = min_area
        self.margin_ratio = margin_ratio
        self.instance_batch_size = max(instance_batch_size, 1)
        self.foreground_channel = foreground_channel
        self.allow_feature_gradients = allow_feature_gradients
        self.use_checkpoint = use_checkpoint

        branch_channels = 2 * hidden_channels
        self.low_branch = _CropBranch(feature_channels, branch_channels, norm_groups)
        self.head_branch = _CropBranch(feature_channels, branch_channels, norm_groups)
        self.fuse = _CropFusion(branch_channels, hidden_channels, norm_groups)
        self.mask_head = nn.Conv2d(hidden_channels, num_classes, 1)
        nn.init.zeros_(self.mask_head.weight)
        nn.init.zeros_(self.mask_head.bias)

    @torch.no_grad()
    def _find_boxes(self, logits):
        height, width = logits.shape[-2:]
        scores = logits.float()
        foreground = scores[:, 0].sigmoid() if scores.shape[1] == 1 else scores.softmax(dim=1)[:, self.foreground_channel]
        binary_masks = (foreground >= self.threshold).to(torch.uint8).cpu().numpy()
        boxes_by_image = []
        for mask in binary_masks:
            _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            boxes = []
            for x, y, w, h, area in stats[1:].tolist():
                if area >= self.min_area:
                    margin = round(max(h, w) * self.margin_ratio)
                    y0, x0 = max(0, y - margin), max(0, x - margin)
                    y1, x1 = min(height, y + h + margin), min(width, x + w + margin)
                    if y1 > y0 and x1 > x0:
                        boxes.append((y0, x0, y1, x1))
            boxes_by_image.append(boxes)
        return boxes_by_image

    def keep_coarse(self, coarse):
        """Keep LAPIS parameters in the DDP graph during warmup or empty ROIs."""
        if not self.training or not torch.is_grad_enabled():
            return coarse
        zero = coarse.new_zeros(())
        for parameter in self.parameters():
            zero = zero + parameter.sum().to(coarse.dtype) * 0
        return coarse + zero

    def _refine_crops(self, shallow, decoder):
        features = torch.cat([self.low_branch(shallow), self.head_branch(decoder)], dim=1)
        features = self.fuse(features)
        if features.shape[-2:] != shallow.shape[-2:]:
            features = F.interpolate(
                features, size=shallow.shape[-2:], mode="bilinear", align_corners=True
            )
        return self.mask_head(features)

    def forward(self, coarse, shallow, decoder):
        boxes_by_image = self._find_boxes(coarse)
        rows = [(batch, *box) for batch, boxes in enumerate(boxes_by_image) for box in boxes]
        if not rows:
            return self.keep_coarse(coarse), boxes_by_image

        image_size = coarse.shape[-2:]
        crop_size = image_size if self.crop_size == "input" else self.crop_size
        if not self.allow_feature_gradients:
            shallow, decoder = shallow.detach(), decoder.detach()
        boxes = torch.tensor(rows, dtype=torch.float32, device=coarse.device)
        crop_logits = []
        for chunk in boxes.split(self.instance_batch_size):
            batch_indices = chunk[:, 0].long()
            grid = _roi_grid(chunk[:, 1:], crop_size, image_size)
            shallow_crop = F.grid_sample(shallow[batch_indices], grid, align_corners=True)
            decoder_crop = F.grid_sample(decoder[batch_indices], grid, align_corners=True)
            if self.training and self.use_checkpoint and (shallow_crop.requires_grad or decoder_crop.requires_grad):
                logits = checkpoint(self._refine_crops, shallow_crop, decoder_crop, use_reentrant=False)
            else:
                logits = self._refine_crops(shallow_crop, decoder_crop)
            crop_logits.append(logits)
        return _stitch(coarse, rows, torch.cat(crop_logits, dim=0)), boxes_by_image
