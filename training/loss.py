"""Dice and cross-entropy losses for segmentation and CAM supervision."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SoftDiceLoss(nn.Module):
    """Soft Dice loss for multi-class segmentation.

    Args:
        smooth: Smoothing constant to avoid division by zero.
        apply_softmax: If True, apply softmax to logits before computing dice.
    """

    def __init__(self, smooth: float = 1e-5, apply_softmax: bool = True):
        super().__init__()
        self.smooth = smooth
        self.apply_softmax = apply_softmax

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute mean foreground soft Dice loss.

        Args:
            logits: (B, C, H, W) raw network output.
            targets: (B, H, W) integer class labels.

        Returns:
            Scalar loss averaged over foreground classes and batch.
        """
        logits = logits.float()
        num_classes = logits.shape[1]

        if self.apply_softmax:
            probs = torch.softmax(logits, dim=1)
        else:
            probs = logits

        # One-hot encode targets: (B, C, H, W)
        targets_one_hot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()

        # Flatten spatial dims
        probs_flat = probs.view(probs.shape[0], num_classes, -1)  # (B, C, N)
        targets_flat = targets_one_hot.view(targets_one_hot.shape[0], num_classes, -1)  # (B, C, N)

        intersection = (probs_flat * targets_flat).sum(dim=2)  # (B, C)
        union = probs_flat.sum(dim=2) + targets_flat.sum(dim=2)  # (B, C)

        dice_per_class = (2.0 * intersection + self.smooth) / (union + self.smooth)  # (B, C)

        # Exclude background (class 0) from loss, average over remaining classes and batch
        dice_fg = dice_per_class[:, 1:].mean()
        return 1.0 - dice_fg


class DiceCELoss(nn.Module):
    """Combined Dice + Cross-Entropy loss.

    Args:
        ce_weight: Weight for cross-entropy term. Dice weight = 1 - ce_weight.
        smooth: Smoothing for soft Dice.
        ignore_index: Ignored label index passed to CrossEntropyLoss.
    """

    def __init__(
        self,
        ce_weight: float = 0.5,
        smooth: float = 1e-5,
        ignore_index: int = -100,
        deterministic_ce: bool = False,
    ):
        super().__init__()
        self.dice_weight = 1.0 - ce_weight
        self.ce_weight = ce_weight
        self.dice = SoftDiceLoss(smooth=smooth)
        self.ce = (
            DeterministicCrossEntropy2D(ignore_index=ignore_index)
            if deterministic_ce
            else nn.CrossEntropyLoss(ignore_index=ignore_index)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute combined Dice + CE loss.

        Args:
            logits: (B, C, H, W) raw network output.
            targets: (B, H, W) integer class labels.

        Returns:
            Scalar combined loss.
        """
        logits = logits.float()
        return self.dice_weight * self.dice(logits, targets) + self.ce_weight * self.ce(logits, targets)


class DeterministicCrossEntropy2D(nn.Module):
    """Flattened 2D cross-entropy that avoids the CUDA nll_loss2d kernel path."""

    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute CE on flattened pixels with manual ignore-index masking."""
        if logits.dim() != 4 or targets.dim() != 3:
            raise ValueError(
                "DeterministicCrossEntropy2D expects logits=(B,C,H,W) and targets=(B,H,W). "
                f"Got logits={tuple(logits.shape)} targets={tuple(targets.shape)}."
            )

        flat_logits = logits.float().permute(0, 2, 3, 1).reshape(-1, logits.shape[1])
        flat_targets = targets.reshape(-1)
        valid_mask = flat_targets != self.ignore_index

        if not torch.any(valid_mask):
            return flat_logits.sum() * 0.0

        return F.cross_entropy(flat_logits[valid_mask], flat_targets[valid_mask], reduction="mean")


class SoftBinaryDiceLoss(nn.Module):
    """Soft Dice loss for single-channel CAM maps against binary masks."""

    def __init__(self, smooth: float = 1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, cam: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute soft Dice between CAM heatmaps and binary targets.

        Args:
            cam: (B, 1, H, W) or (B, H, W) CAM heatmap in [0, 1].
            targets: (B, 1, H, W) or (B, H, W) binary mask.

        Returns:
            Scalar Dice loss.
        """
        if cam.dim() == 3:
            cam = cam.unsqueeze(1)
        if targets.dim() == 3:
            targets = targets.unsqueeze(1)

        cam = cam.float().clamp(0.0, 1.0)
        targets = targets.float().clamp(0.0, 1.0)

        dims = tuple(range(2, cam.dim()))
        intersection = (cam * targets).sum(dim=dims)
        union = cam.sum(dim=dims) + targets.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


def mask_to_foreground(mask: torch.Tensor) -> torch.Tensor:
    """Convert an integer label mask to a binary foreground mask."""
    if mask.dim() == 4 and mask.shape[1] == 1:
        mask = mask[:, 0]
    return (mask > 0).float().unsqueeze(1)


def normalize_cam(cam: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normalize a CAM tensor to [0, 1] per sample."""
    if cam.dim() == 3:
        cam = cam.unsqueeze(1)
    cam = cam.float()
    dims = tuple(range(2, cam.dim()))
    cam_min = cam.amin(dim=dims, keepdim=True)
    cam_max = cam.amax(dim=dims, keepdim=True)
    return (cam - cam_min) / (cam_max - cam_min + eps)


def resize_cam(cam: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Resize CAM heatmaps to a target spatial size using bilinear sampling."""
    if cam.dim() == 3:
        cam = cam.unsqueeze(1)
    return F.interpolate(cam, size=size, mode="bilinear", align_corners=False)
