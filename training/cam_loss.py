"""CAM heatmap generation and mask-supervision loss."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.loss import (
    SoftBinaryDiceLoss,
    mask_to_foreground,
    normalize_cam,
)


class CAMLoss(nn.Module):
    """Generate Grad-CAM/Layer-CAM heatmaps, then supervise them with mask loss."""

    def __init__(self, smooth: float = 1e-6, foreground_channel: int = 1):
        super().__init__()
        self.eps = float(smooth)
        self.foreground_channel = int(foreground_channel)
        self.mask_loss = SoftBinaryDiceLoss(smooth=self.eps)

    def dual_cam_loss(
        self,
        activation: torch.Tensor,
        outputs,
        masks: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return Grad-CAM and Layer-CAM losses from one activation gradient."""
        grad_cam, layer_cam = self.dual_cam_heatmaps(activation, outputs)
        target = F.interpolate(
            mask_to_foreground(masks),
            size=grad_cam.shape[-2:],
            mode="area",
        ).clamp(0.0, 1.0)
        return self._soft_mask_loss(grad_cam, target), self._soft_mask_loss(layer_cam, target)

    def dual_cam_heatmaps(
        self,
        activation: torch.Tensor,
        outputs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized heatmaps at the DMLR-Net decoder layer's resolution."""
        score = self._foreground_logit(outputs).sum()
        grads = self._activation_grads(score, activation)
        activation = activation.float()
        grads = grads.float()
        if activation.dim() != 4 or activation.shape != grads.shape:
            raise RuntimeError(
                "CAM activation and gradient must be matching 4D tensors, got "
                f"activation={tuple(activation.shape)}, grads={tuple(grads.shape)}."
            )

        grad_weights = grads.mean(dim=(2, 3), keepdim=True).detach()
        grad_cam = torch.relu((grad_weights * activation).sum(dim=1, keepdim=True))
        grad_cam = normalize_cam(grad_cam, eps=self.eps)

        layer_weights = torch.relu(grads).detach()
        layer_cam = torch.relu((layer_weights * activation).sum(dim=1, keepdim=True))
        layer_cam = normalize_cam(layer_cam, eps=self.eps)

        return grad_cam, layer_cam

    def _foreground_logit(self, outputs) -> torch.Tensor:
        """Return the foreground logit map used by CAM.

        For the repo's binary segmentation setup, channel 0 is background and
        channel 1 is foreground. A single-channel model is treated as directly
        predicting foreground logits.
        """
        logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        if logits.shape[1] == 1:
            return logits[:, 0].float()
        if self.foreground_channel >= logits.shape[1]:
            raise ValueError(
                "foreground_channel is outside the model output channels: "
                f"{self.foreground_channel} >= {logits.shape[1]}."
            )
        return logits[:, self.foreground_channel].float()

    def _activation_grads(self, score: torch.Tensor, activation: torch.Tensor) -> torch.Tensor:
        grads = torch.autograd.grad(
            score,
            activation,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )[0]
        if grads is None:
            raise RuntimeError(
                "CAM target score is not connected to the captured activation. "
                "Check training.cam_targets in the model configuration."
            )
        if not torch.isfinite(grads).all():
            raise RuntimeError("CAM activation gradients contain non-finite values.")
        return grads

    def _soft_mask_loss(self, heatmap: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Dice + BCE against an area-downsampled soft foreground mask."""
        dice = self.mask_loss(heatmap, target)
        bce = F.binary_cross_entropy(
            heatmap.clamp(self.eps, 1.0 - self.eps),
            target,
        )
        return 0.5 * dice + 0.5 * bce
