"""Grad-CAM and Layer-CAM from one decoder activation gradient."""

import torch


def dual_cam_maps(features, coarse_logits, foreground_channel=1, eps=1e-6):
    score = coarse_logits[:, foreground_channel].float().sum()
    gradients, = torch.autograd.grad(score, features, retain_graph=True)
    gradients = gradients.detach().float()
    if not torch.isfinite(gradients).all():
        raise RuntimeError("CAM gradients contain non-finite values.")
    features = features.float()

    maps = []
    for weights in (gradients.mean((2, 3), keepdim=True), gradients.relu()):
        response = (features * weights).sum(1, keepdim=True).relu()
        low = response.amin((2, 3), keepdim=True)
        high = response.amax((2, 3), keepdim=True)
        maps.append((response - low) / (high - low + eps))
    return maps[0], maps[1]
