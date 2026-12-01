"""Train DMLR-Net on one cross-validation fold."""

import argparse
import math
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from data.pairs import fold_loaders
from nets.build import build_model, read_config, resolve_device
from nets.dual_cam import dual_cam_maps


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/dmlr_net.yaml")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--splits", required=True, type=Path)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--image-dir", default="images", help="Image folder relative to --data-root.")
    parser.add_argument("--mask-dir", default="masks", help="Mask folder relative to --data-root.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, help="Batch size per process.")
    parser.add_argument("--workers", type=int, help="DataLoader workers per process.")
    return parser.parse_args()


def soft_dice_loss(prediction, target, eps=1e-5):
    dims = (-2, -1)
    overlap = (prediction * target).sum(dims)
    total = prediction.sum(dims) + target.sum(dims)
    return 1 - ((2 * overlap + eps) / (total + eps)).mean()


def segmentation_loss(logits, masks, ce_weight):
    logits = logits.float()
    dice = soft_dice_loss(logits.softmax(dim=1)[:, 1], masks.float())
    return (1 - ce_weight) * dice + ce_weight * F.cross_entropy(logits, masks)


def cam_mask_loss(heatmap, target, eps):
    dice = soft_dice_loss(heatmap.clamp(0, 1), target, eps)
    bce = F.binary_cross_entropy(heatmap.clamp(eps, 1 - eps), target)
    return 0.5 * (dice + bce)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for images, masks in loader:
        prediction = model(images.to(device)).argmax(dim=1).bool()
        target = masks.to(device).bool()
        overlap = (prediction & target).sum((-2, -1))
        union = (prediction | target).sum((-2, -1))
        nonempty = union > 0
        overlap, union = overlap[nonempty].double(), union[nonempty].double()
        totals[0] += ((2 * overlap + 1e-5) / (overlap + union + 1e-5)).sum()
        totals[1] += ((overlap + 1e-5) / (union + 1e-5)).sum()
        totals[2] += nonempty.sum()
    if dist.is_initialized():
        dist.all_reduce(totals)
    return (totals[:2] / totals[2]).tolist()


def train(args, config, device, rank, world_size):
    options = config["training"]
    epochs = options["num_epochs"] if args.epochs is None else args.epochs
    if epochs < 1:
        raise ValueError("Training requires at least one epoch.")
    seed = options["seed"]
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    cv2.setNumThreads(0)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))

    train_loader, val_loader, sampler = fold_loaders(args, config, device, rank, world_size)
    model = build_model(config, device)
    network = DistributedDataParallel(model, device_ids=[device.index]) if world_size > 1 else model
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=options["initial_lr"], weight_decay=options["weight_decay"], eps=1e-5
    )
    warmup_epochs = options["warmup_epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(epochs - warmup_epochs, 1), eta_min=options["eta_min"]
    )
    if warmup_epochs:
        warmup = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: min((epoch + 1) / warmup_epochs, 1.0)
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, scheduler], milestones=[warmup_epochs]
        )

    ce_weight = options["loss_ce_weight"]
    cam_eps = options["cam_eps"]
    cam_targets = options["cam_targets"] if options["cam_total_alpha"] else []
    activations = {}
    for target in cam_targets:
        layer = target["layer"]
        model.get_submodule(layer).register_forward_hook(
            lambda module, inputs, output, key=layer: activations.__setitem__(key, output)
        )

    if rank == 0:
        print(f"Parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")
    best_dice = None
    for epoch in range(epochs):
        network.train()
        model.set_lapis_enabled(epoch >= options["lapis_start_epoch"])
        if sampler is not None:
            sampler.set_epoch(epoch)
        loss_total = torch.zeros(2, dtype=torch.float64, device=device)

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            activations.clear()
            output, coarse, _ = network(images, return_aux=True)
            if model.lapis_active:
                loss = options["base_loss_alpha"] * segmentation_loss(coarse, masks, ce_weight)
                loss = loss + options["lapis_loss_alpha"] * segmentation_loss(output, masks, ce_weight)
            else:
                loss = segmentation_loss(output, masks, ce_weight)
            for target in cam_targets:
                grad, layer = dual_cam_maps(
                    activations[target["layer"]], coarse, options["cam_foreground_channel"], cam_eps
                )
                reference = F.interpolate(masks[:, None].float(), size=grad.shape[-2:], mode="area")
                branch_loss = options["cam_grad_weight"] * cam_mask_loss(grad, reference, cam_eps)
                branch_loss = branch_loss + options["cam_layer_weight"] * cam_mask_loss(layer, reference, cam_eps)
                loss = loss + options["cam_total_alpha"] * target["weight"] * branch_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), options["grad_clip"])
            optimizer.step()
            loss_total[0] += loss.detach() * images.size(0)
            loss_total[1] += images.size(0)

        activations.clear()
        if world_size > 1:
            dist.all_reduce(loss_total)
        dice, iou = validate(model, val_loader, device)
        activations.clear()
        if rank == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | LAPIS={model.lapis_active} "
                f"| loss={loss_total[0].item() / loss_total[1].item():.5f} "
                f"| val Dice={dice:.4f} | val IoU={iou:.4f}", flush=True
            )
            if math.isfinite(dice) and (best_dice is None or dice - best_dice > options["min_delta"]):
                best_dice = dice
                checkpoint = args.output_dir / "checkpoint_best.pth"
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(
                    {"model_state": model.state_dict(), "epoch": epoch + 1, "fold": args.fold,
                     "val_dice": dice, "lapis_active": model.lapis_active},
                    temporary,
                )
                temporary.replace(checkpoint)
        scheduler.step()
    if rank == 0 and best_dice is None:
        raise ValueError("No validation sample had foreground in the prediction or reference.")


def main():
    args = parse_args()
    config = read_config(args.config)
    device = resolve_device(args.device)
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if device.type == "cuda":
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new training output directory: {args.output_dir}")
    if world_size > 1:
        if device.type != "cuda" or not sys.platform.startswith("linux"):
            raise RuntimeError("Distributed training requires CUDA and NCCL on Linux.")
        dist.init_process_group(backend="nccl")
    try:
        # The first collective ensures every rank has checked for an existing directory.
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            args.output_dir.mkdir(parents=True, exist_ok=False)
        train(args, config, device, rank, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
