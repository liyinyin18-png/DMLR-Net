"""Train DMLR-Net on one cross-validation fold."""

import argparse
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler, Subset, get_worker_info

from data.pairs import SegmentationPairs, paired_fold
from data.transforms import get_train_transforms, get_val_transforms
from nets.build import build_model, read_config, resolve_device
from training.cam_loss import CAMLoss
from training.loss import DiceCELoss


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


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)
    cv2.setNumThreads(0)
    dataset = get_worker_info().dataset
    if isinstance(dataset, Subset):
        dataset = dataset.dataset
    dataset.transforms.set_random_seed(worker_seed)


def make_loaders(args, config, device, rank, world_size):
    data = config["data"]
    options = config["training"]
    seed = options["seed"]
    channels = config["model"]["in_channels"]
    train_pairs, val_pairs = paired_fold(
        args.data_root / args.image_dir, args.data_root / args.mask_dir, args.splits, args.fold
    )
    train_data = SegmentationPairs(
        train_pairs, get_train_transforms(data["image_size"], channels, seed + rank * 1000 + 11), channels
    )
    val_data = SegmentationPairs(val_pairs, get_val_transforms(data["image_size"], channels), channels)
    sampler = None
    if world_size > 1:
        if len(train_data) < world_size:
            raise ValueError("The training split must contain at least one sample per process.")
        sampler = DistributedSampler(train_data, world_size, rank, seed=seed, drop_last=True)
        val_data = Subset(val_data, range(rank, len(val_data), world_size))

    workers = data["num_workers"] if args.workers is None else args.workers
    batch_size = options["batch_size"] if args.batch_size is None else args.batch_size
    loader_options = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
        "worker_init_fn": seed_worker,
    }
    train_loader = DataLoader(
        train_data, shuffle=sampler is None, sampler=sampler,
        generator=torch.Generator().manual_seed(seed + rank * 1000 + 101), **loader_options
    )
    val_loader = DataLoader(
        val_data, generator=torch.Generator().manual_seed(seed + rank * 1000 + 202), **loader_options
    )
    return train_loader, val_loader, sampler


def validation_scores(model, loader, device, world_size):
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    with torch.no_grad():
        for images, masks in loader:
            predicted = model(images.to(device, non_blocking=True)).argmax(dim=1) > 0
            actual = masks.to(device, non_blocking=True) > 0
            intersection = (predicted & actual).flatten(1).sum(dim=1)
            union = (predicted | actual).flatten(1).sum(dim=1)
            # Match the paper's foreground metrics by skipping empty/empty pairs.
            nonempty = union > 0
            intersection = intersection[nonempty].double()
            union = union[nonempty].double()
            totals[0] += ((2 * intersection + 1e-5) / (intersection + union + 1e-5)).sum()
            totals[1] += ((intersection + 1e-5) / (union + 1e-5)).sum()
            totals[2] += nonempty.sum()
    if world_size > 1:
        dist.all_reduce(totals)
    sample_count = totals[2].item()
    return (totals[:2] / sample_count).tolist() if sample_count else (float("nan"), float("nan"))


def run(args, config, device, rank, world_size):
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

    train_loader, val_loader, sampler = make_loaders(args, config, device, rank, world_size)
    model = build_model(config, device)
    network = model
    if world_size > 1:
        network = DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None
        )
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=options["initial_lr"], weight_decay=options["weight_decay"],
        eps=1e-5, betas=(0.9, 0.999)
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

    criterion = DiceCELoss(ce_weight=options["loss_ce_weight"])
    cam = CAMLoss(smooth=options["cam_eps"], foreground_channel=options["cam_foreground_channel"])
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
        model.set_polish_enabled(epoch >= options["polish_start_epoch"])
        if sampler is not None:
            sampler.set_epoch(epoch)
        loss_total = torch.zeros(2, dtype=torch.float64, device=device)

        for images, masks in train_loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            activations.clear()
            output = network(images)
            coarse = model.get_aux_outputs()["base_logits"]
            if model.polish_active:
                loss = options["base_loss_alpha"] * criterion(coarse, masks)
                loss = loss + options["polish_loss_alpha"] * criterion(output, masks)
            else:
                loss = criterion(output, masks)
            for target in cam_targets:
                grad, layer = cam.dual_cam_loss(activations[target["layer"]], coarse, masks)
                branch_loss = options["cam_grad_weight"] * grad + options["cam_layer_weight"] * layer
                loss = loss + options["cam_total_alpha"] * target["weight"] * branch_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), options["grad_clip"])
            optimizer.step()
            loss_total[0] += loss.detach() * images.size(0)
            loss_total[1] += images.size(0)

        activations.clear()
        if world_size > 1:
            dist.all_reduce(loss_total)
        dice, iou = validation_scores(model, val_loader, device, world_size)
        activations.clear()
        if rank == 0:
            print(
                f"Epoch {epoch + 1}/{epochs} | LAPIS={model.polish_active} "
                f"| loss={loss_total[0].item() / loss_total[1].item():.5f} "
                f"| val Dice={dice:.4f} | val IoU={iou:.4f}", flush=True
            )
            if np.isfinite(dice) and (best_dice is None or dice - best_dice > options["min_delta"]):
                best_dice = dice
                checkpoint = args.output_dir / "checkpoint_best.pth"
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(
                    {"model_state": model.state_dict(), "epoch": epoch + 1, "fold": args.fold,
                     "val_dice": dice, "lapis_active": model.polish_active},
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
        run(args, config, device, rank, world_size)
    finally:
        if world_size > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
