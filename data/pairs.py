"""Load paired binary segmentation samples for a named cross-validation fold."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler, Subset, get_worker_info

from .transforms import get_train_transforms, get_val_transforms


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def read_image(path, channels=3):
    flag = cv2.IMREAD_GRAYSCALE if channels == 1 else cv2.IMREAD_COLOR
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), flag)
    if image is None:
        raise ValueError(f"Cannot decode image: {path}")
    return image[..., None] if channels == 1 else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def image_files(directory):
    return sorted(
        path for path in Path(directory).iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _by_stem(directory):
    indexed = {}
    for path in image_files(directory):
        if path.stem in indexed:
            raise ValueError(f"Duplicate sample ID {path.stem!r} in {directory}.")
        indexed[path.stem] = path
    return indexed


def paired_fold(image_directory, mask_directory, split_file, fold):
    with open(split_file, encoding="utf-8-sig") as split_stream:
        folds = json.load(split_stream)["folds"]
    matches = [item for item in folds if int(item["fold"]) == fold]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one entry for fold {fold} in {split_file}.")
    train_ids = [str(sample_id) for sample_id in matches[0]["train"]]
    val_ids = [str(sample_id) for sample_id in matches[0]["val"]]
    all_ids = train_ids + val_ids
    if not train_ids or not val_ids or len(set(all_ids)) != len(all_ids):
        raise ValueError("The fold must have nonempty, disjoint splits with unique sample IDs.")

    images = _by_stem(image_directory)
    masks = _by_stem(mask_directory)
    missing = {sample_id for sample_id in all_ids if sample_id not in images or sample_id not in masks}
    if missing:
        examples = ", ".join(sorted(missing)[:5])
        raise ValueError(f"{len(missing)} split IDs have no matching image/mask pair: {examples}")
    return (
        [(images[sample_id], masks[sample_id]) for sample_id in train_ids],
        [(images[sample_id], masks[sample_id]) for sample_id in val_ids],
    )


class SegmentationPairs(Dataset):
    def __init__(self, pairs, transforms, channels):
        self.pairs = pairs
        self.transforms = transforms
        self.channels = channels

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = read_image(image_path, self.channels)
        mask = read_image(mask_path, 1)[..., 0] > 0
        sample = self.transforms(image=image, mask=mask.astype(np.uint8))
        return sample["image"], sample["mask"].long()


def _seed_worker(_worker_id):
    cv2.setNumThreads(0)
    dataset = get_worker_info().dataset
    if isinstance(dataset, Subset):
        dataset = dataset.dataset
    # Albumentations has its own RNG, independent of PyTorch's worker RNG.
    seed = torch.initial_seed() % (2 ** 32)
    torch.manual_seed(seed)
    dataset.transforms.set_random_seed(seed)


def fold_loaders(args, config, device, rank, world_size):
    training, data = config["training"], config["data"]
    seed = training["seed"]
    size, channels = data["image_size"], config["model"]["in_channels"]
    trains, vals = paired_fold(args.data_root / args.image_dir, args.data_root / args.mask_dir, args.splits, args.fold)
    loader_seed = seed + rank * 1000
    train_data = SegmentationPairs(trains, get_train_transforms(size, channels, loader_seed + 11), channels)
    val_data = SegmentationPairs(vals, get_val_transforms(size, channels), channels)

    sampler = None
    if world_size > 1:
        if len(train_data) < world_size:
            raise ValueError("The training split must contain at least one sample per process.")
        sampler = DistributedSampler(train_data, world_size, rank, seed=seed, drop_last=True)
        val_data = Subset(val_data, range(rank, len(val_data), world_size))
    workers = data["num_workers"] if args.workers is None else args.workers
    kwargs = dict(
        batch_size=training["batch_size"] if args.batch_size is None else args.batch_size,
        num_workers=workers, pin_memory=device.type == "cuda", persistent_workers=workers > 0,
        worker_init_fn=_seed_worker,
    )
    train = DataLoader(train_data, shuffle=sampler is None, sampler=sampler,
                       generator=torch.Generator().manual_seed(loader_seed + 101), **kwargs)
    val = DataLoader(val_data, generator=torch.Generator().manual_seed(loader_seed + 202), **kwargs)
    return train, val, sampler
