"""Load paired binary segmentation samples for a named cross-validation fold."""

import json
from pathlib import Path

import cv2
import numpy as np
from torch.utils.data import Dataset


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
