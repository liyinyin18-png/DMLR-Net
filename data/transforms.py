"""Image and mask transforms used in the DMLR-Net experiments."""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def _normalize(channels):
    if channels == 1:
        return A.Normalize(mean=(0.5,), std=(0.5,))
    return A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))


def get_train_transforms(image_size, num_channels=3, seed=None):
    height, width = image_size
    return A.Compose(
        [
            A.Resize(height, width, interpolation=1),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05, scale_limit=0.1, rotate_limit=30, border_mode=0, p=0.5
            ),
            A.ElasticTransform(alpha=120, sigma=6, p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
            A.GaussianBlur(blur_limit=(3, 7), p=0.3),
            A.GaussNoise(std_range=(0.04, 0.22), p=0.3),
            A.CLAHE(clip_limit=4.0, p=0.2),
            A.HueSaturationValue(
                hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3
            ),
            A.CoarseDropout(
                num_holes_range=(1, 8), hole_height_range=(1, height // 16),
                hole_width_range=(1, width // 16), fill=0, p=0.2
            ),
            _normalize(num_channels),
            ToTensorV2(),
        ],
        seed=seed,
    )


def get_val_transforms(image_size, num_channels=3, seed=None):
    return A.Compose(
        [A.Resize(*image_size, interpolation=1), _normalize(num_channels), ToTensorV2()],
        seed=seed,
    )
