"""Construct DMLR-Net and load existing or locally trained model weights."""

import torch
import yaml

from maskpolish.adapters.dunet import DUNetMaskPolishAdapter
from maskpolish.framework import MaskPolishFramework
from nets.blocks.feature_mask_polish import FeatureGuidedMaskPolishRefiner
from nets.blocks.mamba_reference import MambaReference


def read_config(path):
    with open(path, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    model = config["model"]
    if model["name"] != "MaskPolishFramework" or model["backbone"].lower() != "dunet":
        raise ValueError("This release expects the DMLR-Net model and DUNet backbone.")
    if model["num_classes"] != 2 or model["in_channels"] not in (1, 3):
        raise ValueError("DMLR-Net expects binary segmentation with one or three input channels.")
    height, width = config["data"]["image_size"]
    if min(height, width) < 16 or height % 16 or width % 16:
        raise ValueError("Both input dimensions must be positive multiples of 16.")
    return config


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")
    return device


def build_model(config, device):
    model_config = config["model"]
    class_count = model_config["num_classes"]
    adapter = DUNetMaskPolishAdapter(
        in_channels=model_config["in_channels"],
        num_classes=class_count,
        deep_supervision=model_config.get("deep_supervision", False),
        **model_config["backbone_args"],
        mamba_impl=MambaReference if torch.device(device).type == "cpu" else None,
    )

    refinement_options = dict(model_config["output_refinement"])
    enabled = refinement_options.pop("enabled", True)
    refinement_options.pop("name", None)
    refiner = None
    if enabled:
        refiner = FeatureGuidedMaskPolishRefiner(
            num_classes=class_count,
            feature_channels=adapter.feature_channels,
            **refinement_options,
        )
    model = MaskPolishFramework(
        adapter, output_refinement=refiner, backbone_name="DUNet", cam_target="adapter.model.up4.conv"
    )
    return model.to(device)


def load_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return checkpoint.get("lapis_active", True)
