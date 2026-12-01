"""Construct DMLR-Net and load existing or locally trained model weights."""

import torch
import yaml

from nets.DUnet import DUNet
from nets.blocks.mamba_reference import MambaReference
from nets.dmlr_net import DMLRNet
from nets.lapis import LAPIS


def read_config(path):
    with open(path, encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)
    model = config["model"]
    if model["backbone"].lower() != "dunet" or model.get("deep_supervision", False):
        raise ValueError("DMLR-Net expects the DUNet backbone without deep supervision.")
    if model["num_classes"] != 2 or model["in_channels"] not in (1, 3):
        raise ValueError("DMLR-Net expects binary segmentation with one or three input channels.")
    height, width = config["data"]["image_size"]
    if min(height, width) < 16 or height % 16 or width % 16:
        raise ValueError("Both input dimensions must be positive multiples of 16.")

    # The previous release used different YAML names for the same paper model.
    if "output_refinement" in model and "lapis" not in model:
        lapis = model.pop("output_refinement")
        lapis.pop("name", None)
        if lapis.pop("output_mode", "direct_logits") != "direct_logits" or lapis.pop("overlap_mode", "mean") != "mean":
            raise ValueError("LAPIS uses direct replacement logits with mean overlap fusion.")
        model["lapis"] = lapis
    training = config["training"]
    for field in ("loss_alpha", "start_epoch"):
        previous = "polish_" + field
        if previous in training:
            training.setdefault("lapis_" + field, training.pop(previous))
    for target in training["cam_targets"]:
        target["layer"] = _backbone_key(target["layer"])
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
    backbone_options = model_config["backbone_args"]
    backbone = DUNet(
        in_channels=model_config["in_channels"],
        num_classes=class_count,
        **backbone_options,
        mamba_impl=MambaReference if torch.device(device).type == "cpu" else None,
    )

    refinement_options = dict(model_config["lapis"])
    enabled = refinement_options.pop("enabled", True)
    lapis = None
    if enabled:
        lapis = LAPIS(
            feature_channels=int(backbone_options.get("base_channels", 64)),
            num_classes=class_count,
            **refinement_options,
        )
    return DMLRNet(backbone, lapis).to(device)


def _backbone_key(key):
    prefix = "adapter.model."
    return "backbone." + key[len(prefix):] if key.startswith(prefix) else key


def _checkpoint_key(key):
    key = _backbone_key(key.removeprefix("module."))
    prefix = "output_refinement.experts.0."
    return "lapis." + key[len(prefix):] if key.startswith(prefix) else key


def load_weights(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state", checkpoint.get("state_dict", checkpoint))
    mapped = {_checkpoint_key(key): value for key, value in state.items()}
    if len(mapped) != len(state):
        raise ValueError("Checkpoint contains both legacy and current names for the same parameter.")
    model.load_state_dict(mapped, strict=True)
    return checkpoint.get("lapis_active", True)
