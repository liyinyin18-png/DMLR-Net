"""Export coarse/refined masks and optional decoder CAMs for DMLR-Net."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from data.pairs import image_files, read_image
from data.transforms import get_val_transforms
from nets.build import build_model, load_weights, read_config, resolve_device
from training.cam_loss import CAMLoss
from training.loss import resize_cam


def save_png(path, pixels):
    ok, encoded = cv2.imencode(".png", pixels)
    if not ok:
        raise OSError(f"Failed to encode {path}.")
    path.write_bytes(encoded.tobytes())


def save_mask(path, logits):
    mask = logits[0].argmax(dim=0).detach().cpu().numpy().astype(np.uint8) * 255
    save_png(path, mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).parent / "configs/dmlr_net.yaml")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="An image or a folder of images.")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--coarse-only", action="store_true", help="Skip LAPIS.")
    parser.add_argument("--cam", action="store_true", help="Export Grad-CAM and Layer-CAM for all configured scales.")
    args = parser.parse_args()

    config = read_config(args.config)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    model = build_model(config, device).eval()
    lapis_active = load_weights(model, args.checkpoint)
    model.set_polish_enabled(lapis_active and not args.coarse_only)

    channels = config["model"]["in_channels"]
    model_size = tuple(config["data"]["image_size"])
    transform = get_val_transforms(model_size, num_channels=channels)
    paths = image_files(args.input) if args.input.is_dir() else [args.input]
    if not paths or len({path.stem for path in paths}) != len(paths):
        parser.error("The input must contain images with unique file stems.")

    cam = None
    activations = {}
    handles = []
    if args.cam:
        options = config["training"]
        cam = CAMLoss(smooth=options["cam_eps"], foreground_channel=options["cam_foreground_channel"])
        for target in options["cam_targets"]:
            layer = target["layer"]
            handles.append(model.get_submodule(layer).register_forward_hook(
                lambda module, inputs, output, key=layer: activations.__setitem__(key, output)
            ))

    try:
        for path in paths:
            image = transform(image=read_image(path, channels))["image"].unsqueeze(0).to(device)
            destination = args.output_dir / path.stem
            destination.mkdir(parents=True, exist_ok=False)
            activations.clear()

            with torch.set_grad_enabled(args.cam):
                prediction = model(image)
                auxiliary = model.get_aux_outputs()
                coarse = auxiliary["base_logits"]
                save_mask(destination / "coarse_mask.png", coarse)
                if model.polish_active:
                    save_mask(destination / "refined_mask.png", prediction)
                    boxes = auxiliary["instance_boxes"][0].detach().cpu().to(torch.int64).tolist()
                    metadata = {"box_order": ["y0", "x0", "y1", "x1"], "boxes": boxes}
                    (destination / "rois.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

                for layer, activation in activations.items():
                    scale_name = layer.split(".")[-2]
                    maps = cam.dual_cam_heatmaps(activation, coarse)
                    for method, response in zip(("gradcam", "layercam"), maps, strict=True):
                        scaled = resize_cam(response, model_size)[0, 0]
                        pixels = scaled.detach().mul(255).round().cpu().numpy().astype(np.uint8)
                        save_png(destination / f"{scale_name}_{method}.png", pixels)
            print(f"{path.name} -> {destination}")
    finally:
        for handle in handles:
            handle.remove()


if __name__ == "__main__":
    main()
