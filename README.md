# DMLR-Net

DMLR-Net is a coarse-to-fine network for binary medical image segmentation. Its global pathway uses depthwise-separable residual blocks, dense context blocks, and Mamba-based attention (MBAM). LAPIS reuses shallow and decoder features to refine regions selected from the coarse prediction. Multi-scale Grad-CAM and Layer-CAM supervision is applied to the coarse pathway during training.

## Installation

Install the [PyTorch build for your platform](https://pytorch.org/get-started/locally/). Python 3.10 or 3.11 is recommended for the CUDA setup, and the CPU scripts were verified with Python 3.13. From the repository root, install the remaining requirements.

```bash
python -m pip install -r requirements.txt
```

CPU mode uses a PyTorch implementation of the [Mamba-1 recurrence](https://github.com/state-spaces/mamba/blob/v2.2.4/mamba_ssm/modules/mamba_simple.py). For CUDA, use Linux and install the [official Mamba implementation](https://github.com/state-spaces/mamba#installation) and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d) builds compatible with your Python, PyTorch, and CUDA versions. The archived paper runs used PyTorch 2.1.0 with CUDA 11.8.

## Inference

Supply a trained checkpoint from the original DMLR-Net experiments or from `train.py`.

```bash
python infer.py --checkpoint weights/checkpoint_best.pth --input path/to/image.png --output-dir outputs/example --device cpu --cam
```

`--input` also accepts a directory. Each image is exported into a new subdirectory named after its file stem. Masks are binary PNGs (background 0, foreground 255) at the configured input resolution. `coarse_mask.png` is the global prediction, and `refined_mask.png` and `rois.json` are produced when LAPIS is active. The ROI coordinates are `[y0, x0, y1, x1]` with exclusive end coordinates. With `--cam`, inference also writes separate Grad-CAM and Layer-CAM maps at each of the three decoder scales (`up2`, `up3`, and `up4`), resized to the configured input resolution. Use `--coarse-only` to skip LAPIS or `--device cuda` to use the official CUDA Mamba backend.

## Training

Prepare paired image and mask files that share a file stem. The mask loader treats nonzero pixels as foreground. The default directories within the dataset root are `images` and `masks`; adjust them with `--image-dir` and `--mask-dir`. For CVC-ClinicDB, these can be supplied as `--image-dir Original --mask-dir "Ground Truth"`.

Create a JSON file with a `folds` list and pass it to training via `--splits`. Each fold has a numeric `fold` ID and disjoint `train` and `val` lists. Use the shared image and mask file stems as sample IDs, without file extensions.

```json
{"folds": [{"fold": 0, "train": ["train_case"], "val": ["val_case"]}]}
```

Train one fold on one GPU:

```bash
python train.py --data-root datasets/BUSI --splits path/to/your_splits.json --fold 0 --output-dir runs/busi/fold0 --device cuda
```

On Linux, train the same fold on two GPUs with PyTorch DistributedDataParallel:

```bash
torchrun --standalone --nproc-per-node=2 train.py --data-root datasets/BUSI --splits path/to/your_splits.json --fold 0 --output-dir runs/busi/fold0_ddp --device cuda
```

The shared configuration uses 256 × 256 RGB inputs and a per-process batch size of 16. It trains the coarse pathway with segmentation and Dual-CAM losses for the first 50 epochs and enables LAPIS from epoch 51. The script reports mean foreground Dice and IoU on the validation split and saves `checkpoint_best.pth` when validation Dice improves. Inference uses the saved LAPIS stage for checkpoints written by this script. Each run requires a new output directory.

## Repository layout

| Path | Contents |
| --- | --- |
| `nets/dmlr_net.py` | DMLR-Net model combining the backbone and LAPIS |
| `nets/lapis.py` | Predicted ROI extraction, shared-feature refinement, and logit stitching |
| `nets/DUnet.py`, `nets/blocks/` | Global segmentation backbone and attention blocks |
| `configs/` | Model and training settings |
| `data/` | Paired image/mask loading and preprocessing |
| `nets/dual_cam.py` | Grad-CAM and Layer-CAM maps |
| `train.py`, `infer.py` | PyTorch training loop, losses, and inference |
