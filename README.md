# DMLR-Net

Code for DMLR-Net, a coarse-to-fine model for medical image segmentation.

## Install

```bash
git clone https://github.com/liyinyin18-png/DMLR-Net.git
cd DMLR-Net
python -m pip install -r requirements.txt
```

For CUDA, install a compatible [Mamba](https://github.com/state-spaces/mamba#installation) build.

## Train

Use matching filenames in `datasets/BUSI/images/` and `datasets/BUSI/masks/`. List the filename stems in `splits.json`.

```json
{"folds": [{"fold": 0, "train": ["train_case"], "val": ["val_case"]}]}
```

```bash
python train.py --data-root datasets/BUSI --splits splits.json --fold 0 --output-dir runs/busi --device cuda
# Two GPUs
torchrun --standalone --nproc-per-node=2 train.py --data-root datasets/BUSI --splits splits.json --fold 0 --output-dir runs/busi_ddp --device cuda
```

## Inference

```bash
python infer.py --checkpoint runs/busi/checkpoint_best.pth --input path/to/image.png --output-dir outputs/example
```

Add `--cam` to export decoder heatmaps.
