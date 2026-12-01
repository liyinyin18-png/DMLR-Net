"""DMLR-Net combines coarse segmentation with LAPIS local refinement."""

from torch import nn


class DMLRNet(nn.Module):
    def __init__(self, backbone, lapis=None):
        super().__init__()
        self.backbone = backbone
        self.lapis = lapis
        self._lapis_enabled = True

    @property
    def lapis_active(self):
        return self.lapis is not None and self._lapis_enabled

    def set_lapis_enabled(self, enabled):
        self._lapis_enabled = bool(enabled)

    def forward(self, image, return_aux=False):
        coarse, features = self.backbone.forward_with_features(image)
        prediction, boxes = coarse, []
        if self.lapis_active:
            prediction, boxes = self.lapis(coarse, *features)
        elif self.lapis is not None:
            prediction = self.lapis.keep_coarse(coarse)
        return (prediction, coarse, boxes) if return_aux else prediction
