"""Standalone feature-guided mask polish framework."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from nets.blocks.feature_mask_polish import FeatureGuidedMaskPolishRefiner


class MaskPolishFramework(nn.Module):
    """Wrap a segmentation backbone with feature-guided output refinement."""

    def __init__(
        self,
        adapter: nn.Module,
        output_refinement: Optional[FeatureGuidedMaskPolishRefiner] = None,
        backbone_name: str = "",
        cam_target: str = "",
    ) -> None:
        super().__init__()
        self.adapter = adapter
        self.output_refinement = output_refinement
        self.backbone_name = str(backbone_name)
        self.cam_target = str(cam_target)
        self._polish_runtime_enabled = True
        self._last_aux: Dict[str, object] = {}

    @property
    def refinement_enabled(self) -> bool:
        return self.output_refinement is not None

    @property
    def polish_active(self) -> bool:
        return self.output_refinement is not None and self._polish_runtime_enabled

    def set_polish_enabled(self, enabled: bool) -> None:
        """Enable/disable the polish branch without changing model parameters."""
        self._polish_runtime_enabled = bool(enabled)

    def forward(self, image: torch.Tensor):
        adapter_output = self.adapter(image)
        base_outputs = adapter_output.segmentation
        base_logits = base_outputs[0] if isinstance(base_outputs, (list, tuple)) else base_outputs
        self._last_aux = {
            "base_outputs": base_outputs,
            "base_logits": base_logits,
            "delta_logits": None,
            "instance_boxes": [],
            "polish_active": self.polish_active,
            "stage_logits": [],
            "moe_balance_loss": None,
            "moe_expert_load": None,
            "moe_expert_importance": None,
        }

        if self.output_refinement is None:
            return base_outputs

        if not self._polish_runtime_enabled:
            zero = self._zero_refinement_dependency(base_logits)
            return self._add_zero_dependency(base_outputs, zero)

        if not adapter_output.polish_features:
            raise RuntimeError(
                "MaskPolishFramework requires adapter.polish_features when "
                "model.output_refinement.enabled=true."
            )
        polish_output = self.output_refinement(
            logits=base_logits,
            features=adapter_output.polish_features,
        )
        self._last_aux.update(
            {
                "delta_logits": polish_output.delta_logits,
                "instance_boxes": polish_output.instance_boxes,
                "stage_logits": polish_output.stage_logits,
                "moe_balance_loss": polish_output.moe_balance_loss,
                "moe_expert_load": polish_output.moe_expert_load,
                "moe_expert_importance": polish_output.moe_expert_importance,
            }
        )
        return polish_output.refined_logits

    def get_aux_outputs(self) -> Dict[str, object]:
        """Return auxiliary outputs from the most recent forward pass."""
        return dict(self._last_aux)

    def _zero_refinement_dependency(self, logits: torch.Tensor) -> torch.Tensor:
        zero = logits.new_zeros(())
        if self.output_refinement is None:
            return zero
        for param in self.output_refinement.parameters():
            zero = zero + param.sum().to(dtype=logits.dtype) * 0.0
        return zero

    @staticmethod
    def _add_zero_dependency(outputs, zero: torch.Tensor):
        if isinstance(outputs, tuple):
            return tuple(item + zero for item in outputs)
        if isinstance(outputs, list):
            return [item + zero for item in outputs]
        return outputs + zero


__all__ = ["MaskPolishFramework"]
