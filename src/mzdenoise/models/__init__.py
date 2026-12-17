"""Model definitions."""

from __future__ import annotations

from typing import Any

from .unet_convlstm import UNetConvLSTM, build_model as build_unet_convlstm
from .unet_weighted_fusion import UNetWeightedFusion, build_weighted_fusion_model


def build_model(config: dict[str, Any] | None = None):
    model_config = dict(config or {})
    if "model" in model_config:
        model_config = dict(model_config["model"])
    name = str(model_config.get("name", "unet_convlstm")).lower()
    if name in {"unet_convlstm", "convlstm", "unet-convlstm"}:
        return build_unet_convlstm({"model": model_config})
    if name in {"unet_weighted_fusion", "weighted_fusion_unet", "unet-weighted-fusion"}:
        return build_weighted_fusion_model({"model": model_config})
    raise ValueError(f"Unsupported model.name: {model_config.get('name')}")


__all__ = ["UNetConvLSTM", "UNetWeightedFusion", "build_model"]
