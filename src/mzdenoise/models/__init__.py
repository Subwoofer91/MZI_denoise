"""Model factory for the single-path particle-solution experiment."""

from typing import Any

from .unet_weighted_fusion import UNetWeightedFusion


def build_model(config: dict[str, Any] | None = None) -> UNetWeightedFusion:
    config = config or {}
    model = config.get("model", config)
    fusion = model.get("temporal", {}).get("fusion", {})
    if (
        model.get("name", "unet_weighted_fusion") != "unet_weighted_fusion"
        or model.get("polar_branch", {}).get("enabled")
        or model.get("radial_constraint", {}).get("enabled")
        or model.get("output_refiner", {}).get("blocks", 0)
        or fusion.get("highres_fusion", "mean") != "mean"
        or fusion.get("weighted_levels", ["F3", "F4"]) != ["F3", "F4"]
    ):
        raise ValueError("Expected the four-scale particle-solution U-Net with F3/F4 weighting")
    return UNetWeightedFusion(
        input_channels=int(model.get("input_channels", 1)),
        output_channels=int(model.get("output_channels", 1)),
        channels=list(model.get("channels", [16, 32, 64, 96])),
        input_frames=int(model.get("input_frames", 10)),
        output_activation=model.get("output_activation", "sigmoid"),
        gradient_checkpointing=bool(model.get("gradient_checkpointing", True)),
        f4_gate_init_logit=float(fusion.get("f4_gate_init_logit", -3.0)),
        use_temporal_std=bool(fusion.get("use_std", True)),
        downsample_blur_kernel_size=int(model.get("downsample_blur_kernel_size", 3)),
    )


__all__ = ["UNetWeightedFusion", "build_model"]
