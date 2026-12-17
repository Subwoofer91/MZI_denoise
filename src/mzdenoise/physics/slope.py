"""Stable public entry points for differentiable S estimation."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from mzdenoise.intervention.S_cal import (
    DifferentiableSCalV2Estimator,
    SCalV2Estimate,
    estimate_s,
)

from .center import build_center_estimator


def build_s_estimator(config: dict[str, Any] | None = None) -> DifferentiableSCalV2Estimator:
    config = dict(config or {})
    center_config = config.pop("center", None)
    if center_config is not None:
        config["center_estimator"] = build_center_estimator(center_config)
    allowed = {
        "min_radius_px",
        "max_radius_px",
        "num_u",
        "num_angles",
        "min_s_px2",
        "max_s_px2",
        "num_s_candidates",
        "temperature",
        "local_temperature",
        "local_window_px2",
        "trend_window",
        "smooth_window",
        "autocorr_weight",
        "second_lag_weight",
        "spectral_weight",
        "edge_softness_px",
        "center_estimator",
        "eps",
    }
    kwargs = {key: config[key] for key in allowed if key in config}
    return DifferentiableSCalV2Estimator(**kwargs)


def estimate_s_from_image(image: Tensor, config: dict[str, Any] | None = None) -> Tensor:
    return build_s_estimator(config)(image)


__all__ = [
    "DifferentiableSCalV2Estimator",
    "SCalV2Estimate",
    "build_s_estimator",
    "estimate_s",
    "estimate_s_from_image",
]
