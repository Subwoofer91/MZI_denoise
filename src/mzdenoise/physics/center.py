"""Stable public entry points for differentiable center estimation."""

from __future__ import annotations

from typing import Any

from torch import Tensor

from mzdenoise.intervention.central import (
    RadialSymmetryCenterEstimate,
    RadialSymmetryCenterEstimator,
    ensure_batched_grayscale,
    estimate_center,
)


def build_center_estimator(config: dict[str, Any] | None = None) -> RadialSymmetryCenterEstimator:
    config = dict(config or {})
    allowed = {
        "search_radius_px",
        "candidate_count",
        "downsample_max_side",
        "min_radius_px",
        "max_radius_px",
        "temperature",
        "gradient_power",
        "eps",
    }
    kwargs = {key: config[key] for key in allowed if key in config}
    return RadialSymmetryCenterEstimator(**kwargs)


def estimate_radial_center(image: Tensor, config: dict[str, Any] | None = None) -> Tensor:
    return build_center_estimator(config)(image)


__all__ = [
    "RadialSymmetryCenterEstimate",
    "RadialSymmetryCenterEstimator",
    "build_center_estimator",
    "ensure_batched_grayscale",
    "estimate_center",
    "estimate_radial_center",
]
