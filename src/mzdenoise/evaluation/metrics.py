"""Evaluation metrics for image and physics consistency."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor


def mae(pred: Tensor, target: Tensor) -> Tensor:
    return (pred - target).abs().mean()


def relative_s_error(pred_s: Tensor, target_s: Tensor, *, eps: float = 1e-8) -> Tensor:
    return ((pred_s - target_s).abs() / (target_s.abs() + eps)).mean()


def ssim_batch(
    pred: Tensor,
    target: Tensor,
    *,
    window_size: int = 11,
    data_range: float = 1.0,
    gaussian_weights: bool = True,
    sigma: float = 1.5,
) -> float:
    try:
        from skimage.metrics import structural_similarity
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("scikit-image is required for SSIM evaluation") from exc

    pred_np = pred.detach().cpu().float().clamp(0, 1).numpy()
    target_np = target.detach().cpu().float().clamp(0, 1).numpy()
    scores: list[float] = []
    for pred_image, target_image in zip(pred_np, target_np, strict=True):
        scores.append(
            float(
                structural_similarity(
                    pred_image.squeeze(),
                    target_image.squeeze(),
                    win_size=window_size,
                    data_range=data_range,
                    gaussian_weights=gaussian_weights,
                    sigma=sigma,
                )
            )
        )
    return float(np.mean(scores)) if scores else 0.0
