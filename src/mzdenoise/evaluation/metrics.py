"""Evaluation metrics for image and physics consistency."""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor
import torch.nn.functional as F


def mae(pred: Tensor, target: Tensor) -> Tensor:
    return (pred - target).abs().mean()


def relative_s_error(pred_s: Tensor, target_s: Tensor, *, eps: float = 1e-8) -> Tensor:
    return ((pred_s - target_s).abs() / (target_s.abs() + eps)).mean()


def gaussian_ssim_per_image(
    pred: Tensor,
    target: Tensor,
    *,
    window_size: int = 11,
    data_range: float = 1.0,
    sigma: float = 1.5,
) -> Tensor:
    """Return Gaussian-window SSIM for each image in an ``NCHW`` batch.

    This implementation stays on the input device so validation can aggregate
    SSIM across DDP ranks without transferring full-resolution images to CPU.
    """

    if pred.shape != target.shape or pred.ndim != 4:
        raise ValueError("pred and target must have the same NCHW shape")
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError("window_size must be an odd integer >= 3")
    if pred.shape[1] != 1:
        raise ValueError("gaussian_ssim_per_image currently expects one channel")

    dtype = torch.float32
    pred = pred.to(dtype=dtype)
    target = target.to(dtype=dtype)
    coordinates = (
        torch.arange(window_size, device=pred.device, dtype=dtype)
        - (window_size - 1) / 2
    )
    kernel_1d = torch.exp(-coordinates.square() / (2.0 * sigma * sigma))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :]).view(1, 1, window_size, window_size)

    pred_mean = F.conv2d(pred, kernel)
    target_mean = F.conv2d(target, kernel)
    pred_mean_sq = pred_mean.square()
    target_mean_sq = target_mean.square()
    mean_product = pred_mean * target_mean
    pred_variance = F.conv2d(pred.square(), kernel) - pred_mean_sq
    target_variance = F.conv2d(target.square(), kernel) - target_mean_sq
    covariance = F.conv2d(pred * target, kernel) - mean_product
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    score = ((2.0 * mean_product + c1) * (2.0 * covariance + c2)) / (
        (pred_mean_sq + target_mean_sq + c1)
        * (pred_variance + target_variance + c2)
    ).clamp_min(1e-12)
    return score.flatten(1).mean(dim=1)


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
