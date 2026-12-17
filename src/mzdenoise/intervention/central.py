"""Differentiable radial-symmetry center estimation for MZI rings.

This estimator uses a bounded soft search around the image midpoint: for every
fixed candidate center, it scores how well image gradients align with radial
directions from that candidate, then returns the softmax expectation of the
candidate centers.

The candidate grid is fixed and the output is differentiable with respect to
the image. This is not a hard Hough transform and does not inspect
offline analysis results.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


__all__ = [
    "RadialSymmetryCenterEstimate",
    "RadialSymmetryCenterEstimator",
    "CenterEstimate",
    "DifferentiableCenterEstimator",
    "ensure_batched_grayscale",
    "estimate_center",
    "estimate_radial_symmetry_center",
]


@dataclass(frozen=True)
class RadialSymmetryCenterEstimate:
    center: Tensor
    probabilities: Tensor
    candidate_centers: Tensor
    scores: Tensor


def ensure_batched_grayscale(image: Tensor) -> Tensor:
    """Return image as ``(B, 1, H, W)`` without breaking autograd.

    Accepted shapes are ``(H, W)``, ``(B, H, W)``, and ``(B, C, H, W)``. For
    multi-channel images, channels are averaged.
    """

    if not torch.is_tensor(image):
        raise TypeError("image must be a torch.Tensor")
    if image.ndim == 2:
        return image.unsqueeze(0).unsqueeze(0)
    if image.ndim == 3:
        return image.unsqueeze(1)
    if image.ndim == 4:
        if image.shape[1] == 1:
            return image
        return image.mean(dim=1, keepdim=True)
    raise ValueError("image must have shape (H,W), (B,H,W), or (B,C,H,W)")


def _sobel_kernels(device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    kernel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)
    kernel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)
    return kernel_x / 8.0, kernel_y / 8.0


class RadialSymmetryCenterEstimator(nn.Module):
    """Estimate center by a soft radial-symmetry search around image midpoint."""

    def __init__(
        self,
        *,
        search_radius_px: float = 36.0,
        candidate_count: int = 37,
        downsample_max_side: int = 256,
        min_radius_px: float = 24.0,
        max_radius_px: float = 500.0,
        temperature: float = 0.004,
        gradient_power: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if search_radius_px <= 0:
            raise ValueError("search_radius_px must be positive")
        if candidate_count < 3:
            raise ValueError("candidate_count must be at least 3")
        if downsample_max_side < 32:
            raise ValueError("downsample_max_side must be at least 32")
        if max_radius_px <= min_radius_px:
            raise ValueError("max_radius_px must be greater than min_radius_px")
        if temperature <= 0:
            raise ValueError("temperature must be positive")

        self.search_radius_px = float(search_radius_px)
        self.candidate_count = int(candidate_count)
        self.downsample_max_side = int(downsample_max_side)
        self.min_radius_px = float(min_radius_px)
        self.max_radius_px = float(max_radius_px)
        self.temperature = float(temperature)
        self.gradient_power = float(gradient_power)
        self.eps = float(eps)

    def forward(
        self, image: Tensor, *, return_dict: bool = False
    ) -> Tensor | RadialSymmetryCenterEstimate:
        gray = ensure_batched_grayscale(image)
        batch, _, height, width = gray.shape
        dtype = gray.dtype
        device = gray.device

        scale = min(1.0, self.downsample_max_side / float(max(height, width)))
        small_h = max(16, int(round(height * scale)))
        small_w = max(16, int(round(width * scale)))
        if small_h != height or small_w != width:
            small = F.interpolate(
                gray,
                size=(small_h, small_w),
                mode="bilinear",
                align_corners=True,
            )
        else:
            small = gray

        flat = small.flatten(start_dim=2)
        small = (small - flat.mean(dim=-1).view(batch, 1, 1, 1)) / (
            flat.std(dim=-1, unbiased=False).view(batch, 1, 1, 1) + self.eps
        )

        kernel_x, kernel_y = _sobel_kernels(device, dtype)
        grad_x = F.conv2d(small, kernel_x, padding=1)
        grad_y = F.conv2d(small, kernel_y, padding=1)
        magnitude = torch.sqrt(grad_x.square() + grad_y.square() + self.eps)

        y = torch.arange(small_h, device=device, dtype=dtype) / max(scale, self.eps)
        x = torch.arange(small_w, device=device, dtype=dtype) / max(scale, self.eps)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        xx = xx.reshape(1, 1, -1)
        yy = yy.reshape(1, 1, -1)

        offsets = torch.linspace(
            -self.search_radius_px,
            self.search_radius_px,
            self.candidate_count,
            device=device,
            dtype=dtype,
        )
        offset_y, offset_x = torch.meshgrid(offsets, offsets, indexing="ij")
        center_x = (width - 1) / 2.0 + offset_x.reshape(-1)
        center_y = (height - 1) / 2.0 + offset_y.reshape(-1)
        candidates = torch.stack((center_x, center_y), dim=-1)

        rx = xx - center_x.view(1, -1, 1)
        ry = yy - center_y.view(1, -1, 1)
        radius2 = rx.square() + ry.square()
        radius = torch.sqrt(radius2 + self.eps)
        radial_mask = torch.sigmoid((radius - self.min_radius_px) / 4.0) * torch.sigmoid(
            (self.max_radius_px - radius) / 8.0
        )

        gx = grad_x.flatten(start_dim=2).squeeze(1)
        gy = grad_y.flatten(start_dim=2).squeeze(1)
        mag = magnitude.flatten(start_dim=2).squeeze(1)
        alignment = (gx[:, None, :] * rx + gy[:, None, :] * ry).square() / (
            mag[:, None, :].square() * radius2 + self.eps
        )
        grad_weight = torch.pow(mag[:, None, :] + self.eps, self.gradient_power)
        weights = radial_mask * grad_weight
        scores = (alignment * weights).sum(dim=-1) / weights.sum(dim=-1).clamp_min(
            self.eps
        )
        probabilities = torch.softmax(scores / self.temperature, dim=-1)
        center = probabilities @ candidates

        if return_dict:
            return RadialSymmetryCenterEstimate(
                center=center,
                probabilities=probabilities,
                candidate_centers=candidates,
                scores=scores,
            )
        return center


def estimate_radial_symmetry_center(image: Tensor, **kwargs: object) -> Tensor:
    return RadialSymmetryCenterEstimator(**kwargs)(image)


# Compatibility aliases for code that used the original central.py API.
CenterEstimate = RadialSymmetryCenterEstimate
DifferentiableCenterEstimator = RadialSymmetryCenterEstimator


def estimate_center(image: Tensor, **kwargs: object) -> Tensor:
    return estimate_radial_symmetry_center(image, **kwargs)
