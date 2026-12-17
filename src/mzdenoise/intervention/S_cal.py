"""More stable differentiable S estimation for MZI ring images.

This module is the differentiable S estimator used by the training and
evaluation pipeline. It improves stability over the earlier broad-range
sinusoidal coherence estimator by:

* sampling the radial signal uniformly in ``u = r^2``;
* removing slow illumination trends before period estimation;
* scoring candidate S values with signed autocorrelation at lags S and 2S;
* adding a weaker sinusoidal coherence term as a tie breaker;
* using a soft local reweighting step instead of hard peak selection.

The returned ``s`` tensor is differentiable with respect to the input image and
the optional center tensor.  Diagnostic top-candidate fields are for reporting
only and should not be used as a training loss.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

try:  # Support both package imports and direct script-style imports.
    from .central import RadialSymmetryCenterEstimator, ensure_batched_grayscale
except ImportError:  # pragma: no cover
    from central import RadialSymmetryCenterEstimator, ensure_batched_grayscale


__all__ = [
    "SCalV2Estimate",
    "DifferentiableSCalV2Estimator",
    "SCalEstimate",
    "SEstimate",
    "DifferentiableSEstimator",
    "estimate_s",
    "estimate_s_v2",
]


@dataclass(frozen=True)
class SCalV2Estimate:
    """Container returned when ``return_dict=True``."""

    s: Tensor
    center: Tensor
    probabilities: Tensor
    s_candidates: Tensor
    scores: Tensor
    autocorrelation_scores: Tensor
    spectral_scores: Tensor
    radial_profile: Tensor
    filtered_profile: Tensor
    u_px2: Tensor
    radii_px: Tensor


def _linear_candidates(
    min_s_px2: float,
    max_s_px2: float,
    count: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if min_s_px2 <= 0 or max_s_px2 <= min_s_px2:
        raise ValueError("S candidate range must satisfy 0 < min_s_px2 < max_s_px2")
    if count < 2:
        raise ValueError("num_s_candidates must be at least 2")
    return torch.linspace(float(min_s_px2), float(max_s_px2), count, device=device, dtype=dtype)


def _odd_window(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def _gaussian_kernel1d(
    window: int,
    sigma: float | None,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    window = _odd_window(window)
    if sigma is None:
        sigma = max(window / 5.0, 0.5)
    half = window // 2
    x = torch.arange(-half, half + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / max(float(sigma), 1e-6)).square())
    kernel = kernel / kernel.sum().clamp_min(torch.finfo(dtype).eps)
    return kernel.view(1, 1, -1)


def _smooth1d(values: Tensor, window: int, sigma: float | None = None) -> Tensor:
    """Gaussian smooth ``(B, N)`` values with reflect padding."""

    window = _odd_window(window)
    if window <= 1:
        return values
    kernel = _gaussian_kernel1d(window, sigma, device=values.device, dtype=values.dtype)
    half = window // 2
    padded = F.pad(values.unsqueeze(1), (half, half), mode="reflect")
    return F.conv1d(padded, kernel).squeeze(1)


def _polar_u_grid(
    center: Tensor,
    u_values: Tensor,
    angles: Tensor,
    *,
    height: int,
    width: int,
    edge_softness_px: float,
) -> tuple[Tensor, Tensor, Tensor]:
    batch = center.shape[0]
    radii = torch.sqrt(u_values.clamp_min(0.0))
    cos = torch.cos(angles).view(1, 1, -1)
    sin = torch.sin(angles).view(1, 1, -1)
    r = radii.view(1, -1, 1)

    x = center[:, 0].view(batch, 1, 1) + r * cos
    y = center[:, 1].view(batch, 1, 1) + r * sin
    x_norm = 2.0 * x / max(width - 1, 1) - 1.0
    y_norm = 2.0 * y / max(height - 1, 1) - 1.0
    grid = torch.stack((x_norm, y_norm), dim=-1)

    softness = max(float(edge_softness_px), 1e-6)
    valid_x0 = torch.sigmoid((x + 0.5) / softness)
    valid_x1 = torch.sigmoid(((width - 0.5) - x) / softness)
    valid_y0 = torch.sigmoid((y + 0.5) / softness)
    valid_y1 = torch.sigmoid(((height - 0.5) - y) / softness)
    valid = valid_x0 * valid_x1 * valid_y0 * valid_y1
    return grid, valid, radii


def _weighted_normalize(values: Tensor, weights: Tensor, eps: float) -> Tensor:
    weights = weights.clamp_min(eps)
    total = weights.sum(dim=-1, keepdim=True).clamp_min(eps)
    mean = (values * weights).sum(dim=-1, keepdim=True) / total
    centered = values - mean
    variance = (centered.square() * weights).sum(dim=-1, keepdim=True) / total
    return centered / torch.sqrt(variance + eps)


def _sample_shifted_profiles(profile: Tensor, shift_px2: Tensor) -> tuple[Tensor, Tensor]:
    """Sample ``profile(u + shift)`` for every candidate shift.

    ``profile`` has shape ``(B, N)`` and ``shift_px2`` has shape ``(C,)``.
    The output tensors have shape ``(B, C, N)``.
    """

    batch, count = profile.shape
    candidate_count = shift_px2.numel()
    dtype = profile.dtype
    device = profile.device
    max_index = count - 1
    positions = torch.arange(count, device=device, dtype=dtype).view(1, -1)
    du_index = shift_px2.view(-1, 1)
    shifted = positions + du_index
    x_norm = 2.0 * shifted / max(max_index, 1) - 1.0
    y_norm = torch.zeros_like(x_norm)
    grid = torch.stack((x_norm, y_norm), dim=-1).view(1, candidate_count, count, 2)
    grid = grid.expand(batch, -1, -1, -1)
    sampled = F.grid_sample(
        profile.view(batch, 1, 1, count),
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(1)
    valid = (shifted <= max_index).to(dtype).view(1, candidate_count, count)
    return sampled, valid


class DifferentiableSCalV2Estimator(nn.Module):
    """Estimate ``S`` with a stable differentiable period estimator.

    The defaults are tuned for this MZI data family, where clean-target S values
    are near 1.5e4 px^2/order. For a new optical setup, pass a wider or
    target-specific ``min_s_px2``/``max_s_px2`` range.
    """

    def __init__(
        self,
        *,
        min_radius_px: float = 24.0,
        max_radius_px: float | None = 500.0,
        num_u: int = 1024,
        num_angles: int = 160,
        min_s_px2: float = 12000.0,
        max_s_px2: float = 18000.0,
        num_s_candidates: int = 801,
        temperature: float = 0.012,
        local_temperature: float = 0.006,
        local_window_px2: float = 420.0,
        trend_window: int = 161,
        smooth_window: int = 7,
        autocorr_weight: float = 1.0,
        second_lag_weight: float = 0.35,
        spectral_weight: float = 0.12,
        edge_softness_px: float = 2.0,
        center_estimator: nn.Module | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if min_radius_px < 0:
            raise ValueError("min_radius_px must be non-negative")
        if max_radius_px is not None and max_radius_px <= min_radius_px:
            raise ValueError("max_radius_px must be greater than min_radius_px")
        if num_u < 32:
            raise ValueError("num_u must be at least 32")
        if num_angles < 8:
            raise ValueError("num_angles must be at least 8")
        if temperature <= 0 or local_temperature <= 0:
            raise ValueError("temperatures must be positive")
        if local_window_px2 <= 0:
            raise ValueError("local_window_px2 must be positive")

        self.min_radius_px = float(min_radius_px)
        self.max_radius_px = None if max_radius_px is None else float(max_radius_px)
        self.num_u = int(num_u)
        self.num_angles = int(num_angles)
        self.min_s_px2 = float(min_s_px2)
        self.max_s_px2 = float(max_s_px2)
        self.num_s_candidates = int(num_s_candidates)
        self.temperature = float(temperature)
        self.local_temperature = float(local_temperature)
        self.local_window_px2 = float(local_window_px2)
        self.trend_window = _odd_window(trend_window)
        self.smooth_window = _odd_window(smooth_window)
        self.autocorr_weight = float(autocorr_weight)
        self.second_lag_weight = float(second_lag_weight)
        self.spectral_weight = float(spectral_weight)
        self.edge_softness_px = float(edge_softness_px)
        center_max_radius = self.max_radius_px if self.max_radius_px is not None else 500.0
        self.center_estimator = center_estimator or RadialSymmetryCenterEstimator(
            search_radius_px=36.0,
            candidate_count=37,
            downsample_max_side=256,
            min_radius_px=self.min_radius_px,
            max_radius_px=center_max_radius,
            temperature=0.004,
        )
        self.eps = float(eps)

    def forward(
        self,
        image: Tensor,
        *,
        center: Tensor | None = None,
        return_dict: bool = False,
    ) -> Tensor | SCalV2Estimate:
        gray = ensure_batched_grayscale(image)
        batch, _, height, width = gray.shape
        dtype = gray.dtype
        device = gray.device

        if center is None:
            center = self.center_estimator(gray)
        center = center.to(device=device, dtype=dtype)
        if center.ndim == 1:
            center = center.unsqueeze(0)
        if center.shape != (batch, 2):
            raise ValueError("center must have shape (B,2) or (2,)")

        max_radius = (
            self.max_radius_px
            if self.max_radius_px is not None
            else 0.48 * float(min(height, width))
        )
        if max_radius <= self.min_radius_px:
            raise ValueError("max_radius_px must be greater than min_radius_px")

        min_u = self.min_radius_px * self.min_radius_px
        max_u = max_radius * max_radius
        u_values = torch.linspace(min_u, max_u, self.num_u, device=device, dtype=dtype)
        angles = torch.linspace(
            0.0,
            2.0 * math.pi,
            self.num_angles + 1,
            device=device,
            dtype=dtype,
        )[:-1]

        grid, angular_valid, radii = _polar_u_grid(
            center,
            u_values,
            angles,
            height=height,
            width=width,
            edge_softness_px=self.edge_softness_px,
        )
        samples = F.grid_sample(
            gray,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1)
        angular_weight_sum = angular_valid.sum(dim=-1).clamp_min(self.eps)
        profile = (samples * angular_valid).sum(dim=-1) / angular_weight_sum
        radial_valid = angular_valid.mean(dim=-1)

        smoothed = _smooth1d(profile, self.smooth_window)
        trend = _smooth1d(smoothed, min(self.trend_window, self.num_u - 1))
        filtered = smoothed - trend
        taper = torch.hann_window(self.num_u, periodic=False, device=device, dtype=dtype).view(1, -1)
        weights = (radial_valid * taper).clamp_min(self.eps)
        normalized = _weighted_normalize(filtered, weights, self.eps)

        candidates = _linear_candidates(
            self.min_s_px2,
            self.max_s_px2,
            self.num_s_candidates,
            device=device,
            dtype=dtype,
        )
        du = (max_u - min_u) / max(self.num_u - 1, 1)
        lag_index = candidates / max(du, self.eps)
        shifted1, valid1 = _sample_shifted_profiles(normalized, lag_index)
        shifted2, valid2 = _sample_shifted_profiles(normalized, 2.0 * lag_index)

        base = normalized[:, None, :]
        w1 = (weights[:, None, :] * valid1).clamp_min(self.eps)
        w2 = (weights[:, None, :] * valid2).clamp_min(self.eps)
        corr1_num = (base * shifted1 * w1).sum(dim=-1)
        corr1_den = torch.sqrt(
            (base.square() * w1).sum(dim=-1) * (shifted1.square() * w1).sum(dim=-1)
            + self.eps
        )
        corr2_num = (base * shifted2 * w2).sum(dim=-1)
        corr2_den = torch.sqrt(
            (base.square() * w2).sum(dim=-1) * (shifted2.square() * w2).sum(dim=-1)
            + self.eps
        )
        autocorr_scores = (
            corr1_num / corr1_den
            + self.second_lag_weight * corr2_num / corr2_den
        )

        phase = 2.0 * math.pi * u_values.view(1, -1) / candidates.view(-1, 1)
        cos_basis = torch.cos(phase)
        sin_basis = torch.sin(phase)
        real = (normalized[:, None, :] * cos_basis[None, :, :] * weights[:, None, :]).sum(dim=-1)
        imag = (normalized[:, None, :] * sin_basis[None, :, :] * weights[:, None, :]).sum(dim=-1)
        cos_power = (cos_basis[None, :, :].square() * weights[:, None, :]).sum(dim=-1)
        sin_power = (sin_basis[None, :, :].square() * weights[:, None, :]).sum(dim=-1)
        signal_power = (normalized.square() * weights).sum(dim=-1, keepdim=True)
        spectral_scores = (
            real.square() / (cos_power + self.eps)
            + imag.square() / (sin_power + self.eps)
        ) / (signal_power + self.eps)

        scores = self.autocorr_weight * autocorr_scores + self.spectral_weight * spectral_scores
        coarse_prob = torch.softmax(scores / self.temperature, dim=-1)
        coarse_s = (coarse_prob * candidates.view(1, -1)).sum(dim=-1, keepdim=True)
        local_gate = torch.exp(
            -0.5
            * ((candidates.view(1, -1) - coarse_s) / self.local_window_px2).square()
        )
        local_logits = scores / self.local_temperature + torch.log(local_gate.clamp_min(self.eps))
        probabilities = torch.softmax(local_logits, dim=-1)
        s = (probabilities * candidates.view(1, -1)).sum(dim=-1)

        if return_dict:
            return SCalV2Estimate(
                s=s,
                center=center,
                probabilities=probabilities,
                s_candidates=candidates,
                scores=scores,
                autocorrelation_scores=autocorr_scores,
                spectral_scores=spectral_scores,
                radial_profile=profile,
                filtered_profile=filtered,
                u_px2=u_values,
                radii_px=radii,
            )
        return s


def estimate_s_v2(
    image: Tensor,
    *,
    center: Tensor | None = None,
    **kwargs: object,
) -> Tensor:
    """Functional wrapper around :class:`DifferentiableSCalV2Estimator`."""

    return DifferentiableSCalV2Estimator(**kwargs)(image, center=center)

# Compatibility aliases for code that used the original S_cal.py API.
SCalEstimate = SCalV2Estimate
SEstimate = SCalV2Estimate
DifferentiableSEstimator = DifferentiableSCalV2Estimator


def estimate_s(
    image: Tensor,
    *,
    center: Tensor | None = None,
    **kwargs: object,
) -> Tensor:
    return estimate_s_v2(image, center=center, **kwargs)
