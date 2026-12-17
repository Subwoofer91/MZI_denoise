"""Differentiable r^2-domain FFT features for MZI ring images."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .center import build_center_estimator


@dataclass(frozen=True)
class R2FFTConfig:
    min_radius_px: float = 20.0
    max_radius_fraction: float = 0.48
    num_angles: int = 128
    num_u: int = 384
    eps: float = 1e-8
    lower_k0_ratio: float = 0.5
    upper_k0_ratio: float = 2.0


def build_r2fft_config(config: dict[str, Any] | None = None) -> R2FFTConfig:
    config = dict(config or {})
    band = config.get("band", {})
    if isinstance(band, dict):
        config.setdefault("lower_k0_ratio", band.get("lower_k0_ratio", 0.5))
        config.setdefault("upper_k0_ratio", band.get("upper_k0_ratio", 2.0))
    allowed = {
        "min_radius_px",
        "max_radius_fraction",
        "num_angles",
        "num_u",
        "eps",
        "lower_k0_ratio",
        "upper_k0_ratio",
    }
    kwargs = {key: config[key] for key in allowed if key in config}
    return R2FFTConfig(**kwargs)


def _ensure_batched(image: Tensor) -> Tensor:
    if image.ndim == 2:
        return image.unsqueeze(0).unsqueeze(0)
    if image.ndim == 3:
        return image.unsqueeze(1)
    if image.ndim == 4:
        if image.shape[1] == 1:
            return image
        return image.mean(dim=1, keepdim=True)
    raise ValueError("image must have shape (H,W), (B,H,W), or (B,C,H,W)")


def _center_source(center_config: dict[str, Any] | None) -> str:
    center_config = dict(center_config or {})
    return str(center_config.get("source", center_config.get("center_source", "estimated"))).lower()


def _geometric_center(gray: Tensor) -> Tensor:
    batch, _, height, width = gray.shape
    return gray.new_tensor([[(float(width) - 1.0) * 0.5, (float(height) - 1.0) * 0.5]]).expand(
        batch, 2
    )


def _resolve_center(
    gray: Tensor,
    center: Tensor | None,
    center_estimator: nn.Module,
    center_source: str,
) -> Tensor:
    if center is None:
        if center_source in {"geometric", "geometric_center", "image_center", "fixed_center"}:
            center = _geometric_center(gray)
        else:
            center = center_estimator(gray)
    center = center.to(device=gray.device, dtype=gray.dtype)
    if center.ndim == 1:
        center = center.unsqueeze(0)
    if center.shape != (gray.shape[0], 2):
        raise ValueError("center must have shape (B,2) or (2,)")
    return center


class R2FFTFeatureExtractor(nn.Module):
    """Extract normalized radial FFT magnitudes after re-sampling in ``u=r^2``."""

    def __init__(
        self,
        config: R2FFTConfig | dict[str, Any] | None = None,
        *,
        center_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.config = config if isinstance(config, R2FFTConfig) else build_r2fft_config(config)
        center_config = dict(center_config or {})
        self.center_source = _center_source(center_config)
        self.center_estimator = build_center_estimator(center_config)

    def forward(self, image: Tensor, *, center: Tensor | None = None) -> Tensor:
        gray = _ensure_batched(image)
        batch, _, height, width = gray.shape
        dtype = gray.dtype
        device = gray.device
        center = _resolve_center(gray, center, self.center_estimator, self.center_source)

        cfg = self.config
        max_radius = cfg.max_radius_fraction * float(min(height, width))
        min_u = cfg.min_radius_px * cfg.min_radius_px
        max_u = max_radius * max_radius
        u_values = torch.linspace(min_u, max_u, cfg.num_u, device=device, dtype=dtype)
        radii = torch.sqrt(u_values.clamp_min(0.0))
        angles = torch.linspace(
            0.0,
            2.0 * math.pi,
            cfg.num_angles + 1,
            device=device,
            dtype=dtype,
        )[:-1]

        cos = torch.cos(angles).view(1, 1, -1)
        sin = torch.sin(angles).view(1, 1, -1)
        radius = radii.view(1, -1, 1)
        x = center[:, 0].view(batch, 1, 1) + radius * cos
        y = center[:, 1].view(batch, 1, 1) + radius * sin
        grid = torch.stack(
            (
                2.0 * x / max(width - 1, 1) - 1.0,
                2.0 * y / max(height - 1, 1) - 1.0,
            ),
            dim=-1,
        )
        valid = ((x >= 0.0) & (x <= float(width - 1)) & (y >= 0.0) & (y <= float(height - 1))).to(
            dtype
        )
        samples = F.grid_sample(
            gray,
            grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).squeeze(1)
        profile = (samples * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(cfg.eps)
        profile = profile - profile.mean(dim=-1, keepdim=True)
        profile = profile * torch.hann_window(cfg.num_u, periodic=False, device=device, dtype=dtype)
        magnitudes = torch.fft.rfft(profile, dim=-1).abs()
        if magnitudes.shape[-1] <= 1:
            raise ValueError("num_u is too small for FFT feature extraction")
        magnitudes = magnitudes[..., 1:]
        return magnitudes / magnitudes.sum(dim=-1, keepdim=True).clamp_min(cfg.eps)

    def physical_band_mask(
        self,
        target_s: Tensor,
        *,
        image_height: int,
        image_width: int,
        feature_count: int,
    ) -> Tensor:
        cfg = self.config
        device = target_s.device
        dtype = target_s.dtype
        max_radius = cfg.max_radius_fraction * float(min(image_height, image_width))
        total_u = max_radius * max_radius - cfg.min_radius_px * cfg.min_radius_px
        k0 = total_u / target_s.clamp_min(cfg.eps)
        indices = torch.arange(1, feature_count + 1, device=device, dtype=dtype).view(1, -1)
        lower = cfg.lower_k0_ratio * k0.view(-1, 1)
        upper = cfg.upper_k0_ratio * k0.view(-1, 1)
        return ((indices >= lower) & (indices <= upper)).to(dtype)


def r2fft_l1_loss(
    pred: Tensor,
    target: Tensor,
    *,
    target_s: Tensor,
    extractor: R2FFTFeatureExtractor,
    target_features: Tensor | None = None,
    center: Tensor | None = None,
) -> Tensor:
    return r2fft_l1_per_sample(
        pred,
        target,
        target_s=target_s,
        extractor=extractor,
        target_features=target_features,
        center=center,
    ).mean()


def r2fft_l1_per_sample(
    pred: Tensor,
    target: Tensor,
    *,
    target_s: Tensor,
    extractor: R2FFTFeatureExtractor,
    target_features: Tensor | None = None,
    center: Tensor | None = None,
) -> Tensor:
    """Return the target-band r2-FFT L1 error for each batch item."""

    pred_features = extractor(pred, center=center)
    if target_features is None:
        with torch.no_grad():
            target_features = extractor(target, center=center)
    target_features = target_features.to(device=pred_features.device, dtype=pred_features.dtype)
    if target_features.ndim == 1:
        target_features = target_features.unsqueeze(0)
    if target_features.shape != pred_features.shape:
        raise ValueError(
            f"target FFT features shape {tuple(target_features.shape)} does not match "
            f"prediction shape {tuple(pred_features.shape)}"
        )

    image = _ensure_batched(pred)
    mask = extractor.physical_band_mask(
        target_s.to(device=pred_features.device, dtype=pred_features.dtype),
        image_height=image.shape[-2],
        image_width=image.shape[-1],
        feature_count=pred_features.shape[-1],
    )
    diff = (pred_features - target_features).abs() * mask
    return diff.sum(dim=-1) / mask.sum(dim=-1).clamp_min(extractor.config.eps)
