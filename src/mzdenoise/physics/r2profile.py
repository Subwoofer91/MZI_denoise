"""Differentiable radial profile and single-frequency periodic losses."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .center import build_center_estimator


@dataclass(frozen=True)
class R2ProfileConfig:
    min_radius_px: float = 24.0
    max_radius_fraction: float = 0.48
    num_angles: int = 160
    num_u: int = 1024
    trend_window: int = 161
    smooth_window: int = 7
    eps: float = 1e-6


@dataclass(frozen=True)
class R2PeriodicConfig:
    peak_search_lower_k0_ratio: float = 0.50
    peak_search_upper_k0_ratio: float = 1.50
    leakage_keep_lower_k0_ratio: float = 0.85
    leakage_keep_upper_k0_ratio: float = 1.15
    peak_temperature: float = 0.10
    spectrum_power: float = 1.0
    eps: float = 1e-8


@dataclass(frozen=True)
class R2InnerFFTPeriodicConfig:
    min_radius_px: float = 24.0
    max_radius_fraction: float = 0.30
    periods: float = 4.5
    num_angles: int = 160
    num_u: int = 512
    smooth_window: int = 1
    peak_search_lower_k0_ratio: float = 0.55
    peak_search_upper_k0_ratio: float = 1.45
    leakage_keep_lower_k0_ratio: float = 0.78
    leakage_keep_upper_k0_ratio: float = 1.22
    peak_temperature: float = 0.10
    spectrum_power: float = 1.0
    peak_weight: float = 1.0
    spread_weight: float = 1.0
    leakage_weight: float = 1.5
    eps: float = 1e-8


@dataclass(frozen=True)
class R2ProfileFeatures:
    raw: Tensor
    filtered: Tensor
    u_values: Tensor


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


def _odd_window(value: int) -> int:
    value = max(int(value), 1)
    return value if value % 2 == 1 else value + 1


def _moving_average(profile: Tensor, window: int) -> Tensor:
    window = _odd_window(window)
    if window <= 1:
        return profile
    if profile.shape[-1] <= window:
        return profile
    pad = window // 2
    weight = profile.new_ones(1, 1, window) / float(window)
    padded = F.pad(profile.unsqueeze(1), (pad, pad), mode="reflect")
    return F.conv1d(padded, weight).squeeze(1)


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


def build_r2_profile_config(config: dict[str, Any] | None = None) -> R2ProfileConfig:
    config = dict(config or {})
    allowed = {
        "min_radius_px",
        "max_radius_fraction",
        "num_angles",
        "num_u",
        "trend_window",
        "smooth_window",
        "eps",
    }
    kwargs = {key: config[key] for key in allowed if key in config}
    return R2ProfileConfig(**kwargs)


def build_r2_periodic_config(config: dict[str, Any] | None = None) -> R2PeriodicConfig:
    config = dict(config or {})
    band = config.get("band", {})
    if isinstance(band, dict):
        config.setdefault(
            "peak_search_lower_k0_ratio", band.get("peak_search_lower_k0_ratio", 0.50)
        )
        config.setdefault(
            "peak_search_upper_k0_ratio", band.get("peak_search_upper_k0_ratio", 1.50)
        )
        config.setdefault(
            "leakage_keep_lower_k0_ratio", band.get("leakage_keep_lower_k0_ratio", 0.85)
        )
        config.setdefault(
            "leakage_keep_upper_k0_ratio", band.get("leakage_keep_upper_k0_ratio", 1.15)
        )
    allowed = {
        "peak_search_lower_k0_ratio",
        "peak_search_upper_k0_ratio",
        "leakage_keep_lower_k0_ratio",
        "leakage_keep_upper_k0_ratio",
        "peak_temperature",
        "spectrum_power",
        "eps",
    }
    kwargs = {key: config[key] for key in allowed if key in config}
    return R2PeriodicConfig(**kwargs)


def build_r2_inner_fft_periodic_config(
    config: dict[str, Any] | None = None,
) -> R2InnerFFTPeriodicConfig:
    config = dict(config or {})
    band = config.get("band", {})
    if isinstance(band, dict):
        config.setdefault(
            "peak_search_lower_k0_ratio",
            band.get("peak_search_lower_k0_ratio", band.get("lower_k0_ratio", 0.55)),
        )
        config.setdefault(
            "peak_search_upper_k0_ratio",
            band.get("peak_search_upper_k0_ratio", band.get("upper_k0_ratio", 1.45)),
        )
        config.setdefault(
            "leakage_keep_lower_k0_ratio",
            band.get("leakage_keep_lower_k0_ratio", band.get("lower_k0_ratio", 0.78)),
        )
        config.setdefault(
            "leakage_keep_upper_k0_ratio",
            band.get("leakage_keep_upper_k0_ratio", band.get("upper_k0_ratio", 1.22)),
        )
    allowed = {
        "min_radius_px",
        "max_radius_fraction",
        "periods",
        "num_angles",
        "num_u",
        "smooth_window",
        "peak_search_lower_k0_ratio",
        "peak_search_upper_k0_ratio",
        "leakage_keep_lower_k0_ratio",
        "leakage_keep_upper_k0_ratio",
        "peak_temperature",
        "spectrum_power",
        "peak_weight",
        "spread_weight",
        "leakage_weight",
        "eps",
    }
    kwargs = {key: config[key] for key in allowed if key in config}
    return R2InnerFFTPeriodicConfig(**kwargs)


class R2ProfileExtractor(nn.Module):
    """Sample an angular-mean profile uniformly in ``u=r^2``."""

    def __init__(
        self,
        config: R2ProfileConfig | dict[str, Any] | None = None,
        *,
        center_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.config = (
            config if isinstance(config, R2ProfileConfig) else build_r2_profile_config(config)
        )
        center_config = dict(center_config or {})
        self.center_source = _center_source(center_config)
        self.center_estimator = build_center_estimator(center_config)

    def forward(self, image: Tensor, *, center: Tensor | None = None) -> R2ProfileFeatures:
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
        trend = _moving_average(profile, cfg.trend_window)
        filtered = profile - trend
        filtered = _moving_average(filtered, cfg.smooth_window)
        filtered = filtered - filtered.mean(dim=-1, keepdim=True)
        return R2ProfileFeatures(raw=profile, filtered=filtered, u_values=u_values)


class R2PeriodicLoss(nn.Module):
    """Constrain r2 profiles to a single physical frequency implied by ``S``."""

    def __init__(
        self,
        profile_config: R2ProfileConfig | dict[str, Any] | None = None,
        periodic_config: R2PeriodicConfig | dict[str, Any] | None = None,
        *,
        center_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.extractor = R2ProfileExtractor(profile_config, center_config=center_config)
        self.config = (
            periodic_config
            if isinstance(periodic_config, R2PeriodicConfig)
            else build_r2_periodic_config(periodic_config)
        )

    def forward(
        self,
        pred: Tensor,
        *,
        target_s: Tensor,
        center: Tensor | None = None,
    ) -> dict[str, Tensor]:
        features = self.extractor(pred, center=center)
        # CUDA FFT does not support bf16/fp16. AMP may produce the radial
        # profile in reduced precision, so keep the spectral objective in fp32.
        profile = features.filtered.float()
        dtype = torch.float32
        device = profile.device
        cfg = self.config
        with torch.autocast(device_type=device.type, enabled=False):
            window = torch.hann_window(
                profile.shape[-1],
                periodic=False,
                device=device,
                dtype=dtype,
            )
            spectrum = torch.fft.rfft(profile * window, dim=-1).abs()[..., 1:]
        if cfg.spectrum_power != 1.0:
            spectrum = spectrum.clamp_min(cfg.eps).pow(float(cfg.spectrum_power))
        spectrum = spectrum / spectrum.sum(dim=-1, keepdim=True).clamp_min(cfg.eps)

        bins = torch.arange(1, spectrum.shape[-1] + 1, device=device, dtype=dtype).view(1, -1)
        target_s = target_s.to(device=device, dtype=dtype).flatten()
        if target_s.numel() != profile.shape[0]:
            raise ValueError("target_s must have one value per batch item")
        u_values = features.u_values.to(dtype=dtype)
        total_u = u_values[-1] - u_values[0]
        k0 = total_u / target_s.clamp_min(cfg.eps)
        search = (bins >= cfg.peak_search_lower_k0_ratio * k0.view(-1, 1)) & (
            bins <= cfg.peak_search_upper_k0_ratio * k0.view(-1, 1)
        )
        logits = torch.log(spectrum.clamp_min(cfg.eps)) / max(cfg.peak_temperature, cfg.eps)
        logits = torch.where(search, logits, logits.new_full((), -1.0e4))
        probs = torch.softmax(logits, dim=-1)
        peak_k = (probs * bins).sum(dim=-1)
        peak_error = (peak_k - k0).abs() / k0.clamp_min(cfg.eps)
        spread = torch.sqrt(
            (probs * ((bins - peak_k.view(-1, 1)) / k0.view(-1, 1).clamp_min(cfg.eps)).square())
            .sum(dim=-1)
            .clamp_min(cfg.eps)
        )
        keep = (bins >= cfg.leakage_keep_lower_k0_ratio * k0.view(-1, 1)) & (
            bins <= cfg.leakage_keep_upper_k0_ratio * k0.view(-1, 1)
        )
        leakage = (spectrum * (~keep).to(dtype)).sum(dim=-1)
        return {
            "peak": peak_error,
            "spread": spread,
            "leakage": leakage,
            "peak_k": peak_k,
            "target_k0": k0,
        }


class R2SectorPeriodicLoss(nn.Module):
    """Apply the r2 single-frequency prior independently within angular sectors."""

    def __init__(
        self,
        profile_config: R2ProfileConfig | dict[str, Any] | None = None,
        sector_config: R2PeriodicConfig | dict[str, Any] | None = None,
        *,
        center_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        base = (
            dict(profile_config.__dict__)
            if isinstance(profile_config, R2ProfileConfig)
            else dict(profile_config or {})
        )
        sector_dict = (
            dict(sector_config.__dict__)
            if isinstance(sector_config, R2PeriodicConfig)
            else dict(sector_config or {})
        )
        for key in (
            "min_radius_px",
            "max_radius_fraction",
            "num_u",
            "trend_window",
            "smooth_window",
            "eps",
        ):
            if key in sector_dict:
                base[key] = sector_dict[key]
        self.profile_config = build_r2_profile_config(base)
        self.config = (
            sector_config
            if isinstance(sector_config, R2PeriodicConfig)
            else build_r2_periodic_config(sector_dict)
        )
        self.num_sectors = max(int(sector_dict.get("num_sectors", 12)), 1)
        self.angles_per_sector = max(int(sector_dict.get("angles_per_sector", 16)), 1)
        margin = float(sector_dict.get("sector_margin_fraction", 0.0))
        self.sector_margin_fraction = min(max(margin, 0.0), 0.45)
        center_config = dict(center_config or {})
        self.center_source = _center_source(center_config)
        self.center_estimator = build_center_estimator(center_config)

    def _sector_profiles(self, image: Tensor, *, center: Tensor | None) -> tuple[Tensor, Tensor]:
        gray = _ensure_batched(image)
        batch, _, height, width = gray.shape
        dtype = gray.dtype
        device = gray.device
        center = _resolve_center(gray, center, self.center_estimator, self.center_source)

        cfg = self.profile_config
        max_radius = cfg.max_radius_fraction * float(min(height, width))
        min_u = cfg.min_radius_px * cfg.min_radius_px
        max_u = max_radius * max_radius
        u_values = torch.linspace(min_u, max_u, cfg.num_u, device=device, dtype=dtype)
        radii = torch.sqrt(u_values.clamp_min(0.0))
        sector_width = 2.0 * math.pi / float(self.num_sectors)
        local = torch.linspace(
            -0.5 + self.sector_margin_fraction,
            0.5 - self.sector_margin_fraction,
            self.angles_per_sector,
            device=device,
            dtype=dtype,
        )
        sector_index = torch.arange(self.num_sectors, device=device, dtype=dtype).view(-1, 1)
        angles = ((sector_index + 0.5 + local.view(1, -1)) * sector_width).reshape(-1)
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
        samples = samples.reshape(batch, cfg.num_u, self.num_sectors, self.angles_per_sector)
        valid = valid.reshape(batch, cfg.num_u, self.num_sectors, self.angles_per_sector)
        profile = (samples * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(cfg.eps)
        profile = profile.permute(0, 2, 1).reshape(batch * self.num_sectors, cfg.num_u)
        trend = _moving_average(profile, cfg.trend_window)
        filtered = profile - trend
        filtered = _moving_average(filtered, cfg.smooth_window)
        filtered = filtered - filtered.mean(dim=-1, keepdim=True)
        return filtered.reshape(batch, self.num_sectors, cfg.num_u), u_values

    def forward(
        self,
        pred: Tensor,
        *,
        target_s: Tensor,
        center: Tensor | None = None,
    ) -> dict[str, Tensor]:
        profile, u_values = self._sector_profiles(pred, center=center)
        batch, sectors, num_u = profile.shape
        dtype = torch.float32
        device = profile.device
        cfg = self.config
        profile_flat = profile.reshape(batch * sectors, num_u).float()
        with torch.autocast(device_type=device.type, enabled=False):
            window = torch.hann_window(
                num_u,
                periodic=False,
                device=device,
                dtype=dtype,
            )
            spectrum = torch.fft.rfft(profile_flat * window, dim=-1).abs()[..., 1:]
        if cfg.spectrum_power != 1.0:
            spectrum = spectrum.clamp_min(cfg.eps).pow(float(cfg.spectrum_power))
        spectrum = spectrum / spectrum.sum(dim=-1, keepdim=True).clamp_min(cfg.eps)

        bins = torch.arange(1, spectrum.shape[-1] + 1, device=device, dtype=dtype).view(1, -1)
        target_s = target_s.to(device=device, dtype=dtype).flatten()
        if target_s.numel() != batch:
            raise ValueError("target_s must have one value per batch item")
        total_u = (
            u_values.to(device=device, dtype=dtype)[-1] - u_values.to(device=device, dtype=dtype)[0]
        )
        k0 = total_u / target_s.clamp_min(cfg.eps)
        k0_flat = k0.view(batch, 1).expand(batch, sectors).reshape(-1)
        search = (bins >= cfg.peak_search_lower_k0_ratio * k0_flat.view(-1, 1)) & (
            bins <= cfg.peak_search_upper_k0_ratio * k0_flat.view(-1, 1)
        )
        logits = torch.log(spectrum.clamp_min(cfg.eps)) / max(cfg.peak_temperature, cfg.eps)
        logits = torch.where(search, logits, logits.new_full((), -1.0e4))
        probs = torch.softmax(logits, dim=-1)
        peak_k = (probs * bins).sum(dim=-1)
        peak_error = (peak_k - k0_flat).abs() / k0_flat.clamp_min(cfg.eps)
        spread = torch.sqrt(
            (
                probs
                * ((bins - peak_k.view(-1, 1)) / k0_flat.view(-1, 1).clamp_min(cfg.eps)).square()
            )
            .sum(dim=-1)
            .clamp_min(cfg.eps)
        )
        keep = (bins >= cfg.leakage_keep_lower_k0_ratio * k0_flat.view(-1, 1)) & (
            bins <= cfg.leakage_keep_upper_k0_ratio * k0_flat.view(-1, 1)
        )
        leakage = (spectrum * (~keep).to(dtype)).sum(dim=-1)
        return {
            "peak": peak_error.reshape(batch, sectors).mean(dim=-1),
            "spread": spread.reshape(batch, sectors).mean(dim=-1),
            "leakage": leakage.reshape(batch, sectors).mean(dim=-1),
            "peak_k": peak_k.reshape(batch, sectors).mean(dim=-1),
            "target_k0": k0,
        }


class R2InnerFFTPeriodicLoss(nn.Module):
    """Constrain only the inner rings through an FFT-domain single-frequency prior."""

    def __init__(
        self,
        config: R2InnerFFTPeriodicConfig | dict[str, Any] | None = None,
        *,
        center_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.config = (
            config
            if isinstance(config, R2InnerFFTPeriodicConfig)
            else build_r2_inner_fft_periodic_config(config)
        )
        center_config = dict(center_config or {})
        self.center_source = _center_source(center_config)
        self.center_estimator = build_center_estimator(center_config)

    def _inner_profile(
        self,
        image: Tensor,
        *,
        target_s: Tensor,
        center: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        gray = _ensure_batched(image)
        batch, _, height, width = gray.shape
        device = gray.device
        dtype = gray.dtype
        cfg = self.config
        center = _resolve_center(gray, center, self.center_estimator, self.center_source)
        target_s = target_s.to(device=device, dtype=dtype).flatten()
        if target_s.numel() != batch:
            raise ValueError("target_s must have one value per batch item")

        min_u = float(cfg.min_radius_px) * float(cfg.min_radius_px)
        max_radius = float(cfg.max_radius_fraction) * float(min(height, width))
        max_u_limit = max_radius * max_radius
        inner_span = (float(cfg.periods) * target_s).clamp_min(cfg.eps)
        limit_span = target_s.new_full((batch,), max(max_u_limit - min_u, cfg.eps))
        span = torch.minimum(inner_span, limit_span).clamp_min(cfg.eps)
        unit = torch.linspace(0.0, 1.0, cfg.num_u, device=device, dtype=dtype).view(1, -1)
        u_values = target_s.new_full((batch, 1), min_u) + unit * span.view(batch, 1)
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
        radius = radii.unsqueeze(-1)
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
        profile = _moving_average(profile, cfg.smooth_window)
        profile = profile - profile.mean(dim=-1, keepdim=True)
        return profile, span

    def forward(
        self,
        pred: Tensor,
        *,
        target_s: Tensor,
        center: Tensor | None = None,
    ) -> dict[str, Tensor]:
        profile, span = self._inner_profile(pred, target_s=target_s, center=center)
        device = profile.device
        dtype = torch.float32
        cfg = self.config
        with torch.autocast(device_type=device.type, enabled=False):
            profile = profile.float()
            window = torch.hann_window(
                profile.shape[-1],
                periodic=False,
                device=device,
                dtype=dtype,
            )
            spectrum = torch.fft.rfft(profile * window, dim=-1).abs()[..., 1:]
        if cfg.spectrum_power != 1.0:
            spectrum = spectrum.clamp_min(cfg.eps).pow(float(cfg.spectrum_power))
        spectrum = spectrum / spectrum.sum(dim=-1, keepdim=True).clamp_min(cfg.eps)

        bins = torch.arange(1, spectrum.shape[-1] + 1, device=device, dtype=dtype).view(1, -1)
        target_s = target_s.to(device=device, dtype=dtype).flatten()
        k0 = span.to(device=device, dtype=dtype) / target_s.clamp_min(cfg.eps)
        search = (bins >= cfg.peak_search_lower_k0_ratio * k0.view(-1, 1)) & (
            bins <= cfg.peak_search_upper_k0_ratio * k0.view(-1, 1)
        )
        logits = torch.log(spectrum.clamp_min(cfg.eps)) / max(cfg.peak_temperature, cfg.eps)
        logits = torch.where(search, logits, logits.new_full((), -1.0e4))
        probs = torch.softmax(logits, dim=-1)
        peak_k = (probs * bins).sum(dim=-1)
        peak_error = (peak_k - k0).abs() / k0.clamp_min(cfg.eps)
        spread = torch.sqrt(
            (probs * ((bins - peak_k.view(-1, 1)) / k0.view(-1, 1).clamp_min(cfg.eps)).square())
            .sum(dim=-1)
            .clamp_min(cfg.eps)
        )
        keep = (bins >= cfg.leakage_keep_lower_k0_ratio * k0.view(-1, 1)) & (
            bins <= cfg.leakage_keep_upper_k0_ratio * k0.view(-1, 1)
        )
        leakage = (spectrum * (~keep).to(dtype)).sum(dim=-1)
        loss = (
            float(cfg.peak_weight) * peak_error
            + float(cfg.spread_weight) * spread
            + float(cfg.leakage_weight) * leakage
        )
        return {
            "loss": loss,
            "peak": peak_error,
            "spread": spread,
            "leakage": leakage,
            "peak_k": peak_k,
            "target_k0": k0,
        }
