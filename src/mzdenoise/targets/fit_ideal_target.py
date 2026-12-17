"""Fit and render ideal MZI ring targets from pseudo-clean target images."""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from mzdenoise.config import (
    Config,
    load_config,
    relative_to_root,
    resolve_data_path,
    resolve_datasets_root,
)
from mzdenoise.io.images import load_grayscale_image, save_grayscale_tensor
from mzdenoise.physics.center import build_center_estimator, ensure_batched_grayscale

TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class IdealTargetConfig:
    """Configuration for per-image ideal target fitting."""

    pixel_pitch_um: float = 3.45
    min_radius_px: float = 24.0
    max_radius_px: float | None = 500.0
    num_u: int = 4096
    num_angles: int = 192
    smooth_window: int = 17
    trend_window: int = 641
    ring_prominence_sigma: float = 0.75
    ring_prominence_min: float = 0.0
    min_ring_spacing_s_fraction: float = 0.22
    edge_exclusion_fraction: float = 0.015
    max_observations: int = 128
    s_min_px2: float | None = None
    s_max_px2: float | None = None
    s_search_half_width_fraction: float = 0.15
    coarse_s_candidates: int = 401
    optimize_steps: int = 800
    learning_rate: float = 0.05
    huber_beta: float = 0.01
    s_prior_weight: float = 0.02
    eps: float = 1e-8


@dataclass(frozen=True)
class RadialProfile:
    u_px2: Tensor
    radii_px: Tensor
    raw_profile: Tensor
    smooth_profile: Tensor
    trend_profile: Tensor
    filtered_profile: Tensor


@dataclass(frozen=True)
class RingObservation:
    u_px2: float
    radius_px: float
    kind: str
    phase_rad: float
    prominence: float


@dataclass(frozen=True)
class IdealFitResult:
    s_px2: float
    phi_rad: float
    bright_c_px2: float
    center_x_px: float
    center_y_px: float
    pixel_pitch_um: float
    target_s_reference_px2: float | None
    loss_total: float
    loss_ring: float
    loss_s_prior: float
    mean_abs_u_deviation_px2: float
    mean_abs_u_deviation_fraction_of_s: float
    mean_abs_radius_deviation_px: float
    ring_count: int
    width: int
    height: int
    min_radius_px: float
    max_radius_px: float
    optimize_steps: int

    @property
    def s_um2(self) -> float:
        return self.s_px2 * self.pixel_pitch_um * self.pixel_pitch_um

    @property
    def phi_cycles(self) -> float:
        return self.phi_rad / TWO_PI

    @property
    def target_s_relative_delta(self) -> float | None:
        if self.target_s_reference_px2 is None:
            return None
        return (self.s_px2 - self.target_s_reference_px2) / self.target_s_reference_px2


def build_ideal_target_config(config: Config | dict[str, Any] | None = None) -> IdealTargetConfig:
    """Build ideal-target fitting config from a full project config or a flat mapping."""

    source = dict(config or {})
    if "physics" in source:
        physics = source.get("physics", {})
        if not isinstance(physics, dict):
            raise ValueError("config.physics must be a mapping")
        ideal = dict(physics.get("ideal_target", {}))
        s_cal = physics.get("s_cal", {})
        if isinstance(s_cal, dict):
            ideal.setdefault("min_radius_px", s_cal.get("min_radius_px", 24.0))
            ideal.setdefault("max_radius_px", s_cal.get("max_radius_px", 500.0))
            ideal.setdefault("s_min_px2", s_cal.get("min_s_px2"))
            ideal.setdefault("s_max_px2", s_cal.get("max_s_px2"))
    else:
        ideal = source

    allowed = set(IdealTargetConfig.__dataclass_fields__)
    kwargs = {key: ideal[key] for key in allowed if key in ideal and ideal[key] is not None}
    return IdealTargetConfig(**kwargs)


def _odd_window(value: int, count: int) -> int:
    value = max(1, int(value))
    if value % 2 == 0:
        value += 1
    max_window = max(1, 2 * max(count - 1, 0) + 1)
    return min(value, max_window)


def _gaussian_kernel1d(window: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    window = max(1, int(window))
    if window <= 1:
        return torch.ones((1, 1, 1), device=device, dtype=dtype)
    half = window // 2
    sigma = max(window / 5.0, 0.5)
    x = torch.arange(-half, half + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (x / sigma).square())
    kernel = kernel / kernel.sum().clamp_min(torch.finfo(dtype).eps)
    return kernel.view(1, 1, -1)


def _smooth1d(values: Tensor, window: int) -> Tensor:
    if values.ndim != 2:
        raise ValueError("values must have shape (B,N)")
    count = values.shape[-1]
    window = _odd_window(window, count)
    if window <= 1 or count <= 1:
        return values
    half = min(window // 2, count - 1)
    if half <= 0:
        return values
    kernel = _gaussian_kernel1d(2 * half + 1, device=values.device, dtype=values.dtype)
    padded = F.pad(values.unsqueeze(1), (half, half), mode="reflect")
    return F.conv1d(padded, kernel).squeeze(1)


def sample_radial_profile_u(
    image: Tensor,
    center: Tensor,
    config: IdealTargetConfig,
) -> RadialProfile:
    """Sample an angular-mean radial profile uniformly in ``u = r^2``."""

    gray = ensure_batched_grayscale(image).float()
    if gray.shape[0] != 1:
        raise ValueError("ideal target fitting expects one image")
    batch, _, height, width = gray.shape
    device = gray.device
    dtype = gray.dtype
    center = center.to(device=device, dtype=dtype)
    if center.ndim == 1:
        center = center.unsqueeze(0)
    if center.shape != (batch, 2):
        raise ValueError("center must have shape (2,) or (1,2)")

    max_radius = (
        float(config.max_radius_px)
        if config.max_radius_px is not None
        else 0.48 * float(min(height, width))
    )
    if max_radius <= config.min_radius_px:
        raise ValueError("max_radius_px must be greater than min_radius_px")

    min_u = float(config.min_radius_px) ** 2
    max_u = max_radius * max_radius
    u_values = torch.linspace(min_u, max_u, int(config.num_u), device=device, dtype=dtype)
    radii = torch.sqrt(u_values.clamp_min(0.0))
    angles = torch.linspace(0.0, TWO_PI, int(config.num_angles) + 1, device=device, dtype=dtype)[
        :-1
    ]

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
    valid = ((x >= 0.0) & (x <= float(width - 1)) & (y >= 0.0) & (y <= float(height - 1))).to(dtype)
    samples = F.grid_sample(
        gray,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    ).squeeze(1)
    profile = (samples * valid).sum(dim=-1) / valid.sum(dim=-1).clamp_min(float(config.eps))
    smooth = _smooth1d(profile, int(config.smooth_window))
    trend = _smooth1d(smooth, int(config.trend_window))
    filtered = smooth - trend

    return RadialProfile(
        u_px2=u_values.detach().cpu(),
        radii_px=radii.detach().cpu(),
        raw_profile=profile.squeeze(0).detach().cpu(),
        smooth_profile=smooth.squeeze(0).detach().cpu(),
        trend_profile=trend.squeeze(0).detach().cpu(),
        filtered_profile=filtered.squeeze(0).detach().cpu(),
    )


def _robust_sigma(values: np.ndarray, eps: float) -> float:
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    sigma = mad / 0.67448975 if mad > eps else float(np.std(values))
    return max(sigma, eps)


def _refine_extremum_u(u_values: np.ndarray, values: np.ndarray, index: int) -> float:
    left = float(values[index - 1])
    mid = float(values[index])
    right = float(values[index + 1])
    denom = left - 2.0 * mid + right
    if abs(denom) < 1e-12:
        return float(u_values[index])
    offset = 0.5 * (left - right) / denom
    offset = float(np.clip(offset, -0.5, 0.5))
    local_du = 0.5 * float(u_values[index + 1] - u_values[index - 1])
    return float(u_values[index] + offset * local_du)


def extract_ring_observations(
    profile: RadialProfile,
    *,
    s_reference_px2: float,
    config: IdealTargetConfig,
) -> list[RingObservation]:
    """Extract bright and dark ring extrema from a filtered r^2 radial profile."""

    u_values = profile.u_px2.numpy().astype(np.float64)
    values = profile.filtered_profile.numpy().astype(np.float64)
    count = len(values)
    if count < 3:
        raise ValueError("radial profile is too short to extract ring observations")

    edge = int(round(count * float(config.edge_exclusion_fraction)))
    start = max(1, edge)
    stop = min(count - 1, count - edge)
    sigma = _robust_sigma(values[start:stop], float(config.eps))
    threshold = max(float(config.ring_prominence_min), float(config.ring_prominence_sigma) * sigma)

    candidates: list[RingObservation] = []
    for index in range(start, stop):
        value = float(values[index])
        previous_value = float(values[index - 1])
        next_value = float(values[index + 1])
        if value > threshold and value >= previous_value and value > next_value:
            u_refined = _refine_extremum_u(u_values, values, index)
            candidates.append(
                RingObservation(
                    u_px2=u_refined,
                    radius_px=math.sqrt(max(u_refined, 0.0)),
                    kind="bright",
                    phase_rad=0.0,
                    prominence=abs(value),
                )
            )
        elif -value > threshold and value <= previous_value and value < next_value:
            u_refined = _refine_extremum_u(u_values, values, index)
            candidates.append(
                RingObservation(
                    u_px2=u_refined,
                    radius_px=math.sqrt(max(u_refined, 0.0)),
                    kind="dark",
                    phase_rad=math.pi,
                    prominence=abs(value),
                )
            )

    min_spacing = float(config.min_ring_spacing_s_fraction) * float(s_reference_px2)
    kept: list[RingObservation] = []
    for candidate in sorted(candidates, key=lambda item: item.prominence, reverse=True):
        if all(abs(candidate.u_px2 - item.u_px2) >= min_spacing for item in kept):
            kept.append(candidate)
        if len(kept) >= int(config.max_observations):
            break

    return sorted(kept, key=lambda item: item.u_px2)


def _wrap_angle_np(values: np.ndarray) -> np.ndarray:
    return np.arctan2(np.sin(values), np.cos(values))


def _wrap_angle_torch(values: Tensor) -> Tensor:
    return torch.atan2(torch.sin(values), torch.cos(values))


def _phase_for_s(observations: list[RingObservation], s_px2: float) -> float:
    u_values = np.array([item.u_px2 for item in observations], dtype=np.float64)
    labels = np.array([item.phase_rad for item in observations], dtype=np.float64)
    weights = np.array([item.prominence for item in observations], dtype=np.float64)
    angles = labels - TWO_PI * u_values / float(s_px2)
    real = float(np.sum(weights * np.cos(angles)))
    imag = float(np.sum(weights * np.sin(angles)))
    return float(math.atan2(imag, real) % TWO_PI)


def _normalized_ring_loss_np(
    observations: list[RingObservation],
    *,
    s_px2: float,
    phi_rad: float,
    s_reference_px2: float | None,
    s_prior_weight: float,
    huber_beta: float,
) -> tuple[float, float, float]:
    u_values = np.array([item.u_px2 for item in observations], dtype=np.float64)
    labels = np.array([item.phase_rad for item in observations], dtype=np.float64)
    weights = np.array([item.prominence for item in observations], dtype=np.float64)
    theta = TWO_PI * u_values / float(s_px2) + float(phi_rad) - labels
    phase_residual = _wrap_angle_np(theta)
    normalized = np.abs(phase_residual) / TWO_PI
    if huber_beta > 0.0:
        ring_terms = np.where(
            normalized < huber_beta,
            0.5 * normalized * normalized / huber_beta,
            normalized - 0.5 * huber_beta,
        )
    else:
        ring_terms = normalized
    ring_loss = float(np.sum(ring_terms * weights) / max(np.sum(weights), 1e-12))
    prior_loss = 0.0
    if s_reference_px2 is not None and s_prior_weight > 0.0:
        prior_loss = (
            float(s_prior_weight)
            * ((float(s_px2) - float(s_reference_px2)) / float(s_reference_px2)) ** 2
        )
    return ring_loss + prior_loss, ring_loss, prior_loss


def _estimate_s_from_observations(observations: list[RingObservation]) -> float:
    estimates: list[float] = []
    all_u = np.array([item.u_px2 for item in observations], dtype=np.float64)
    if len(all_u) > 1:
        estimates.extend((2.0 * np.diff(np.sort(all_u))).tolist())
    for kind in ("bright", "dark"):
        typed = np.array(
            [item.u_px2 for item in observations if item.kind == kind], dtype=np.float64
        )
        if len(typed) > 1:
            estimates.extend(np.diff(np.sort(typed)).tolist())
    estimates = [value for value in estimates if np.isfinite(value) and value > 0.0]
    if not estimates:
        raise ValueError("cannot estimate S from fewer than two ring observations")
    return float(np.median(estimates))


def _resolve_s_bounds(config: IdealTargetConfig, s_reference_px2: float) -> tuple[float, float]:
    half_width = max(float(config.s_search_half_width_fraction), 1e-6)
    lower = (
        float(config.s_min_px2)
        if config.s_min_px2 is not None
        else s_reference_px2 * (1.0 - half_width)
    )
    upper = (
        float(config.s_max_px2)
        if config.s_max_px2 is not None
        else s_reference_px2 * (1.0 + half_width)
    )
    if lower <= 0.0 or upper <= lower:
        raise ValueError("S bounds must satisfy 0 < s_min_px2 < s_max_px2")
    return lower, upper


def _coarse_initial_parameters(
    observations: list[RingObservation],
    *,
    config: IdealTargetConfig,
    s_reference_px2: float,
) -> tuple[float, float]:
    s_min, s_max = _resolve_s_bounds(config, s_reference_px2)
    count = max(3, int(config.coarse_s_candidates))
    candidates = np.linspace(s_min, s_max, count, dtype=np.float64)
    best_loss = math.inf
    best_s = float(np.clip(s_reference_px2, s_min, s_max))
    best_phi = _phase_for_s(observations, best_s)
    for s_value in candidates:
        phi_value = _phase_for_s(observations, float(s_value))
        loss, _, _ = _normalized_ring_loss_np(
            observations,
            s_px2=float(s_value),
            phi_rad=phi_value,
            s_reference_px2=s_reference_px2,
            s_prior_weight=float(config.s_prior_weight),
            huber_beta=float(config.huber_beta),
        )
        if loss < best_loss:
            best_loss = loss
            best_s = float(s_value)
            best_phi = phi_value
    return best_s, best_phi


def _matched_ring_rows(
    observations: list[RingObservation],
    *,
    s_px2: float,
    phi_rad: float,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for index, item in enumerate(observations):
        theta = TWO_PI * item.u_px2 / s_px2 + phi_rad - item.phase_rad
        phase_residual = math.atan2(math.sin(theta), math.cos(theta))
        u_delta = phase_residual * s_px2 / TWO_PI
        fitted_u = item.u_px2 - u_delta
        fitted_radius = math.sqrt(max(fitted_u, 0.0))
        rows.append(
            {
                "ring_index": index,
                "kind": item.kind,
                "observed_u_px2": item.u_px2,
                "observed_radius_px": item.radius_px,
                "fitted_u_px2": fitted_u,
                "fitted_radius_px": fitted_radius,
                "delta_u_px2": u_delta,
                "delta_u_fraction_of_s": u_delta / s_px2,
                "delta_radius_px": item.radius_px - fitted_radius,
                "phase_residual_rad": phase_residual,
                "prominence": item.prominence,
            }
        )
    return rows


def fit_ideal_lattice(
    observations: list[RingObservation],
    *,
    center: Tensor,
    width: int,
    height: int,
    config: IdealTargetConfig,
    s_reference_px2: float | None = None,
) -> IdealFitResult:
    """Fit one image-specific ``S`` and center phase ``phi`` to ring observations."""

    if len(observations) < 4:
        raise ValueError(
            f"need at least four ring observations to fit an ideal target, got {len(observations)}"
        )
    if s_reference_px2 is None:
        s_reference_px2 = _estimate_s_from_observations(observations)
    s_reference_px2 = float(s_reference_px2)
    s_min, s_max = _resolve_s_bounds(config, s_reference_px2)
    s0, phi0 = _coarse_initial_parameters(
        observations,
        config=config,
        s_reference_px2=s_reference_px2,
    )

    u_values = torch.tensor([item.u_px2 for item in observations], dtype=torch.float64)
    labels = torch.tensor([item.phase_rad for item in observations], dtype=torch.float64)
    weights = torch.tensor([item.prominence for item in observations], dtype=torch.float64)
    weights = weights / weights.median().clamp_min(float(config.eps))
    weights = weights.clamp(0.2, 5.0)

    ratio = (s0 - s_min) / (s_max - s_min)
    ratio = float(np.clip(ratio, 1e-5, 1.0 - 1e-5))
    raw_s = torch.tensor(math.log(ratio / (1.0 - ratio)), dtype=torch.float64, requires_grad=True)
    raw_phi = torch.tensor(phi0, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([raw_s, raw_phi], lr=float(config.learning_rate))

    def current_s() -> Tensor:
        return torch.tensor(s_min, dtype=torch.float64) + torch.tensor(
            s_max - s_min, dtype=torch.float64
        ) * torch.sigmoid(raw_s)

    loss_total = torch.tensor(0.0, dtype=torch.float64)
    loss_ring = torch.tensor(0.0, dtype=torch.float64)
    loss_prior = torch.tensor(0.0, dtype=torch.float64)
    for _ in range(int(config.optimize_steps)):
        optimizer.zero_grad()
        s_value = current_s()
        theta = TWO_PI * u_values / s_value + raw_phi - labels
        phase_residual = _wrap_angle_torch(theta)
        normalized = torch.abs(phase_residual) / TWO_PI
        if config.huber_beta > 0.0:
            beta = torch.tensor(float(config.huber_beta), dtype=torch.float64)
            per_ring = torch.where(
                normalized < beta,
                0.5 * normalized.square() / beta,
                normalized - 0.5 * beta,
            )
        else:
            per_ring = normalized
        loss_ring = (per_ring * weights).sum() / weights.sum().clamp_min(float(config.eps))
        loss_prior = torch.tensor(0.0, dtype=torch.float64)
        if config.s_prior_weight > 0.0:
            loss_prior = (
                float(config.s_prior_weight)
                * ((s_value - s_reference_px2) / s_reference_px2).square()
            )
        loss_total = loss_ring + loss_prior
        loss_total.backward()
        optimizer.step()
        with torch.no_grad():
            raw_phi.copy_(_wrap_angle_torch(raw_phi))

    s_fit = float(current_s().detach().item())
    phi_fit = float(raw_phi.detach().item() % TWO_PI)
    ring_rows = _matched_ring_rows(observations, s_px2=s_fit, phi_rad=phi_fit)
    abs_u = [abs(float(row["delta_u_px2"])) for row in ring_rows]
    abs_radius = [abs(float(row["delta_radius_px"])) for row in ring_rows]
    center_cpu = center.detach().cpu().float().flatten()
    if center_cpu.numel() != 2:
        raise ValueError("center must contain two values")

    return IdealFitResult(
        s_px2=s_fit,
        phi_rad=phi_fit,
        bright_c_px2=((-phi_fit / TWO_PI) % 1.0) * s_fit,
        center_x_px=float(center_cpu[0].item()),
        center_y_px=float(center_cpu[1].item()),
        pixel_pitch_um=float(config.pixel_pitch_um),
        target_s_reference_px2=s_reference_px2,
        loss_total=float(loss_total.detach().item()),
        loss_ring=float(loss_ring.detach().item()),
        loss_s_prior=float(loss_prior.detach().item()),
        mean_abs_u_deviation_px2=float(np.mean(abs_u)),
        mean_abs_u_deviation_fraction_of_s=float(np.mean(abs_u) / s_fit),
        mean_abs_radius_deviation_px=float(np.mean(abs_radius)),
        ring_count=len(observations),
        width=int(width),
        height=int(height),
        min_radius_px=float(config.min_radius_px),
        max_radius_px=float(
            config.max_radius_px if config.max_radius_px is not None else 0.48 * min(height, width)
        ),
        optimize_steps=int(config.optimize_steps),
    )


def generate_ideal_image(
    *,
    width: int,
    height: int,
    center_x_px: float,
    center_y_px: float,
    s_px2: float,
    phi_rad: float,
    device: str | torch.device = "cpu",
) -> Tensor:
    """Render ``I = 0.5 + 0.5 cos(2*pi*r^2/S + phi)`` as a ``(1,H,W)`` tensor."""

    dtype = torch.float32
    device = torch.device(device)
    y, x = torch.meshgrid(
        torch.arange(int(height), device=device, dtype=dtype),
        torch.arange(int(width), device=device, dtype=dtype),
        indexing="ij",
    )
    u_px2 = (x - float(center_x_px)).square() + (y - float(center_y_px)).square()
    image = 0.5 + 0.5 * torch.cos(TWO_PI * u_px2 / float(s_px2) + float(phi_rad))
    return image.unsqueeze(0).clamp(0.0, 1.0)


def lookup_target_s(
    target_table: Path,
    image_path: Path,
    *,
    datasets_root: Path,
) -> float | None:
    if not target_table.exists():
        return None
    image_path = image_path.resolve()
    relative_image = relative_to_root(image_path, datasets_root)
    with target_table.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            row_path = str(row.get("target_image_path", ""))
            if row_path == relative_image or Path(row_path).name == image_path.name:
                value = row.get("target_s")
                return float(value) if value not in (None, "") else None
    return None


def result_to_row(
    result: IdealFitResult,
    *,
    source_image: Path,
    ideal_image: Path,
    rings_csv: Path,
    datasets_root: Path,
) -> dict[str, str]:
    relative_delta = result.target_s_relative_delta
    return {
        "source_image_path": relative_to_root(source_image, datasets_root),
        "ideal_image_path": relative_to_root(ideal_image, datasets_root),
        "rings_csv_path": relative_to_root(rings_csv, datasets_root),
        "center_x_px": f"{result.center_x_px:.8f}",
        "center_y_px": f"{result.center_y_px:.8f}",
        "s_px2_per_order": f"{result.s_px2:.8f}",
        "s_um2_per_order": f"{result.s_um2:.8f}",
        "phi_rad": f"{result.phi_rad:.12f}",
        "phi_cycles": f"{result.phi_cycles:.12f}",
        "bright_c_px2": f"{result.bright_c_px2:.8f}",
        "pixel_pitch_um": f"{result.pixel_pitch_um:.8f}",
        "target_s_reference_px2": (
            "" if result.target_s_reference_px2 is None else f"{result.target_s_reference_px2:.8f}"
        ),
        "target_s_relative_delta": "" if relative_delta is None else f"{relative_delta:.12f}",
        "loss_total": f"{result.loss_total:.12f}",
        "loss_ring": f"{result.loss_ring:.12f}",
        "loss_s_prior": f"{result.loss_s_prior:.12f}",
        "mean_abs_u_deviation_px2": f"{result.mean_abs_u_deviation_px2:.8f}",
        "mean_abs_u_deviation_fraction_of_s": (f"{result.mean_abs_u_deviation_fraction_of_s:.12f}"),
        "mean_abs_radius_deviation_px": f"{result.mean_abs_radius_deviation_px:.8f}",
        "ring_count": str(result.ring_count),
        "width": str(result.width),
        "height": str(result.height),
        "min_radius_px": f"{result.min_radius_px:.8f}",
        "max_radius_px": f"{result.max_radius_px:.8f}",
        "optimize_steps": str(result.optimize_steps),
        "ideal_formula": "0.5+0.5*cos(2*pi*r_px2/S_px2+phi)",
    }


def write_params_csv(path: Path, row: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)


def write_rings_csv(
    path: Path,
    observations: list[RingObservation],
    *,
    s_px2: float,
    phi_rad: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = _matched_ring_rows(observations, s_px2=s_px2, phi_rad=phi_rad)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _default_output_paths(image_path: Path, output_dir: Path | None) -> tuple[Path, Path, Path]:
    directory = output_dir or image_path.parent
    stem = image_path.stem
    if stem.endswith("_clean_target"):
        stem = stem[: -len("_clean_target")]
    base = f"{stem}_ideal"
    return (
        directory / f"{base}.png",
        directory / f"{base}_params.csv",
        directory / f"{base}_rings.csv",
    )


def fit_ideal_target_file(
    *,
    image_path: Path,
    config: Config,
    datasets_root: Path,
    output_image_path: Path,
    params_csv_path: Path,
    rings_csv_path: Path,
    s_reference_px2: float | None = None,
    device: str = "cpu",
    strict_size: bool = True,
) -> IdealFitResult:
    image = load_grayscale_image(image_path).to(device)
    _, height, width = image.shape
    physics = config.get("physics", {})
    if not isinstance(physics, dict):
        raise ValueError("config.physics is required")
    image_cfg = physics.get("image", {})
    if strict_size and isinstance(image_cfg, dict):
        expected_width = int(image_cfg.get("input_width", width))
        expected_height = int(image_cfg.get("input_height", height))
        if (width, height) != (expected_width, expected_height):
            raise ValueError(
                f"expected image size {expected_width}x{expected_height}, got {width}x{height}"
            )

    center_estimator = build_center_estimator(physics.get("center", {})).to(device)
    with torch.no_grad():
        center = center_estimator(image)

    data_cfg = config.get("data", {})
    if s_reference_px2 is None and isinstance(data_cfg, dict) and data_cfg.get("target_table"):
        target_table = datasets_root / str(data_cfg["target_table"])
        s_reference_px2 = lookup_target_s(target_table, image_path, datasets_root=datasets_root)

    fit_config = build_ideal_target_config(config)
    if (
        s_reference_px2 is None
        and fit_config.s_min_px2 is not None
        and fit_config.s_max_px2 is not None
    ):
        s_reference_px2 = 0.5 * (float(fit_config.s_min_px2) + float(fit_config.s_max_px2))
    if s_reference_px2 is None:
        raise ValueError("No S reference was found; pass --s-reference or configure S bounds.")

    profile = sample_radial_profile_u(image, center, fit_config)
    observations = extract_ring_observations(
        profile,
        s_reference_px2=float(s_reference_px2),
        config=fit_config,
    )
    result = fit_ideal_lattice(
        observations,
        center=center,
        width=width,
        height=height,
        config=fit_config,
        s_reference_px2=float(s_reference_px2),
    )
    ideal = generate_ideal_image(
        width=width,
        height=height,
        center_x_px=result.center_x_px,
        center_y_px=result.center_y_px,
        s_px2=result.s_px2,
        phi_rad=result.phi_rad,
        device=device,
    )
    save_grayscale_tensor(ideal, output_image_path)
    write_rings_csv(rings_csv_path, observations, s_px2=result.s_px2, phi_rad=result.phi_rad)
    write_params_csv(
        params_csv_path,
        result_to_row(
            result,
            source_image=image_path,
            ideal_image=output_image_path,
            rings_csv=rings_csv_path,
            datasets_root=datasets_root,
        ),
    )
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", required=True, help="Target image path, absolute or relative to datasets root."
    )
    parser.add_argument("--config", default="configs/data_particle_solution.yaml")
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--output-image", default=None)
    parser.add_argument("--params-csv", default=None)
    parser.add_argument("--rings-csv", default=None)
    parser.add_argument("--s-reference", type=float, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--strict-size", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    datasets_root = (
        Path(args.datasets_root).expanduser().resolve()
        if args.datasets_root
        else resolve_datasets_root(config)
    )
    image_path = resolve_data_path(args.image, datasets_root).resolve()
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    default_image, default_params, default_rings = _default_output_paths(image_path, output_dir)
    output_image = (
        Path(args.output_image).expanduser().resolve() if args.output_image else default_image
    )
    params_csv = Path(args.params_csv).expanduser().resolve() if args.params_csv else default_params
    rings_csv = Path(args.rings_csv).expanduser().resolve() if args.rings_csv else default_rings

    result = fit_ideal_target_file(
        image_path=image_path,
        config=config,
        datasets_root=datasets_root,
        output_image_path=output_image,
        params_csv_path=params_csv,
        rings_csv_path=rings_csv,
        s_reference_px2=args.s_reference,
        device=args.device,
        strict_size=bool(args.strict_size),
    )
    print(f"wrote ideal image: {output_image}")
    print(f"wrote fitted params: {params_csv}")
    print(f"wrote ring diagnostics: {rings_csv}")
    print(
        "fit "
        f"S={result.s_px2:.8f} px^2/order "
        f"phi={result.phi_rad:.12f} rad "
        f"rings={result.ring_count} "
        f"mean_abs_radius_delta={result.mean_abs_radius_deviation_px:.6f} px"
    )


if __name__ == "__main__":
    main()
