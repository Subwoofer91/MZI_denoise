"""Training losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from mzdenoise.physics.r2profile import (
    R2InnerFFTPeriodicLoss,
    R2InnerRingLoss,
    R2PeriodicLoss,
    R2ProfileLoss,
)
from mzdenoise.physics.r2fft import R2FFTFeatureExtractor, r2fft_l1_per_sample
from mzdenoise.physics.slope import build_s_estimator


@dataclass(frozen=True)
class LossWeights:
    alpha: float = 1.0
    beta: float = 0.0
    gamma: float = 0.0
    r2_profile: float = 0.0
    periodic_peak: float = 0.0
    periodic_spread: float = 0.0
    periodic_leakage: float = 0.0
    inner_ring: float = 0.0
    inner_fft_periodic: float = 0.0
    nonradial_stain: float = 0.0
    pre_radial_nonradial_stain: float = 0.0


def ramp_value(start: float, final: float, ramp_epochs: int, epoch_index: int) -> float:
    if ramp_epochs <= 0:
        return float(final)
    progress = min(max(epoch_index + 1, 0), ramp_epochs) / float(ramp_epochs)
    return float(start + (final - start) * progress)


def baseline_relative_fft_objective(
    model_error: Tensor,
    baseline_error: Tensor,
    *,
    tau: float,
    lambda_hinge: float,
    eps: float,
) -> tuple[Tensor, Tensor]:
    """Return per-sample FFT objective and its baseline-relative hinge term."""

    baseline_error = baseline_error.detach()
    hinge = F.relu(model_error / (baseline_error + float(eps)) - float(tau))
    objective = model_error + float(lambda_hinge) * hinge
    return objective, hinge


class NonRadialLowFreqStainLoss(nn.Module):
    """Penalize low-frequency residuals that are not explained by radius."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        super().__init__()
        config = dict(config or {})
        kernel_size = int(config.get("kernel_size", 65))
        if kernel_size < 1:
            raise ValueError("nonradial_stain.kernel_size must be positive")
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.kernel_size = kernel_size
        self.radius_bin_size_px = max(float(config.get("radius_bin_size_px", 8.0)), 1.0)
        self.min_radius_px = max(float(config.get("min_radius_px", 0.0)), 0.0)
        self.max_radius_fraction = float(config.get("max_radius_fraction", 0.48))
        self.beta = float(config.get("beta", 0.02))
        self.eps = float(config.get("eps", 1.0e-6))
        kernel = torch.ones(kernel_size, dtype=torch.float32) / float(kernel_size)
        self.register_buffer("kernel_x", kernel.view(1, 1, 1, kernel_size))
        self.register_buffer("kernel_y", kernel.view(1, 1, kernel_size, 1))

    @staticmethod
    def _ensure_gray(image: Tensor) -> Tensor:
        if image.ndim == 2:
            return image.unsqueeze(0).unsqueeze(0)
        if image.ndim == 3:
            return image.unsqueeze(1)
        if image.ndim == 4:
            if image.shape[1] == 1:
                return image
            return image.mean(dim=1, keepdim=True)
        raise ValueError("image must have shape (H,W), (B,H,W), or (B,C,H,W)")

    def _lowpass(self, residual: Tensor) -> Tensor:
        pad = self.kernel_size // 2
        channels = residual.shape[1]
        kernel_x = self.kernel_x.to(device=residual.device, dtype=residual.dtype).repeat(channels, 1, 1, 1)
        kernel_y = self.kernel_y.to(device=residual.device, dtype=residual.dtype).repeat(channels, 1, 1, 1)
        x_pad_mode = "reflect" if pad < residual.shape[-1] else "replicate"
        y_pad_mode = "reflect" if pad < residual.shape[-2] else "replicate"
        blurred = F.pad(residual, (pad, pad, 0, 0), mode=x_pad_mode)
        blurred = F.conv2d(blurred, kernel_x, groups=channels)
        blurred = F.pad(blurred, (0, 0, pad, pad), mode=y_pad_mode)
        return F.conv2d(blurred, kernel_y, groups=channels)

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        *,
        center: Tensor | None = None,
    ) -> Tensor:
        pred = self._ensure_gray(pred).float()
        target = self._ensure_gray(target).to(device=pred.device).float()
        if pred.shape != target.shape:
            raise ValueError(f"pred and target must have the same shape, got {pred.shape} and {target.shape}")

        batch, _, height, width = pred.shape
        if center is None:
            center = pred.new_tensor(
                [[(width - 1.0) * 0.5, (height - 1.0) * 0.5]]
            ).expand(batch, 2)
        center = center.to(device=pred.device, dtype=torch.float32)
        if center.ndim == 1:
            center = center.unsqueeze(0)
        if center.shape != (batch, 2):
            raise ValueError("center must have shape (B,2) or (2,)")

        residual = self._lowpass(pred - target)
        yy, xx = torch.meshgrid(
            torch.arange(height, device=pred.device, dtype=torch.float32),
            torch.arange(width, device=pred.device, dtype=torch.float32),
            indexing="ij",
        )
        max_radius = self.max_radius_fraction * float(min(height, width))
        losses = []
        flat_residual = residual[:, 0].flatten(1)
        for sample_index in range(batch):
            dx = xx - center[sample_index, 0]
            dy = yy - center[sample_index, 1]
            radius = torch.sqrt(dx.square() + dy.square())
            valid = (radius >= self.min_radius_px) & (radius <= max_radius)
            bins = torch.floor(radius / self.radius_bin_size_px).to(torch.long).flatten()
            valid_flat = valid.flatten()
            num_bins = int(bins[valid_flat].max().item()) + 1 if bool(valid_flat.any().item()) else 1
            bin_indices = bins.clamp_max(num_bins - 1)
            values = flat_residual[sample_index]
            weights = valid_flat.to(dtype=values.dtype)
            sums = values.new_zeros(num_bins).scatter_add(0, bin_indices, values * weights)
            counts = values.new_zeros(num_bins).scatter_add(0, bin_indices, weights).clamp_min(self.eps)
            radial_mean = (sums / counts).gather(0, bin_indices)
            stain = (values - radial_mean) * weights
            error = F.smooth_l1_loss(
                stain,
                torch.zeros_like(stain),
                beta=self.beta,
                reduction="none",
            )
            losses.append(error.sum() / weights.sum().clamp_min(1.0))
        return torch.stack(losses)


class MZCompositeLoss(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        physics = config.get("physics", {})
        loss_config = config.get("loss", {})
        s_cfg = dict(physics.get("s_cal", {}))
        s_cfg["center"] = physics.get("center", {})
        self.s_estimator = build_s_estimator(s_cfg)
        self.r2fft = R2FFTFeatureExtractor(physics.get("r2_fft", {}), center_config=physics.get("center", {}))
        profile_cfg = physics.get("r2_profile", physics.get("r2_fft", {}))
        profile_loss_cfg = dict(loss_config.get("r2_profile", {}))
        self.r2_profile = R2ProfileLoss(
            profile_cfg,
            center_config=physics.get("center", {}),
            beta=float(profile_loss_cfg.get("beta", 0.02)),
        )
        self.r2_periodic = R2PeriodicLoss(
            profile_cfg,
            physics.get("r2_periodic", loss_config.get("periodic", {})),
            center_config=physics.get("center", {}),
        )
        self.inner_ring = R2InnerRingLoss(
            profile_cfg,
            physics.get("inner_ring", loss_config.get("inner_ring", {})),
            center_config=physics.get("center", {}),
        )
        self.inner_fft_periodic = R2InnerFFTPeriodicLoss(
            physics.get("inner_fft_periodic", loss_config.get("inner_fft_periodic", {})),
            center_config=physics.get("center", {}),
        )
        self.nonradial_stain = NonRadialLowFreqStainLoss(
            loss_config.get("nonradial_stain", {})
        )
        self.s_train_eps = float(loss_config.get("s", {}).get("train_eps", 1e-6))
        self.s_eval_eps = float(loss_config.get("s", {}).get("eval_eps", 1e-8))

    def forward(
        self,
        pred: Tensor,
        target: Tensor,
        *,
        target_s: Tensor,
        weights: LossWeights,
        use_s: bool,
        use_fft: bool,
        use_r2_profile: bool = False,
        use_periodic: bool = False,
        use_inner_ring: bool = False,
        use_inner_fft_periodic: bool = False,
        use_nonradial_stain: bool = False,
        use_pre_radial_nonradial_stain: bool = False,
        target_center: Tensor | None = None,
        target_fft: Tensor | None = None,
        pre_radial_pred: Tensor | None = None,
        baseline: Tensor | None = None,
        fft_hinge_config: dict[str, Any] | None = None,
    ) -> dict[str, Tensor]:
        pixel = F.l1_loss(pred, target)
        s_loss = pred.new_tensor(0.0)
        fft_target = pred.new_tensor(0.0)
        fft_baseline = pred.new_tensor(0.0)
        fft_hinge = pred.new_tensor(0.0)
        fft_objective = pred.new_tensor(0.0)
        r2_profile_loss = pred.new_tensor(0.0)
        periodic_peak = pred.new_tensor(0.0)
        periodic_spread = pred.new_tensor(0.0)
        periodic_leakage = pred.new_tensor(0.0)
        inner_ring_loss = pred.new_tensor(0.0)
        inner_fft_periodic_loss = pred.new_tensor(0.0)
        inner_fft_periodic_peak = pred.new_tensor(0.0)
        inner_fft_periodic_spread = pred.new_tensor(0.0)
        inner_fft_periodic_leakage = pred.new_tensor(0.0)
        nonradial_stain_loss = pred.new_tensor(0.0)
        pre_radial_nonradial_stain_loss = pred.new_tensor(0.0)
        pred_phys = pred.float()
        target_phys = target.float()
        target_s_phys = target_s.to(pred.device).float()
        target_center_phys = (
            target_center.to(device=pred.device).float() if target_center is not None else None
        )

        if use_s:
            pred_s = self.s_estimator(pred_phys)
            rel = (pred_s - target_s_phys.to(pred_s.device, pred_s.dtype)) / (
                target_s_phys.to(pred_s.device, pred_s.dtype).abs() + self.s_train_eps
            )
            s_loss = rel.square().mean()

        if use_fft:
            fft_features = target_fft
            if fft_features is not None:
                fft_features = fft_features.to(device=pred.device).float()
            model_fft_per_sample = r2fft_l1_per_sample(
                pred_phys,
                target_phys,
                target_s=target_s_phys,
                extractor=self.r2fft,
                target_features=fft_features,
                center=target_center_phys,
            )
            fft_target = model_fft_per_sample.mean()
            hinge_config = dict(fft_hinge_config or {})
            if bool(hinge_config.get("enabled", False)):
                if baseline is None:
                    raise ValueError(
                        "baseline is required when the baseline-relative FFT hinge is enabled"
                    )
                with torch.no_grad():
                    baseline_fft_per_sample = r2fft_l1_per_sample(
                        baseline.float(),
                        target_phys,
                        target_s=target_s_phys,
                        extractor=self.r2fft,
                        target_features=fft_features,
                        center=target_center_phys,
                    )
                fft_per_sample, hinge_per_sample = baseline_relative_fft_objective(
                    model_fft_per_sample,
                    baseline_fft_per_sample,
                    tau=float(hinge_config.get("tau", 1.10)),
                    lambda_hinge=float(hinge_config.get("lambda_hinge", 1.0)),
                    eps=float(hinge_config.get("eps", 1e-8)),
                )
                fft_baseline = baseline_fft_per_sample.mean()
                fft_hinge = hinge_per_sample.mean()
                fft_objective = fft_per_sample.mean()
            else:
                fft_objective = fft_target

        if use_r2_profile:
            r2_profile_loss = self.r2_profile(
                pred_phys,
                target_phys,
                center=target_center_phys,
            ).mean()

        if use_periodic:
            periodic_terms = self.r2_periodic(
                pred_phys,
                target_s=target_s_phys,
                center=target_center_phys,
            )
            periodic_peak = periodic_terms["peak"].mean()
            periodic_spread = periodic_terms["spread"].mean()
            periodic_leakage = periodic_terms["leakage"].mean()

        if use_inner_ring:
            inner_ring_loss = self.inner_ring(
                pred_phys,
                target_phys,
                target_s=target_s_phys,
                center=target_center_phys,
            ).mean()

        if use_inner_fft_periodic:
            inner_fft_terms = self.inner_fft_periodic(
                pred_phys,
                target_s=target_s_phys,
                center=target_center_phys,
            )
            inner_fft_periodic_loss = inner_fft_terms["loss"].mean()
            inner_fft_periodic_peak = inner_fft_terms["peak"].mean()
            inner_fft_periodic_spread = inner_fft_terms["spread"].mean()
            inner_fft_periodic_leakage = inner_fft_terms["leakage"].mean()

        if use_nonradial_stain:
            nonradial_stain_loss = self.nonradial_stain(
                pred_phys,
                target_phys,
                center=target_center_phys,
            ).mean()

        if use_pre_radial_nonradial_stain:
            if pre_radial_pred is None:
                raise ValueError(
                    "pre_radial_pred is required when pre_radial_nonradial_stain is enabled"
                )
            pre_radial_nonradial_stain_loss = self.nonradial_stain(
                pre_radial_pred.to(device=pred.device).float(),
                target_phys,
                center=target_center_phys,
            ).mean()

        periodic_total = (
            weights.periodic_peak * periodic_peak
            + weights.periodic_spread * periodic_spread
            + weights.periodic_leakage * periodic_leakage
        )
        total = (
            weights.alpha * pixel
            + weights.beta * s_loss
            + weights.gamma * fft_objective
            + weights.r2_profile * r2_profile_loss
            + periodic_total
            + weights.inner_ring * inner_ring_loss
            + weights.inner_fft_periodic * inner_fft_periodic_loss
            + weights.nonradial_stain * nonradial_stain_loss
            + weights.pre_radial_nonradial_stain * pre_radial_nonradial_stain_loss
        )
        return {
            "loss": total,
            "pixel": pixel.detach(),
            "S": s_loss.detach(),
            "fft": fft_objective.detach(),
            "fft_target": fft_target.detach(),
            "fft_baseline": fft_baseline.detach(),
            "fft_hinge": fft_hinge.detach(),
            "r2_profile": r2_profile_loss.detach(),
            "periodic": periodic_total.detach(),
            "periodic_peak": periodic_peak.detach(),
            "periodic_spread": periodic_spread.detach(),
            "periodic_leakage": periodic_leakage.detach(),
            "inner_ring": inner_ring_loss.detach(),
            "inner_fft_periodic": inner_fft_periodic_loss.detach(),
            "inner_fft_periodic_peak": inner_fft_periodic_peak.detach(),
            "inner_fft_periodic_spread": inner_fft_periodic_spread.detach(),
            "inner_fft_periodic_leakage": inner_fft_periodic_leakage.detach(),
            "nonradial_stain": nonradial_stain_loss.detach(),
            "pre_radial_nonradial_stain": pre_radial_nonradial_stain_loss.detach(),
        }
