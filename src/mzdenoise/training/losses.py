"""Training losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from mzdenoise.physics.r2fft import R2FFTFeatureExtractor, r2fft_l1_per_sample
from mzdenoise.physics.slope import build_s_estimator


@dataclass(frozen=True)
class LossWeights:
    alpha: float = 1.0
    beta: float = 0.0
    gamma: float = 0.0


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


class MZCompositeLoss(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        physics = config.get("physics", {})
        loss_config = config.get("loss", {})
        s_cfg = dict(physics.get("s_cal", {}))
        s_cfg["center"] = physics.get("center", {})
        self.s_estimator = build_s_estimator(s_cfg)
        self.r2fft = R2FFTFeatureExtractor(physics.get("r2_fft", {}), center_config=physics.get("center", {}))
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
        target_fft: Tensor | None = None,
        baseline: Tensor | None = None,
        fft_hinge_config: dict[str, Any] | None = None,
    ) -> dict[str, Tensor]:
        pixel = F.l1_loss(pred, target)
        s_loss = pred.new_tensor(0.0)
        fft_target = pred.new_tensor(0.0)
        fft_baseline = pred.new_tensor(0.0)
        fft_hinge = pred.new_tensor(0.0)
        fft_objective = pred.new_tensor(0.0)
        pred_phys = pred.float()
        target_phys = target.float()
        target_s_phys = target_s.to(pred.device).float()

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

        total = weights.alpha * pixel + weights.beta * s_loss + weights.gamma * fft_objective
        return {
            "loss": total,
            "pixel": pixel.detach(),
            "S": s_loss.detach(),
            "fft": fft_objective.detach(),
            "fft_target": fft_target.detach(),
            "fft_baseline": fft_baseline.detach(),
            "fft_hinge": fft_hinge.detach(),
        }
