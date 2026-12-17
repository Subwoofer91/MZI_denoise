"""Training losses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from mzdenoise.physics.r2fft import R2FFTFeatureExtractor, r2fft_l1_loss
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
    ) -> dict[str, Tensor]:
        pixel = F.l1_loss(pred, target)
        s_loss = pred.new_tensor(0.0)
        fft_loss = pred.new_tensor(0.0)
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
            fft_loss = r2fft_l1_loss(
                pred_phys,
                target_phys,
                target_s=target_s_phys,
                extractor=self.r2fft,
                target_features=fft_features,
            )

        total = weights.alpha * pixel + weights.beta * s_loss + weights.gamma * fft_loss
        return {
            "loss": total,
            "pixel": pixel.detach(),
            "S": s_loss.detach(),
            "fft": fft_loss.detach(),
        }
