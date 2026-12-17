"""Four-scale U-Net with anti-aliased downsampling and temporal fusion."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _group_count(channels: int) -> int:
    for groups in (32, 16, 8, 4, 2, 1):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class BlurPool2d(nn.Module):
    """Fixed binomial low-pass filter followed by stride-2 decimation."""

    def __init__(self, channels: int, *, kernel_size: int = 5) -> None:
        super().__init__()
        if kernel_size == 3:
            kernel_1d = torch.tensor([1.0, 2.0, 1.0])
        elif kernel_size == 5:
            kernel_1d = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0])
        else:
            raise ValueError("BlurPool2d kernel_size must be 3 or 5")
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        kernel_2d = kernel_2d / kernel_2d.sum()
        self.pad = int(kernel_1d.numel() // 2)
        self.register_buffer(
            "kernel",
            kernel_2d.view(1, 1, kernel_size, kernel_size).repeat(channels, 1, 1, 1),
        )
        self.channels = int(channels)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {x.shape[1]}")
        x = F.pad(x, (self.pad, self.pad, self.pad, self.pad), mode="reflect")
        return F.conv2d(x, self.kernel.to(dtype=x.dtype), stride=2, groups=self.channels)


class DownBlockAA(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, blur_kernel_size: int = 5) -> None:
        super().__init__()
        self.blur = BlurPool2d(in_channels, kernel_size=blur_kernel_size)
        self.block = ConvBlock(in_channels, out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.block(self.blur(x))


class UpConcatBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
        )
        self.fuse = ConvBlock(out_channels + skip_channels, out_channels)

    def forward(self, x: Tensor, skip: Tensor) -> Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.up_conv(x)
        return self.fuse(torch.cat([x, skip], dim=1))


class ResidualRefinerBlock(nn.Module):
    def __init__(self, channels: int, *, residual_scale: float = 0.10) -> None:
        super().__init__()
        self.net = ConvBlock(channels, channels)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_scale)))

    def forward(self, x: Tensor) -> Tensor:
        return x + torch.tanh(self.residual_scale).to(dtype=x.dtype) * self.net(x)


class FullResolutionRefiner(nn.Module):
    def __init__(self, channels: int, *, blocks: int = 2, residual_scale: float = 0.10) -> None:
        super().__init__()
        if blocks < 0:
            raise ValueError("output_refiner.blocks must be non-negative")
        self.blocks = nn.ModuleList(
            ResidualRefinerBlock(channels, residual_scale=residual_scale)
            for _ in range(int(blocks))
        )

    def forward(self, x: Tensor) -> Tensor:
        for block in self.blocks:
            x = block(x)
        return x


class RadialOutputConstraint(nn.Module):
    """Project image output onto per-sample radial profiles, with optional high-pass residual."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        residual_scale: float = 0.0,
        highpass_kernel_size: int = 65,
    ) -> None:
        super().__init__()
        self.enabled = bool(enabled)
        self.residual_scale = float(residual_scale)
        kernel_size = int(highpass_kernel_size)
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("radial_constraint.highpass_kernel_size must be a positive odd integer")
        self.highpass_kernel_size = kernel_size
        self._coord_cache: dict[tuple[torch.device, int, int], tuple[Tensor, Tensor]] = {}

    @staticmethod
    def _default_center(image: Tensor) -> Tensor:
        batch, _, height, width = image.shape
        return image.new_tensor(
            [[(width - 1.0) * 0.5, (height - 1.0) * 0.5]]
        ).expand(batch, 2)

    def _coords(self, image: Tensor) -> tuple[Tensor, Tensor]:
        height, width = int(image.shape[-2]), int(image.shape[-1])
        key = (image.device, height, width)
        cached = self._coord_cache.get(key)
        if cached is not None:
            return cached
        yy, xx = torch.meshgrid(
            torch.arange(height, device=image.device, dtype=torch.float32),
            torch.arange(width, device=image.device, dtype=torch.float32),
            indexing="ij",
        )
        self._coord_cache[key] = (yy, xx)
        return yy, xx

    @staticmethod
    def _normalize_center(center: Tensor | None, image: Tensor) -> Tensor:
        batch = int(image.shape[0])
        if center is None:
            return RadialOutputConstraint._default_center(image).to(dtype=torch.float32)
        center = center.to(device=image.device, dtype=torch.float32)
        if center.ndim == 1:
            center = center.unsqueeze(0)
        if center.shape == (1, 2) and batch != 1:
            center = center.expand(batch, 2)
        if center.shape != (batch, 2):
            raise ValueError(f"target_center must have shape (B,2) or (2,), got {tuple(center.shape)}")
        return center

    def _radial_project(self, image: Tensor, center: Tensor | None) -> Tensor:
        work = image.float()
        batch, channels, height, width = work.shape
        center = self._normalize_center(center, work)
        yy, xx = self._coords(work)
        dx = xx.unsqueeze(0) - center[:, 0].view(batch, 1, 1)
        dy = yy.unsqueeze(0) - center[:, 1].view(batch, 1, 1)
        radius_index = torch.floor(torch.sqrt(dx.square() + dy.square())).to(torch.long)
        num_bins = int(math.ceil(math.sqrt(float((height - 1) ** 2 + (width - 1) ** 2)))) + 2

        flat_index = radius_index.flatten(1).unsqueeze(1).expand(batch, channels, height * width)
        flat_image = work.flatten(2)
        sums = work.new_zeros(batch, channels, num_bins)
        sums.scatter_add_(2, flat_index, flat_image)

        count_index = radius_index.flatten(1).unsqueeze(1)
        counts = work.new_zeros(batch, 1, num_bins)
        counts.scatter_add_(2, count_index, torch.ones_like(count_index, dtype=work.dtype))
        radial_profile = sums / counts.clamp_min(1.0)
        return radial_profile.gather(2, flat_index).reshape(batch, channels, height, width)

    def _lowpass(self, residual: Tensor) -> Tensor:
        pad = self.highpass_kernel_size // 2
        mode = "reflect" if pad < residual.shape[-1] and pad < residual.shape[-2] else "replicate"
        padded = F.pad(residual, (pad, pad, pad, pad), mode=mode)
        return F.avg_pool2d(padded, kernel_size=self.highpass_kernel_size, stride=1)

    def forward(self, image: Tensor, *, center: Tensor | None = None) -> Tensor:
        if not self.enabled:
            return image
        radial = self._radial_project(image, center)
        if self.residual_scale > 0.0:
            residual = image.float() - radial
            highpass = residual - self._lowpass(residual)
            radial = radial + self.residual_scale * highpass
        return radial.clamp(0.0, 1.0).to(dtype=image.dtype)

class SharedAAUNetEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int,
        channels: list[int],
        *,
        blur_kernel_size: int = 5,
    ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("UNetWeightedFusion expects exactly four channel levels")
        c1, c2, c3, c4 = channels
        self.F1 = ConvBlock(input_channels, c1)
        self.F2 = DownBlockAA(c1, c2, blur_kernel_size=blur_kernel_size)
        self.F3 = DownBlockAA(c2, c3, blur_kernel_size=blur_kernel_size)
        self.F4 = DownBlockAA(c3, c4, blur_kernel_size=blur_kernel_size)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        f1 = self.F1(x)
        f2 = self.F2(f1)
        f3 = self.F3(f2)
        f4 = self.F4(f3)
        return f1, f2, f3, f4


class TemporalWeightedFusion(nn.Module):
    """Fuse frame features with per-pixel soft weights and a mean/std fallback."""

    def __init__(
        self,
        channels: int,
        *,
        hidden_channels: int | None = None,
        use_std: bool = True,
        gated_residual: bool = False,
        gate_init_logit: float = -2.0,
    ) -> None:
        super().__init__()
        hidden = int(hidden_channels or min(max(channels // 2, 16), 64))
        self.channels = int(channels)
        self.use_std = bool(use_std)
        stats_channels = channels * (4 if self.use_std else 3)
        self.score = nn.Sequential(
            nn.Conv2d(stats_channels, hidden, kernel_size=1),
            nn.GroupNorm(_group_count(hidden), hidden),
            nn.GELU(),
            nn.Conv2d(hidden, 1, kernel_size=1),
        )
        self.refine = nn.Sequential(
            nn.Conv2d(channels * (3 if self.use_std else 2), channels, kernel_size=1),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))
        self.gate_logit = (
            nn.Parameter(torch.tensor(float(gate_init_logit))) if gated_residual else None
        )
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 5:
            raise ValueError("features must have shape (B,T,C,H,W)")
        batch, frames, channels, height, width = features.shape
        if channels != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {channels}")
        mean = features.mean(dim=1)
        if frames > 1 and self.use_std:
            std = features.std(dim=1, unbiased=False)
        else:
            std = torch.zeros_like(mean)

        mean_t = mean.unsqueeze(1).expand_as(features)
        deviation = (features - mean_t).abs()
        score_inputs = [features, mean_t, deviation]
        if self.use_std:
            score_inputs.append(std.unsqueeze(1).expand_as(features))
        stacked = torch.cat(score_inputs, dim=2).reshape(
            batch * frames,
            -1,
            height,
            width,
        )
        logits = self.score(stacked).reshape(batch, frames, 1, height, width)
        weights = torch.softmax(logits.float(), dim=1).to(dtype=features.dtype)
        weighted = (weights * features).sum(dim=1)

        refine_inputs = [weighted, mean]
        if self.use_std:
            refine_inputs.append(std)
        residual = self.refine(torch.cat(refine_inputs, dim=1))
        fused = weighted + torch.tanh(self.residual_scale) * residual
        if self.gate_logit is not None:
            gate = torch.sigmoid(self.gate_logit).to(dtype=fused.dtype)
            fused = mean + gate * (fused - mean)
        return fused


class TemporalMeanFusion(nn.Module):
    """Fuse high-resolution frame features with a streamable temporal mean."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = int(channels)
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.GroupNorm(_group_count(channels), channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        self.residual_scale = nn.Parameter(torch.zeros(()))

    def forward(self, mean: Tensor) -> Tensor:
        if mean.ndim != 4:
            raise ValueError("mean features must have shape (B,C,H,W)")
        if mean.shape[1] != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {mean.shape[1]}")
        residual = self.refine(mean)
        return mean + torch.tanh(self.residual_scale) * residual


class UNetWeightedFusion(nn.Module):
    """Four-scale U-Net for local-noise removal from short contiguous windows."""

    def __init__(
        self,
        *,
        input_channels: int = 1,
        output_channels: int = 1,
        channels: list[int] | None = None,
        input_frames: int = 10,
        output_activation: str = "clamp_0_1",
        gradient_checkpointing: bool = True,
        f4_gate_init_logit: float = -2.0,
        use_temporal_std: bool = True,
        highres_fusion: str = "mean",
        downsample_blur_kernel_size: int = 5,
        output_refiner_blocks: int = 0,
        output_refiner_residual_scale: float = 0.10,
        radial_constraint_enabled: bool = False,
        radial_residual_scale: float = 0.0,
        radial_highpass_kernel_size: int = 65,
    ) -> None:
        super().__init__()
        channels = channels or [32, 64, 128, 192]
        if len(channels) != 4:
            raise ValueError("UNetWeightedFusion expects exactly four channel levels")
        c1, c2, c3, c4 = channels
        self.input_frames = int(input_frames)
        self.output_activation = str(output_activation)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        highres_fusion = str(highres_fusion).lower()
        if highres_fusion not in {"mean", "weighted"}:
            raise ValueError("highres_fusion must be 'mean' or 'weighted'")
        self.highres_fusion = highres_fusion
        self.encoder = SharedAAUNetEncoder(
            input_channels,
            channels,
            blur_kernel_size=int(downsample_blur_kernel_size),
        )
        if self.highres_fusion == "weighted":
            self.fuse_F1 = TemporalWeightedFusion(c1, use_std=use_temporal_std)
            self.fuse_F2 = TemporalWeightedFusion(c2, use_std=use_temporal_std)
        else:
            self.fuse_F1 = TemporalMeanFusion(c1)
            self.fuse_F2 = TemporalMeanFusion(c2)
        self.fuse_F3 = TemporalWeightedFusion(c3, use_std=use_temporal_std)
        self.fuse_F4 = TemporalWeightedFusion(
            c4,
            use_std=use_temporal_std,
            gated_residual=True,
            gate_init_logit=f4_gate_init_logit,
        )
        self.up43 = UpConcatBlock(c4, c3, c3)
        self.up32 = UpConcatBlock(c3, c2, c2)
        self.up21 = UpConcatBlock(c2, c1, c1)
        self.output_refiner = FullResolutionRefiner(
            c1,
            blocks=int(output_refiner_blocks),
            residual_scale=float(output_refiner_residual_scale),
        )
        self.output = nn.Conv2d(c1, output_channels, kernel_size=1)
        self.radial_constraint = RadialOutputConstraint(
            enabled=radial_constraint_enabled,
            residual_scale=radial_residual_scale,
            highpass_kernel_size=radial_highpass_kernel_size,
        )
        self.accepts_target_center = bool(radial_constraint_enabled)

    @staticmethod
    def _pad_video(video: Tensor) -> tuple[Tensor, tuple[int, int]]:
        batch, frames, channels, height, width = video.shape
        pad_h = (8 - height % 8) % 8
        pad_w = (8 - width % 8) % 8
        if pad_h == 0 and pad_w == 0:
            return video, (height, width)
        flat = video.reshape(batch * frames, channels, height, width)
        padded = F.pad(flat, (0, pad_w, 0, pad_h), mode="reflect")
        padded = padded.reshape(batch, frames, channels, height + pad_h, width + pad_w)
        return padded, (height, width)

    def _encode_frame(self, frame: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        if self.gradient_checkpointing and self.training:
            return checkpoint(
                self.encoder,
                frame,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self.encoder(frame)

    def _activate_output(self, x: Tensor) -> Tensor:
        activation = self.output_activation.lower()
        if activation == "sigmoid":
            return torch.sigmoid(x)
        if activation in {"clamp", "clamp_0_1"}:
            return x.clamp(0.0, 1.0)
        if activation in {"identity", "none", "linear"}:
            return x
        raise ValueError(f"Unsupported output_activation: {self.output_activation}")

    def forward(
        self,
        video: Tensor,
        *,
        target_center: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | dict[str, Tensor]:
        if video.ndim != 5:
            raise ValueError("video must have shape (B,T,C,H,W)")
        batch, frames, _, _, _ = video.shape
        if frames != self.input_frames:
            raise ValueError(f"expected {self.input_frames} frames, got {frames}")

        video, original_hw = self._pad_video(video)
        f1_sum: Tensor | None = None
        f2_sum: Tensor | None = None
        f1_features: list[Tensor] = []
        f2_features: list[Tensor] = []
        f3_features: list[Tensor] = []
        f4_features: list[Tensor] = []
        for t in range(frames):
            f1, f2, f3, f4 = self._encode_frame(video[:, t])
            if self.highres_fusion == "weighted":
                f1_features.append(f1)
                f2_features.append(f2)
            else:
                f1_sum = f1 if f1_sum is None else f1_sum + f1
                f2_sum = f2 if f2_sum is None else f2_sum + f2
            f3_features.append(f3)
            f4_features.append(f4)

        if self.highres_fusion == "weighted":
            g1 = self.fuse_F1(torch.stack(f1_features, dim=1))
            g2 = self.fuse_F2(torch.stack(f2_features, dim=1))
        else:
            if f1_sum is None or f2_sum is None:
                raise RuntimeError("temporal feature sums were not accumulated")
            g1 = self.fuse_F1(f1_sum / float(frames))
            g2 = self.fuse_F2(f2_sum / float(frames))
        g3 = self.fuse_F3(torch.stack(f3_features, dim=1))
        g4 = self.fuse_F4(torch.stack(f4_features, dim=1))

        x = self.up43(g4, g3)
        x = self.up32(x, g2)
        x = self.up21(x, g1)
        x = self.output_refiner(x)
        x = self._activate_output(self.output(x))
        height, width = original_hw
        pre_radial = x[..., :height, :width]
        pred = self.radial_constraint(pre_radial, center=target_center)
        if return_aux:
            return {
                "pred": pred,
                "pre_radial": pre_radial,
            }
        return pred


def _blur_kernel_size_from_config(model_config: dict[str, Any]) -> int:
    if "downsample_blur_kernel_size" in model_config:
        return int(model_config["downsample_blur_kernel_size"])
    downsample = str(model_config.get("downsample", "blurpool5_then_conv")).lower()
    if downsample.startswith("blurpool3"):
        return 3
    if downsample.startswith("blurpool5"):
        return 5
    raise ValueError(f"Unsupported weighted-fusion downsample mode: {downsample}")

def build_weighted_fusion_model(config: dict[str, Any] | None = None) -> UNetWeightedFusion:
    model_config = dict(config or {})
    if "model" in model_config:
        model_config = dict(model_config["model"])
    temporal = model_config.get("temporal", {})
    fusion = temporal.get("fusion", {}) if isinstance(temporal, dict) else {}
    output_refiner = model_config.get("output_refiner", {})
    output_refiner = output_refiner if isinstance(output_refiner, dict) else {}
    radial_constraint = model_config.get("radial_constraint", {})
    radial_constraint = radial_constraint if isinstance(radial_constraint, dict) else {}
    return UNetWeightedFusion(
        input_channels=int(model_config.get("input_channels", 1)),
        output_channels=int(model_config.get("output_channels", 1)),
        channels=[int(value) for value in model_config.get("channels", [32, 64, 128, 192])],
        input_frames=int(model_config.get("input_frames", 10)),
        output_activation=str(model_config.get("output_activation", "clamp_0_1")),
        gradient_checkpointing=bool(model_config.get("gradient_checkpointing", True)),
        f4_gate_init_logit=float(fusion.get("f4_gate_init_logit", -2.0)),
        use_temporal_std=bool(fusion.get("use_std", True)),
        highres_fusion=str(fusion.get("highres_fusion", "mean")),
        downsample_blur_kernel_size=_blur_kernel_size_from_config(model_config),
        output_refiner_blocks=int(output_refiner.get("blocks", 0)),
        output_refiner_residual_scale=float(output_refiner.get("residual_scale", 0.10)),
        radial_constraint_enabled=bool(radial_constraint.get("enabled", False)),
        radial_residual_scale=float(radial_constraint.get("residual_scale", 0.0)),
        radial_highpass_kernel_size=int(radial_constraint.get("highpass_kernel_size", 65)),
    )
