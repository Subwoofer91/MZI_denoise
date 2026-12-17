"""Four-scale U-Net with anti-aliased downsampling and temporal fusion."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn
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

    def __init__(self, channels: int, *, kernel_size: int = 3) -> None:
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
    def __init__(self, in_channels: int, out_channels: int, *, blur_kernel_size: int = 3) -> None:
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


class SharedAAUNetEncoder(nn.Module):
    def __init__(
        self,
        input_channels: int,
        channels: list[int],
        *,
        blur_kernel_size: int = 3,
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
        output_activation: str = "sigmoid",
        gradient_checkpointing: bool = True,
        f4_gate_init_logit: float = -3.0,
        use_temporal_std: bool = True,
        downsample_blur_kernel_size: int = 3,
    ) -> None:
        super().__init__()
        channels = channels or [16, 32, 64, 96]
        if len(channels) != 4:
            raise ValueError("UNetWeightedFusion expects exactly four channel levels")
        c1, c2, c3, c4 = channels
        self.input_frames = int(input_frames)
        if output_activation != "sigmoid":
            raise ValueError("The particle-solution checkpoint uses sigmoid output")
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.encoder = SharedAAUNetEncoder(
            input_channels,
            channels,
            blur_kernel_size=int(downsample_blur_kernel_size),
        )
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
        self.output = nn.Conv2d(c1, output_channels, kernel_size=1)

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

    def forward(self, video: Tensor) -> Tensor:
        """Fuse one time window. Neither crystal state nor fitted target is an input."""
        if video.ndim != 5:
            raise ValueError("video must have shape (B,T,C,H,W)")
        frames = video.shape[1]
        if frames != self.input_frames:
            raise ValueError(f"expected {self.input_frames} frames, got {frames}")

        video, original_hw = self._pad_video(video)
        f1_sum: Tensor | None = None
        f2_sum: Tensor | None = None
        f3_features: list[Tensor] = []
        f4_features: list[Tensor] = []
        for t in range(frames):
            f1, f2, f3, f4 = self._encode_frame(video[:, t])
            f1_sum = f1 if f1_sum is None else f1_sum + f1
            f2_sum = f2 if f2_sum is None else f2_sum + f2
            f3_features.append(f3)
            f4_features.append(f4)

        if f1_sum is None or f2_sum is None:
            raise ValueError("input window is empty")
        g1 = self.fuse_F1(f1_sum / float(frames))
        g2 = self.fuse_F2(f2_sum / float(frames))
        g3 = self.fuse_F3(torch.stack(f3_features, dim=1))
        g4 = self.fuse_F4(torch.stack(f4_features, dim=1))

        x = self.up43(g4, g3)
        x = self.up32(x, g2)
        x = self.up21(x, g1)
        height, width = original_hw
        return torch.sigmoid(self.output(x))[..., :height, :width]
