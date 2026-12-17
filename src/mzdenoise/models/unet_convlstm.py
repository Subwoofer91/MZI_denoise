"""U-Net + multi-scale ConvLSTM model for MZI video denoising."""

from __future__ import annotations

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


class DownBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.GELU(),
            ConvBlock(out_channels, out_channels),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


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


class SharedUNetEncoder(nn.Module):
    def __init__(self, input_channels: int, channels: list[int]) -> None:
        super().__init__()
        if len(channels) != 5:
            raise ValueError("UNetConvLSTM expects exactly five channel levels")
        c1, c2, c3, c4, c5 = channels
        self.F1 = ConvBlock(input_channels, c1)
        self.F2 = DownBlock(c1, c2)
        self.F3 = DownBlock(c2, c3)
        self.F4 = DownBlock(c3, c4)
        self.F5 = DownBlock(c4, c5)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        f1 = self.F1(x)
        f2 = self.F2(f1)
        f3 = self.F3(f2)
        f4 = self.F4(f3)
        f5 = self.F5(f4)
        return f1, f2, f3, f4, f5


class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.hidden_channels = hidden_channels
        self.gates = nn.Conv2d(
            input_channels + hidden_channels,
            4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
        )

    def forward(self, x: Tensor, state: tuple[Tensor, Tensor] | None) -> tuple[Tensor, Tensor]:
        if state is None:
            batch, _, height, width = x.shape
            h = x.new_zeros(batch, self.hidden_channels, height, width)
            c = x.new_zeros(batch, self.hidden_channels, height, width)
        else:
            h, c = state
        gates = self.gates(torch.cat([x, h], dim=1))
        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class SlidingBiConvLSTM(nn.Module):
    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        *,
        window_length: int = 75,
        stride: int = 1,
        kernel_size: int = 3,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        self.window_length = int(window_length)
        self.stride = int(stride)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.forward_cell = ConvLSTMCell(input_channels, hidden_channels, kernel_size)
        self.backward_cell = ConvLSTMCell(input_channels, hidden_channels, kernel_size)

    def _run_cell(self, cell: ConvLSTMCell, frames: list[Tensor]) -> Tensor:
        state: tuple[Tensor, Tensor] | None = None
        for frame in frames:
            state = cell(frame, state)
        assert state is not None
        return state[0]

    def _run_window(self, cell: ConvLSTMCell, frames: list[Tensor]) -> Tensor:
        if self.gradient_checkpointing and self.training:
            def run(*window: Tensor) -> Tensor:
                return self._run_cell(cell, list(window))

            return checkpoint(
                run,
                *frames,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self._run_cell(cell, frames)

    def forward(self, features: list[Tensor]) -> Tensor:
        total_frames = len(features)
        if total_frames < self.window_length:
            raise ValueError(
                f"Need at least {self.window_length} frames for sliding BiConvLSTM, "
                f"got {total_frames}"
            )
        states: list[Tensor] = []
        for start in range(0, total_frames - self.window_length + 1, self.stride):
            window = features[start : start + self.window_length]
            h_forward = self._run_window(self.forward_cell, window)
            h_backward = self._run_window(self.backward_cell, list(reversed(window)))
            states.append(torch.cat([h_forward, h_backward], dim=1))
        return torch.stack(states, dim=0).mean(dim=0)


class UNetConvLSTM(nn.Module):
    """Five-scale U-Net encoder with the temporal fusion contract."""

    def __init__(
        self,
        *,
        input_channels: int = 1,
        output_channels: int = 1,
        channels: list[int] | None = None,
        input_frames: int = 100,
        f4_window_length: int = 75,
        f5_window_length: int = 75,
        sliding_stride: int = 1,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        channels = channels or [32, 64, 128, 256, 512]
        c1, c2, c3, c4, c5 = channels
        self.input_frames = int(input_frames)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        self.encoder = SharedUNetEncoder(input_channels, channels)
        self.temporal_F2 = ConvLSTMCell(c2, c2, kernel_size=3)
        self.temporal_F3 = ConvLSTMCell(c3, c3, kernel_size=3)
        self.temporal_F4 = SlidingBiConvLSTM(
            c4,
            c4,
            window_length=f4_window_length,
            stride=sliding_stride,
            kernel_size=3,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.temporal_F5 = SlidingBiConvLSTM(
            c5,
            c5,
            window_length=f5_window_length,
            stride=sliding_stride,
            kernel_size=3,
            gradient_checkpointing=gradient_checkpointing,
        )

        self.up54 = UpConcatBlock(c5 * 2, c4 * 2, c4)
        self.up43 = UpConcatBlock(c4, c3, c3)
        self.up32 = UpConcatBlock(c3, c2, c2)
        self.up21 = UpConcatBlock(c2, c1, c1)
        self.output = nn.Conv2d(c1, output_channels, kernel_size=1)

    @staticmethod
    def _pad_video(video: Tensor) -> tuple[Tensor, tuple[int, int]]:
        batch, frames, channels, height, width = video.shape
        pad_h = (16 - height % 16) % 16
        pad_w = (16 - width % 16) % 16
        if pad_h == 0 and pad_w == 0:
            return video, (height, width)
        flat = video.reshape(batch * frames, channels, height, width)
        padded = F.pad(flat, (0, pad_w, 0, pad_h), mode="reflect")
        padded = padded.reshape(batch, frames, channels, height + pad_h, width + pad_w)
        return padded, (height, width)

    def _encode_frame(self, frame: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        if self.gradient_checkpointing and self.training:
            return checkpoint(
                self.encoder,
                frame,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self.encoder(frame)

    @staticmethod
    def _run_convlstm(cell: ConvLSTMCell, features: list[Tensor]) -> Tensor:
        state: tuple[Tensor, Tensor] | None = None
        for feature in features:
            state = cell(feature, state)
        assert state is not None
        return state[0]

    def _fuse_convlstm(self, cell: ConvLSTMCell, features: list[Tensor]) -> Tensor:
        if self.gradient_checkpointing and self.training:
            def run(*sequence: Tensor) -> Tensor:
                return self._run_convlstm(cell, list(sequence))

            return checkpoint(
                run,
                *features,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        return self._run_convlstm(cell, features)

    def forward(self, video: Tensor) -> Tensor:
        if video.ndim != 5:
            raise ValueError("video must have shape (B,T,C,H,W)")
        batch, frames, _, _, _ = video.shape
        if frames != self.input_frames:
            raise ValueError(f"expected {self.input_frames} frames, got {frames}")

        video, original_hw = self._pad_video(video)
        g1_sum: Tensor | None = None
        f2_features: list[Tensor] = []
        f3_features: list[Tensor] = []
        f4_features: list[Tensor] = []
        f5_features: list[Tensor] = []

        for t in range(frames):
            f1, f2, f3, f4, f5 = self._encode_frame(video[:, t])
            g1_sum = f1 if g1_sum is None else g1_sum + f1
            f2_features.append(f2)
            f3_features.append(f3)
            f4_features.append(f4)
            f5_features.append(f5)

        assert g1_sum is not None
        g1 = g1_sum / float(frames)
        g2 = self._fuse_convlstm(self.temporal_F2, f2_features)
        g3 = self._fuse_convlstm(self.temporal_F3, f3_features)
        g4 = self.temporal_F4(f4_features)
        g5 = self.temporal_F5(f5_features)

        x = self.up54(g5, g4)
        x = self.up43(x, g3)
        x = self.up32(x, g2)
        x = self.up21(x, g1)
        x = self.output(x).clamp(0.0, 1.0)
        height, width = original_hw
        return x[..., :height, :width]


def build_model(config: dict[str, Any] | None = None) -> UNetConvLSTM:
    model_config = dict(config or {})
    if "model" in model_config:
        model_config = dict(model_config["model"])
    temporal = model_config.get("temporal", {})
    f4 = temporal.get("f4", {}) if isinstance(temporal, dict) else {}
    f5 = temporal.get("f5", {}) if isinstance(temporal, dict) else {}
    return UNetConvLSTM(
        input_channels=int(model_config.get("input_channels", 1)),
        output_channels=int(model_config.get("output_channels", 1)),
        channels=[int(value) for value in model_config.get("channels", [32, 64, 128, 256, 512])],
        input_frames=int(model_config.get("input_frames", 100)),
        f4_window_length=int(f4.get("window_length", 75)),
        f5_window_length=int(f5.get("window_length", 75)),
        sliding_stride=int(f4.get("stride", f5.get("stride", 1))),
        gradient_checkpointing=bool(model_config.get("gradient_checkpointing", True)),
    )
