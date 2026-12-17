"""Denoise an unlabelled ten-frame video window or a reproducible synthetic example."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import REFERENCE, TRAIN_CONFIG, WEIGHTS, load_config, resolve_runs_root
from .io.images import load_grayscale_image, save_grayscale_tensor
from .io.video import read_video_window
from .runtime import choose_device, load_model, predict
from .training.runs import next_run_dir


def demo_input(state: int) -> tuple[torch.Tensor, torch.Tensor]:
    """An illustration only. No measured frames are used to create this sequence."""
    target = load_grayscale_image(REFERENCE / f"derived/real/setup_01/setup_01_{state}_ideal.png")
    _, height, width = target.shape
    y = torch.linspace(-1, 1, height)[:, None]
    x = torch.linspace(-1, 1, width)[None, :]
    illumination = torch.exp(-1.1 * (x.square() + y.square()))
    shade = 0.12 * torch.exp(-((x + 0.35).square() + (y - 0.14).square()) / 0.06)
    generator = torch.Generator().manual_seed(20260916)
    noise = torch.randn((10, 1, height, width), generator=generator) * 0.08
    window = (0.03 + (0.07 + 0.34 * target) * illumination + shade + noise).clamp(0, 1)
    return window.mul(255).round().div(255), target


@torch.inference_mode()
def main(argv=None, *, demo: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    parser.add_argument("--output-dir", type=Path, help="New output directory")
    if demo:
        parser.add_argument(
            "--state",
            type=int,
            choices=[1, 2],
            default=1,
            help="Select the fitted template for synthesis only",
        )
    else:
        parser.add_argument("--video", type=Path, required=True)
        parser.add_argument("--start", type=int, default=1, help="One-based first frame")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    device = choose_device(args.device)
    model, details = load_model(config, args.checkpoint, device)
    if demo:
        video, target = demo_input(args.state)
        details.update(source="synthetic", state=args.state)
    else:
        video = read_video_window(
            args.video, frame_window_start=args.start, frame_window_length=model.input_frames
        )
        details.update(source="video", start=args.start)
    height, width = video.shape[-2:]
    if (height, width) != (1080, 1440):
        print(f"Warning: {width}x{height} differs from training geometry. No resize applied.")
    output = predict(model, video, device, args.amp).cpu()
    if output.shape != video[:1].shape or not torch.isfinite(output).all():
        raise ValueError("Invalid output shape or non-finite pixels")
    if args.output_dir:
        folder = args.output_dir
        folder.mkdir(parents=True, exist_ok=False)
    else:
        pattern = ("demo" if demo else "infer") + "_{index:04d}"
        folder = next_run_dir(resolve_runs_root(config), pattern=pattern)
    save_grayscale_tensor(output, folder / "pred.png")
    save_grayscale_tensor(video.mean(0), folder / "window_mean.png")
    if demo:
        save_grayscale_tensor(target, folder / "ideal.png")
        save_grayscale_tensor(video[0], folder / "synthetic_frame.png")
    details.update(
        input_shape=list(video.shape),
        output_shape=list(output.shape),
        device=str(device),
        amp=args.amp if device.type == "cuda" else "off",
        output_mean=float(output.mean()),
        output_std=float(output.std()),
    )
    info = json.dumps(details, indent=2, allow_nan=False)
    (folder / "info.json").write_text(info + "\n", encoding="utf-8")
    print(info)
    print(f"Prediction: {folder / 'pred.png'}")
