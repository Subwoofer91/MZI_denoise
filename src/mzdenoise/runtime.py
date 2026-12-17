"""Shared inference settings for the released checkpoint."""

from pathlib import Path

import torch

from .io.checksums import sha256
from .models import build_model
from .training.checkpoints import load_checkpoint


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Use --device cpu for inference.")
    return torch.device(requested)


def load_model(
    config: dict, checkpoint: Path, device: torch.device
) -> tuple[torch.nn.Module, dict]:
    model = build_model(config)
    state = load_checkpoint(checkpoint, model=model, map_location="cpu")
    info = {key: state.get(key) for key in ("phase", "epoch")}
    info["checkpoint_sha256"] = sha256(checkpoint)
    info["torch"] = str(torch.__version__)
    return model.to(device).eval(), info


def predict(model, video: torch.Tensor, device: torch.device, amp: str) -> torch.Tensor:
    """Take TCHW on the host. Return a float32 NCHW image on the selected device."""
    if amp == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 unavailable on this GPU. Pass --amp off.")
    with torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and amp == "bf16",
    ):
        prediction = model(video.unsqueeze(0).to(device))
    return prediction.float()
