"""Image loading and saving helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor


def load_grayscale_image(path: str | Path, *, normalize: bool = True) -> Tensor:
    """Load an image as ``(1, H, W)`` float32 tensor.

    Source files are expected to be grayscale-compatible uint8 images. When
    ``normalize`` is true, values are converted to ``[0, 1]`` for training.
    """

    with Image.open(path) as image:
        array = np.asarray(image.convert("L"), dtype=np.float32)
    if normalize:
        array = array / 255.0
    return torch.from_numpy(array).unsqueeze(0)


def save_grayscale_tensor(image: Tensor, path: str | Path) -> None:
    """Save a ``(H,W)``, ``(1,H,W)``, or ``(B,1,H,W)`` tensor as uint8 PNG."""

    tensor = image.detach().cpu().float()
    if tensor.ndim == 4:
        if tensor.shape[0] != 1:
            raise ValueError("save_grayscale_tensor only saves one image at a time")
        tensor = tensor[0]
    if tensor.ndim == 3:
        if tensor.shape[0] != 1:
            raise ValueError("expected one grayscale channel")
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError("expected image tensor with shape (H,W), (1,H,W), or (1,1,H,W)")

    array = tensor.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8).numpy()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path)
