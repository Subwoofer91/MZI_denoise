"""Training utility helpers."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def seed_everything(config: dict[str, Any]) -> None:
    seed = int(config.get("seed", {}).get("global", 42))
    random.seed(seed)
    np.random.seed(int(config.get("seed", {}).get("numpy", seed)))
    torch.manual_seed(int(config.get("seed", {}).get("torch", seed)))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config.get("seed", {}).get("cuda", seed)))
    deterministic = bool(config.get("seed", {}).get("deterministic", False))
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
