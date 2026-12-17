"""Training utility helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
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


def select_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


class JsonlLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
