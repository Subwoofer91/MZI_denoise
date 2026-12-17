"""Load the historical profile and exercise its temporal architecture on CPU."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from mzdenoise.config import load_config
from mzdenoise.models import build_model
from mzdenoise.training.runner import expand_phases


def main():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = load_config(ROOT / "configs/training.yaml")
    phases = [name for name, _ in expand_phases(cfg)]
    frames = cfg["model"]["input_frames"]
    if frames != cfg["data"]["windows"]["frame_window_length"] or not phases:
        raise ValueError("Inconsistent archive profile")
    full = build_model(cfg)
    print("Profile:", cfg["model"]["name"], "frames:", frames,
          "parameters:", sum(p.numel() for p in full.parameters()))
    print("Phases:", phases)
    del full
    cfg["model"]["channels"] = [4, 8, 16, 24, 32][:len(cfg["model"]["channels"])]
    model = build_model(cfg).eval()
    with torch.inference_mode():
        pred = model(torch.rand(1, frames, 1, 32, 32))
    if pred.shape != (1, 1, 32, 32) or not torch.isfinite(pred).all():
        raise ValueError("Invalid prediction")
    print("PASS: reduced-channel synthetic forward pass")


if __name__ == "__main__":
    main()
