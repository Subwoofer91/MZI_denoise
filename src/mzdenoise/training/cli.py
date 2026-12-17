"""Train the single-path model from a prepared dataset, starting with fresh optimizers."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from mzdenoise.config import (
    PROJECT,
    TRAIN_CONFIG,
    load_config,
    resolve_data_path,
    resolve_datasets_root,
    resolve_runs_root,
)
from mzdenoise.datasets import build_datasets_from_manifest
from mzdenoise.io.checksums import sha256
from mzdenoise.models import build_model
from mzdenoise.runtime import choose_device

from .checkpoints import load_checkpoint
from .runner import Trainer
from .runs import next_run_dir
from .schedule import expand_phases
from .utils import seed_everything


def record_inputs(run_dir, manifest, device, init_from, datasets):
    """Keep enough provenance to compare runs, without dumping private workspace diffs."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    paths = {
        row[field]
        for dataset in datasets
        for row in dataset.rows
        for field in ("video_path", "target_image_path")
    }
    snapshot = {
        "git_head": commit,
        "python": platform.python_version(),
        "platform": platform.system(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "manifest_sha256": sha256(manifest),
        "init_weights_sha256": sha256(init_from) if init_from else None,
        "input_sha256": {
            path: sha256(resolve_data_path(path, datasets[0].datasets_root))
            for path in sorted(paths)
        },
        "sources": {
            path.relative_to(PROJECT).as_posix(): sha256(path)
            for path in sorted((PROJECT / "src/mzdenoise").rglob("*.py"))
        },
    }
    shutil.copyfile(manifest, run_dir / "train_val.csv")
    (run_dir / "provenance.json").write_text(
        json.dumps(snapshot, indent=2) + "\n", encoding="utf-8"
    )


def train(
    config,
    *,
    datasets_root: Path,
    manifest: Path,
    device: torch.device,
    run_dir: Path | None = None,
    runs_root: Path | None = None,
    init_from: Path | None = None,
) -> Path:
    seed_everything(config)
    expand_phases(config)
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Run python mzi.py prepare first.")
    datasets = build_datasets_from_manifest(manifest, datasets_root=datasets_root)
    model = build_model(config)
    if init_from:
        load_checkpoint(init_from, model=model)
        config["training"]["initialization"] = "weights_only"
    if run_dir:
        run_dir.mkdir(parents=True, exist_ok=False)
    else:
        run_dir = next_run_dir(
            runs_root or resolve_runs_root(config), pattern=config["run"]["run_root_pattern"]
        )
    record_inputs(run_dir, manifest, device, init_from, datasets)
    print(
        f"Training on {device}: {len(datasets[0])} train / {len(datasets[1])} val -> {run_dir}",
        flush=True,
    )
    trainer = Trainer(config, model, datasets, run_dir, device)
    trainer.fit()
    return run_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--datasets-root", type=Path)
    parser.add_argument("--manifest", type=Path, help="Override the generated train/val manifest")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--phases", nargs="+", help="Ordered phase names. Default: A through D")
    parser.add_argument(
        "--init-from", type=Path, help="Load only model weights. Epoch and optimizer restart."
    )
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--runs-root", type=Path)
    destination.add_argument("--run-dir", type=Path, help="Explicit new run directory")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    if args.phases:
        config["phase_order"] = args.phases
    root = args.datasets_root or resolve_datasets_root(config)
    manifest = args.manifest or root / config["data"]["manifest_train_val"]
    train(
        config,
        datasets_root=root,
        manifest=manifest,
        device=choose_device(args.device),
        run_dir=args.run_dir,
        runs_root=args.runs_root,
        init_from=args.init_from,
    )


if __name__ == "__main__":
    main()
