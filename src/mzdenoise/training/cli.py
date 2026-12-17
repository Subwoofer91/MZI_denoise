"""Command-line entry point for full MZI denoising training."""

from __future__ import annotations

import argparse
from pathlib import Path

from mzdenoise.config import load_config, resolve_datasets_root, resolve_model_root, resolve_runs_root
from mzdenoise.datasets import build_datasets_from_manifest, maybe_wrap_identity_self_pass, maybe_wrap_target_corruption_self_pass
from mzdenoise.models import build_model
from mzdenoise.training.checkpoints import load_checkpoint
from mzdenoise.training.distributed import (
    broadcast_object,
    cleanup_distributed,
    init_distributed,
    wrap_ddp,
)
from mzdenoise.training.runner import Trainer, expand_phases
from mzdenoise.training.runs import next_run_dir
from mzdenoise.training.source import write_source_snapshot
from mzdenoise.training.utils import seed_everything


def _set_torch_sharing_strategy() -> None:
    try:
        import torch.multiprocessing as multiprocessing

        multiprocessing.set_sharing_strategy("file_system")
    except (RuntimeError, ValueError):
        pass


def _manifest_path(model_root: Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else model_root / path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/training.yaml")
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument("--runs-root", default=None)
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Explicit new run directory (must not already exist)",
    )
    parser.add_argument("--model-root", default=None)
    parser.add_argument("--synthetic-manifest", default="manifests/synthetic_train_val.csv")
    parser.add_argument("--real-manifest", default=None)
    parser.add_argument("--phases", nargs="*", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume-from", default=None)
    args = parser.parse_args(argv)
    _set_torch_sharing_strategy()

    config = load_config(args.config)
    distributed = init_distributed(config, requested_device=args.device)
    seed_everything(config)
    datasets_root = Path(args.datasets_root).resolve() if args.datasets_root else resolve_datasets_root(config)
    runs_root = Path(args.runs_root).resolve() if args.runs_root else resolve_runs_root(config)
    model_root = (
        Path(args.model_root).resolve()
        if args.model_root
        else resolve_model_root(config, fallback=Path(args.config).resolve().parents[1])
    )
    device = distributed.device

    data_cfg = config.get("data", {})
    real_manifest = args.real_manifest or data_cfg.get("manifest_train_val", "manifests/real_train_val.csv")
    manifest_paths = {
        "synthetic": _manifest_path(model_root, args.synthetic_manifest),
        "real": _manifest_path(model_root, real_manifest),
    }
    requested_phases = expand_phases(config, args.phases)
    required_datasets = {
        str(phase_cfg.get("dataset", "real" if name.lower().startswith(("r", "real")) else "synthetic"))
        for name, phase_cfg in requested_phases
    }
    datasets = {}
    for dataset_name in sorted(required_datasets):
        manifest_path = manifest_paths[dataset_name]
        if not manifest_path.exists():
            raise FileNotFoundError(f"Missing {dataset_name} manifest: {manifest_path}")
        train_dataset, val_dataset = build_datasets_from_manifest(
            manifest_path,
            datasets_root=datasets_root,
            load_target_fft=True,
        )
        train_dataset = maybe_wrap_identity_self_pass(
            train_dataset,
            config,
            dataset_name=dataset_name,
            split="train",
        )
        val_dataset = maybe_wrap_identity_self_pass(
            val_dataset,
            config,
            dataset_name=dataset_name,
            split="val",
        )
        train_dataset = maybe_wrap_target_corruption_self_pass(
            train_dataset,
            config,
            dataset_name=dataset_name,
            split="train",
        )
        val_dataset = maybe_wrap_target_corruption_self_pass(
            val_dataset,
            config,
            dataset_name=dataset_name,
            split="val",
        )
        datasets[dataset_name] = (train_dataset, val_dataset)
        train_len = len(train_dataset)
        val_len = len(val_dataset)
        if train_len == 0 or val_len == 0:
            raise ValueError(
                f"{dataset_name} manifest must contain non-empty train and val splits: "
                f"train={train_len}, val={val_len}"
            )

    run_cfg = config.get("run", {})
    if distributed.is_main:
        run_dir_error = None
        if args.run_dir:
            run_dir = Path(args.run_dir).resolve()
            if run_dir.exists():
                run_dir_error = f"explicit run directory already exists: {run_dir}"
            else:
                run_dir.mkdir(parents=True)
        else:
            run_dir = next_run_dir(
                runs_root,
                pattern=str(run_cfg.get("run_root_pattern", "run_{index:04d}")),
            )
    else:
        run_dir = None
        run_dir_error = None
    allocation = broadcast_object(
        {"run_dir": str(run_dir), "error": run_dir_error},
        distributed,
    )
    if allocation["error"]:
        cleanup_distributed(distributed)
        raise FileExistsError(str(allocation["error"]))
    run_dir = Path(allocation["run_dir"])
    if distributed.is_main:
        write_source_snapshot(
            run_dir,
            model_root=model_root,
            enabled=bool(run_cfg.get("save_source_snapshot", True)),
        )

    model = build_model(config).to(device)
    resume_from = args.resume_from or run_cfg.get("resume_from")
    if resume_from:
        load_checkpoint(resume_from, model=model, map_location=device)
    model = wrap_ddp(model, distributed, config)

    trainer = Trainer(
        config=config,
        model=model,
        datasets=datasets,
        run_dir=run_dir,
        device=device,
        distributed_context=distributed,
    )
    try:
        for phase_name, phase_config in requested_phases:
            trainer.train_phase(phase_name, phase_config)
    finally:
        trainer.close()
        cleanup_distributed(distributed)
    if distributed.is_main:
        print(f"training finished -> {run_dir}")


if __name__ == "__main__":
    main()
