"""Training loop for configured MZI denoising phases."""

from __future__ import annotations

import csv
from datetime import datetime, timedelta
import gc
import json
from pathlib import Path
import time
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from mzdenoise.config import write_yaml
from mzdenoise.datasets.samplers import build_noise_group_sampler
from mzdenoise.evaluation.metrics import gaussian_ssim_per_image
from mzdenoise.io.images import save_grayscale_tensor
from mzdenoise.physics.r2fft import r2fft_l1_per_sample
from mzdenoise.training.checkpoints import load_checkpoint, save_checkpoint
from mzdenoise.training.distributed import DistributedContext, barrier, reduce_sum, unwrap_model
from mzdenoise.training.freezing import apply_phase_freeze
from mzdenoise.training.losses import (
    LossWeights,
    MZCompositeLoss,
    baseline_relative_fft_objective,
    ramp_value,
)
from mzdenoise.training.utils import JsonlLogger


class EarlyStopper:
    def __init__(self, *, patience: int, min_delta_relative: float) -> None:
        self.patience = int(patience)
        self.min_delta_relative = float(min_delta_relative)
        self.best = float("inf")
        self.bad_epochs = 0

    def update(self, value: float) -> bool:
        if value < self.best * (1.0 - self.min_delta_relative):
            self.best = value
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.bad_epochs >= self.patience


def _default_dataset_name(phase_name: str) -> str:
    lowered = phase_name.lower()
    if lowered.startswith("real") or lowered.startswith("r"):
        return "real"
    return "synthetic"


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours:d}h{minutes:02d}m{seconds:02d}s"
    if minutes:
        return f"{minutes:d}m{seconds:02d}s"
    return f"{seconds:d}s"


def _progress_bar(current: float, total: float, *, width: int = 24) -> str:
    if total <= 0:
        return f"[{'-' * width}]"
    fraction = min(max(float(current) / float(total), 0.0), 1.0)
    filled = min(width, int(fraction * width))
    if filled >= width:
        body = "=" * width
    else:
        body = "=" * filled + ">" + "-" * (width - filled - 1)
    return f"[{body}]"


class Trainer:
    def __init__(
        self,
        *,
        config: dict[str, Any],
        model: nn.Module,
        datasets: dict[str, tuple[Any, Any]],
        run_dir: str | Path,
        device: torch.device,
        distributed_context: DistributedContext | None = None,
    ) -> None:
        self.config = config
        self.model = model.to(device)
        self.base_model = unwrap_model(self.model)
        self.datasets = datasets
        self.run_dir = Path(run_dir)
        self.device = device
        self.distributed = distributed_context or DistributedContext(
            enabled=False,
            rank=0,
            local_rank=0,
            world_size=1,
            device=device,
            backend="none",
        )
        self.loss_fn = MZCompositeLoss(config).to(device)
        self.global_epoch = 0
        self.total_planned_epochs = sum(
            int(phase_config.get("epochs", 1))
            for _, phase_config in expand_phases(config)
        )
        self.run_started = time.perf_counter()
        self.checkpoint_summary_path = self.run_dir / "logs" / "checkpoint_summary.json"
        configured_phase_order = config.get("phase_order")
        final_phase = (
            str(configured_phase_order[-1])
            if isinstance(configured_phase_order, list) and configured_phase_order
            else "final"
        )
        self.checkpoint_summary: dict[str, Any] = {
            "policy": {
                "intermediate_gates_are_diagnostic_only": True,
                "transition_priority": ["after_ramp_best", "last"],
                "final_qualification_after_phase": final_phase,
            },
            "phases": {},
        }
        self.jsonl = JsonlLogger(self.run_dir / "logs" / "events.jsonl") if self.distributed.is_main else None
        self.csv_path = self.run_dir / "logs" / "metrics.csv"
        if self.distributed.is_main:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_header_written = False
        self.writer = self._build_tensorboard_writer()
        if self.distributed.is_main:
            write_yaml(config, self.run_dir / "config.yaml")
        barrier(self.distributed)

    def _overall_eta(self, completed_epochs: float) -> tuple[str, str, float]:
        completed_epochs = min(
            max(float(completed_epochs), 0.0),
            float(self.total_planned_epochs),
        )
        progress = (
            completed_epochs / self.total_planned_epochs
            if self.total_planned_epochs > 0
            else 1.0
        )
        if completed_epochs <= 0.0:
            return "unknown", "unknown", progress
        elapsed = time.perf_counter() - self.run_started
        seconds_per_epoch = elapsed / completed_epochs
        remaining = max(0.0, self.total_planned_epochs - completed_epochs)
        eta_seconds = seconds_per_epoch * remaining
        finish = datetime.now().astimezone() + timedelta(seconds=eta_seconds)
        return _format_duration(eta_seconds), finish.strftime("%m-%d %H:%M"), progress

    def _build_tensorboard_writer(self):
        if not self.distributed.is_main:
            return None
        if not self.config.get("logging", {}).get("tensorboard", True):
            return None
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError:
            return None
        return SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()

    @staticmethod
    def _cleanup_loader(loader: DataLoader | None) -> None:
        if loader is None:
            return
        iterator = getattr(loader, "_iterator", None)
        shutdown_workers = getattr(iterator, "_shutdown_workers", None)
        if callable(shutdown_workers):
            shutdown_workers()
        if hasattr(loader, "_iterator"):
            loader._iterator = None
        gc.collect()

    def _loader(
        self,
        dataset: Any,
        *,
        train: bool,
        phase_config: dict[str, Any] | None = None,
        epoch_index: int = 0,
    ) -> DataLoader:
        training_cfg = self.config.get("training", {})
        batch_cfg = training_cfg.get("batch_size", {})
        loader_cfg = training_cfg.get("dataloader", {})
        batch_size = int(batch_cfg.get("per_device", batch_cfg.get("initial", 1)))
        num_workers = int(loader_cfg.get("num_workers", 2))
        phase_config = phase_config or {}
        drop_last = bool(loader_cfg.get("drop_last", False)) if train else False
        sampler = None
        shuffle = train

        if train:
            rows = getattr(dataset, "rows", None)
            if isinstance(rows, list):
                sampler = build_noise_group_sampler(
                    rows,
                    phase_config=phase_config,
                    distributed_context=self.distributed,
                    seed=int(self.config.get("seed", {}).get("dataloader", 42)),
                    epoch_index=epoch_index,
                    drop_last=drop_last,
                )

        if sampler is not None:
            shuffle = False
        elif self.distributed.enabled:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.distributed.world_size,
                rank=self.distributed.rank,
                shuffle=train,
                drop_last=drop_last,
            )
            shuffle = False

        kwargs: dict[str, Any] = {}
        if num_workers > 0:
            kwargs["prefetch_factor"] = int(loader_cfg.get("prefetch_factor", 2))
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=bool(loader_cfg.get("pin_memory", True)),
            persistent_workers=bool(loader_cfg.get("persistent_workers", False))
            and num_workers > 0,
            **kwargs,
        )

    def _autocast(self):
        amp_cfg = self.config.get("training", {}).get("amp", {})
        enabled = bool(amp_cfg.get("enabled", True)) and self.device.type == "cuda"
        precision = str(amp_cfg.get("precision", "bf16")).lower()
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        return torch.autocast(device_type=self.device.type, dtype=dtype, enabled=enabled)

    def _optimizer(self, phase_config: dict[str, Any]) -> torch.optim.Optimizer:
        opt_cfg = self.config.get("optimizer", {})
        lr_cfg = phase_config.get("lr", self.config.get("learning_rate", {}).get("real_warmup", 1e-4))
        weight_decay = float(opt_cfg.get("weight_decay", 1e-4))
        betas = tuple(float(v) for v in opt_cfg.get("betas", [0.9, 0.999]))
        eps = float(opt_cfg.get("eps", 1e-8))

        if isinstance(lr_cfg, dict) and any(key in lr_cfg for key in ("decoder", "temporal")):
            groups = []
            for group_name, lr in lr_cfg.items():
                if group_name == "decoder":
                    prefixes = ("up", "output")
                elif group_name == "temporal":
                    prefixes = ("temporal",)
                else:
                    prefixes = ("encoder", "temporal", "up", "output")
                params = [
                    parameter
                    for name, parameter in self.base_model.named_parameters()
                    if parameter.requires_grad and name.startswith(prefixes)
                ]
                if params:
                    groups.append({"params": params, "lr": float(lr)})
            if groups:
                return torch.optim.AdamW(groups, weight_decay=weight_decay, betas=betas, eps=eps)

        params = [parameter for parameter in self.base_model.parameters() if parameter.requires_grad]
        if not params:
            raise RuntimeError("No trainable parameters for this phase")
        if isinstance(lr_cfg, dict):
            lr = float(
                lr_cfg.get(
                    "newly_unfrozen_layers",
                    lr_cfg.get("pretrained_layers", self.config.get("learning_rate", {}).get("final", 1e-6)),
                )
            )
        else:
            lr = float(lr_cfg)
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)

    def _scheduler(self, phase_name: str, optimizer: torch.optim.Optimizer):
        sched_cfg = self.config.get("scheduler", {})
        if not sched_cfg.get("enabled", False):
            return None
        if str(sched_cfg.get("stage")) != phase_name:
            return None
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(sched_cfg.get("mode", "min")),
            factor=float(sched_cfg.get("factor", 0.5)),
            patience=int(sched_cfg.get("patience", 3)),
            threshold=float(sched_cfg.get("threshold", 0.01)),
            min_lr=float(sched_cfg.get("min_lr", 1e-7)),
        )

    def _loss_terms(self, phase_config: dict[str, Any]) -> dict[str, bool]:
        default = {
            "pixel": True,
            "S": True,
            "fft": True,
            "r2_profile": False,
            "periodic": False,
            "inner_ring": False,
            "inner_fft_periodic": False,
            "nonradial_stain": False,
            "pre_radial_nonradial_stain": False,
        }
        terms = phase_config.get("loss_terms")
        if isinstance(terms, dict):
            return {
                key: bool(terms.get(key, default[key]))
                for key in default
            }
        return default

    def _fft_hinge_config(self, phase_config: dict[str, Any]) -> dict[str, Any]:
        loss_fft = self.config.get("loss", {}).get("fft", {})
        base = loss_fft.get("baseline_hinge", {}) if isinstance(loss_fft, dict) else {}
        merged = dict(base) if isinstance(base, dict) else {}
        override = phase_config.get("fft_baseline_hinge", {})
        if isinstance(override, dict):
            merged.update(override)
        return merged

    def _weights(self, phase_config: dict[str, Any], epoch_index: int) -> LossWeights:
        loss_cfg = self.config.get("loss", {})

        def ramped(name: str, *, default_final: float = 0.0) -> float:
            cfg = phase_config.get(name, {})
            if not isinstance(cfg, dict):
                cfg = {}
            final_cfg = loss_cfg.get(f"{name}_final", {})
            if not isinstance(final_cfg, dict):
                final_cfg = {}
            return ramp_value(
                float(cfg.get("start", 0.0)),
                float(cfg.get("final", final_cfg.get("default", default_final))),
                int(cfg.get("ramp_epochs", 0)),
                epoch_index,
            )

        return LossWeights(
            alpha=float(loss_cfg.get("alpha", 1.0)),
            beta=ramped("beta"),
            gamma=ramped("gamma"),
            r2_profile=ramped("r2_profile"),
            periodic_peak=ramped("periodic_peak"),
            periodic_spread=ramped("periodic_spread"),
            periodic_leakage=ramped("periodic_leakage"),
            inner_ring=ramped("inner_ring"),
            inner_fft_periodic=ramped("inner_fft_periodic"),
            nonradial_stain=ramped("nonradial_stain"),
            pre_radial_nonradial_stain=ramped("pre_radial_nonradial_stain"),
        )

    def _monitor_value(self, metrics: dict[str, float], phase_config: dict[str, Any]) -> float:
        monitor = phase_config.get("monitor", {"metric": "val_loss"})
        if "metric" in monitor:
            return float(metrics[str(monitor["metric"])])
        weighted = monitor.get("weighted", {})
        value = 0.0
        for key, weight in weighted.items():
            value += float(weight) * float(metrics[key])
        return value

    def _selection_config(self) -> dict[str, Any]:
        evaluation = self.config.get("evaluation", {})
        selection = evaluation.get("best_model_selection", {})
        return selection if isinstance(selection, dict) else {}

    def _required_constraints(self, phase_name: str, *, final: bool) -> list[str]:
        selection = self._selection_config()
        constraints = selection.get("physics_constraints", {})
        if not isinstance(constraints, dict):
            return []
        if final:
            required = constraints.get("final_required", ["S", "fft"])
        else:
            by_phase = constraints.get("required_by_phase", {})
            base_phase = phase_name.partition(":")[0]
            required = by_phase.get(base_phase, constraints.get("default_required", ["S", "fft"]))
        return [str(value).lower() for value in required]

    def _constraint_pass(self, metrics: dict[str, float], required: list[str]) -> bool:
        checks = {
            "s": bool(metrics["S_constraint_pass"]),
            "fft": bool(metrics["FFT_constraint_pass"]),
        }
        return all(checks[name] for name in required)

    @staticmethod
    def _image_rank(metrics: dict[str, float]) -> tuple[float, float]:
        """Lower MAE wins; SSIM is the deterministic tie breaker."""

        return (float(metrics["model_MAE"]), -float(metrics["model_SSIM"]))

    def _add_selection_metrics(
        self,
        metrics: dict[str, Any],
        phase_name: str,
    ) -> dict[str, float]:
        selection = self._selection_config()
        constraints = selection.get("physics_constraints", {})
        if not isinstance(constraints, dict):
            constraints = {}
        s_max = float(constraints.get("s_ratio_max", 1.05))
        fft_max = float(constraints.get("fft_ratio_max", 1.05))
        enriched = dict(metrics)
        enriched.update(
            {
                "S_ratio_limit": s_max,
                "FFT_ratio_limit": fft_max,
                "S_gate_pass": float(metrics["model_vs_baseline_S_ratio"] <= s_max),
                "FFT_gate_pass": float(metrics["model_vs_baseline_FFT_ratio"] <= fft_max),
                "S_constraint_pass": float(metrics["model_vs_baseline_S_ratio"] <= s_max),
                "FFT_constraint_pass": float(metrics["model_vs_baseline_FFT_ratio"] <= fft_max),
            }
        )
        enriched["physics_max_ratio"] = max(
            float(metrics["model_vs_baseline_S_ratio"]),
            float(metrics["model_vs_baseline_FFT_ratio"]),
        )
        enriched["phase_constraint_pass"] = float(
            self._constraint_pass(enriched, self._required_constraints(phase_name, final=False))
        )
        enriched["final_constraint_pass"] = float(
            self._constraint_pass(enriched, self._required_constraints(phase_name, final=True))
        )
        # Gate labels are diagnostics only. They are never consulted for phase
        # transitions or early stopping.
        enriched["gate_pass"] = enriched["phase_constraint_pass"]
        enriched["gate_fail"] = float(not bool(enriched["gate_pass"]))
        enriched["final_physics_gate_pass"] = enriched["final_constraint_pass"]
        enriched["final_physics_gate_fail"] = float(
            not bool(enriched["final_physics_gate_pass"])
        )
        return enriched

    def _write_metrics(self, row: dict[str, Any]) -> None:
        if not self.distributed.is_main:
            return
        assert self.jsonl is not None
        self.jsonl.write(row)
        fieldnames = list(row.keys())
        with self.csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if not self._csv_header_written:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)
        if self.writer is not None:
            for key, value in row.items():
                if isinstance(value, (float, int)) and key not in {"epoch"}:
                    self.writer.add_scalar(key, value, int(row["epoch"]))

    def _move_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        moved = dict(batch)
        for key in ("video", "target", "target_s", "target_center", "target_fft"):
            if key in moved and torch.is_tensor(moved[key]):
                moved[key] = moved[key].to(self.device, non_blocking=True)
        return moved

    def _predict(
        self,
        batch: dict[str, Any],
        *,
        return_aux: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        kwargs: dict[str, Any] = {}
        if bool(getattr(self.base_model, "accepts_target_center", False)):
            kwargs["target_center"] = batch.get("target_center")
        if return_aux:
            kwargs["return_aux"] = True
        return self.model(batch["video"], **kwargs)

    def _save_validation_artifacts(self, batch: dict[str, Any], pred: torch.Tensor, phase: str, epoch: int) -> None:
        if not self.distributed.is_main:
            return
        cfg = self.config.get("logging", {}).get("save_validation_artifacts", {})
        if not any(cfg.values()):
            return
        out_dir = self.run_dir / "artifacts" / phase / f"epoch_{epoch:04d}"
        sample_id = str(batch["sample_id"][0])
        if cfg.get("predictions", True):
            save_grayscale_tensor(pred[0], out_dir / f"{sample_id}_pred.png")
        if cfg.get("baseline", True):
            baseline = batch["video"][0].mean(dim=0)
            save_grayscale_tensor(baseline, out_dir / f"{sample_id}_baseline.png")
        if cfg.get("error", True):
            error = (pred[0] - batch["target"][0]).abs()
            save_grayscale_tensor(error, out_dir / f"{sample_id}_error.png")

    def _accum_steps(self) -> int:
        grad_cfg = self.config.get("training", {}).get("gradient_accumulation", {})
        if not grad_cfg.get("enabled", True):
            return 1
        batch_cfg = self.config.get("training", {}).get("batch_size", {})
        per_device_batch = int(batch_cfg.get("per_device", batch_cfg.get("initial", 1)))
        target_global = int(
            grad_cfg.get(
                "target_global_batch",
                grad_cfg.get("target_effective_batch", per_device_batch * self.distributed.world_size),
            )
        )
        current_global = max(1, per_device_batch * self.distributed.world_size)
        return max(1, (target_global + current_global - 1) // current_global)

    def _reduce_average(self, totals: dict[str, float], steps: int, prefix: str) -> dict[str, float]:
        names = tuple(totals)
        values = torch.tensor(
            [totals[name] for name in names] + [float(steps)],
            device=self.device,
            dtype=torch.float64,
        )
        values = reduce_sum(values, self.distributed)
        denom = max(float(values[-1].item()), 1.0)
        return {
            f"{prefix}_{name}": float(values[index].item() / denom)
            for index, name in enumerate(names)
        }

    @staticmethod
    def _checkpoint_record(
        path: Path,
        metrics: dict[str, Any],
        *,
        epoch_in_phase: int,
    ) -> dict[str, Any]:
        metric_keys = (
            "val_metric",
            "model_MAE",
            "model_SSIM",
            "model_S_rel_abs",
            "model_S_rel_l2",
            "model_FFT_err",
            "model_R2_profile_err",
            "model_inner_ring_err",
            "model_inner_fft_periodic",
            "model_inner_fft_periodic_peak",
            "model_inner_fft_periodic_spread",
            "model_inner_fft_periodic_leakage",
            "model_periodic_peak_err",
            "model_periodic_spread",
            "model_periodic_leakage",
            "model_periodic_loss",
            "model_nonradial_stain",
            "model_pre_radial_nonradial_stain",
            "baseline_MAE",
            "baseline_SSIM",
            "baseline_S_rel_abs",
            "baseline_S_rel_l2",
            "baseline_FFT_err",
            "model_vs_baseline_S_ratio",
            "model_vs_baseline_FFT_ratio",
            "model_vs_baseline_MAE_ratio",
            "model_vs_baseline_SSIM_ratio",
        )
        return {
            "path": str(path),
            "global_epoch": int(metrics["epoch"]),
            "epoch_in_phase": int(epoch_in_phase),
            "beta": float(metrics["beta"]),
            "gamma": float(metrics["gamma"]),
            "r2_profile_weight": float(metrics.get("r2_profile_weight", 0.0)),
            "periodic_peak_weight": float(metrics.get("periodic_peak_weight", 0.0)),
            "periodic_spread_weight": float(metrics.get("periodic_spread_weight", 0.0)),
            "periodic_leakage_weight": float(metrics.get("periodic_leakage_weight", 0.0)),
            "inner_ring_weight": float(metrics.get("inner_ring_weight", 0.0)),
            "inner_fft_periodic_weight": float(metrics.get("inner_fft_periodic_weight", 0.0)),
            "nonradial_stain_weight": float(metrics.get("nonradial_stain_weight", 0.0)),
            "pre_radial_nonradial_stain_weight": float(
                metrics.get("pre_radial_nonradial_stain_weight", 0.0)
            ),
            "gate_status": "gate_pass" if bool(metrics["gate_pass"]) else "gate_fail",
            "gate_pass": bool(metrics["gate_pass"]),
            "gate_fail": bool(metrics["gate_fail"]),
            "S_gate_pass": bool(metrics["S_gate_pass"]),
            "FFT_gate_pass": bool(metrics["FFT_gate_pass"]),
            "final_physics_gate_pass": bool(metrics["final_physics_gate_pass"]),
            "metrics": {
                key: float(metrics[key])
                for key in metric_keys
                if key in metrics
            },
        }

    def _write_checkpoint_summary(self) -> None:
        if not self.distributed.is_main:
            return
        self.checkpoint_summary_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.checkpoint_summary_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(self.checkpoint_summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(self.checkpoint_summary_path)

    def _initialize_phase_summary(
        self,
        phase_name: str,
        *,
        ramp_complete_epoch: int,
        min_epochs: int,
        early_stop_start_epoch: int,
    ) -> None:
        if not self.distributed.is_main:
            return
        self.checkpoint_summary["phases"][phase_name] = {
            "best_image": None,
            "best_fft_safe": None,
            "best_s_safe": None,
            "best_phase_metric": None,
            "after_ramp_best": None,
            "last": None,
            "transition": None,
            "ramp_complete_epoch": int(ramp_complete_epoch),
            "min_epochs": int(min_epochs),
            "early_stop_start_epoch": int(early_stop_start_epoch),
            "gates_control_flow": False,
        }
        self._write_checkpoint_summary()

    def _record_checkpoint(
        self,
        phase_name: str,
        category: str,
        path: Path,
        metrics: dict[str, Any],
        *,
        epoch_in_phase: int,
    ) -> None:
        if not self.distributed.is_main:
            return
        phase_summary = self.checkpoint_summary["phases"][phase_name]
        record = self._checkpoint_record(
            path,
            metrics,
            epoch_in_phase=epoch_in_phase,
        )
        record["ramp_final_reached"] = bool(
            epoch_in_phase >= max(1, int(phase_summary["ramp_complete_epoch"]))
        )
        phase_summary[category] = record
        self._write_checkpoint_summary()

    def _select_phase_transition(self, phase_name: str) -> Path:
        after_ramp = self.run_dir / "checkpoints" / f"{phase_name}_after_ramp_best.pt"
        last = self.run_dir / "checkpoints" / f"{phase_name}_last.pt"
        transition_path = after_ramp if after_ramp.exists() else last
        if not transition_path.exists():
            raise FileNotFoundError(
                f"phase {phase_name} produced neither after-ramp best nor last checkpoint"
            )
        category = "after_ramp_best" if transition_path == after_ramp else "last"
        barrier(self.distributed)
        load_checkpoint(transition_path, model=self.base_model, map_location=self.device)
        barrier(self.distributed)
        if self.distributed.is_main:
            phase_summary = self.checkpoint_summary["phases"][phase_name]
            phase_summary["transition"] = {
                "category": category,
                "path": str(transition_path),
                "reason": (
                    "preferred checkpoint selected only after beta/gamma reached final"
                    if category == "after_ramp_best"
                    else "fallback because no after-ramp checkpoint was available"
                ),
                "gate_used_for_transition": False,
            }
            self._write_checkpoint_summary()
            print(
                f"[transition] phase={phase_name} category={category} "
                f"gate_used=False checkpoint={transition_path}",
                flush=True,
            )
        return transition_path

    def _save_checkpoint_if_main(
        self,
        path: Path,
        *,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        epoch: int,
        phase: str,
        metrics: dict[str, Any],
        include_training_state: bool = True,
    ) -> None:
        if self.distributed.is_main:
            save_checkpoint(
                path,
                model=self.base_model,
                optimizer=optimizer if include_training_state else None,
                scheduler=scheduler if include_training_state else None,
                scaler=scaler if include_training_state else None,
                epoch=epoch,
                phase=phase,
                metrics=metrics,
                config=self.config,
            )
        barrier(self.distributed)

    def train_phase(self, phase_name: str, phase_config: dict[str, Any]) -> None:
        dataset_name = str(phase_config.get("dataset", _default_dataset_name(phase_name)))
        if dataset_name not in self.datasets:
            raise FileNotFoundError(f"Missing {dataset_name} dataset for phase {phase_name}")
        train_dataset, _ = self.datasets[dataset_name]

        apply_phase_freeze(self.base_model, phase_name, phase_config)
        optimizer = self._optimizer(phase_config)
        scheduler = self._scheduler(phase_name, optimizer)
        amp_cfg = self.config.get("training", {}).get("amp", {})
        scaler = torch.cuda.amp.GradScaler(
            enabled=bool(amp_cfg.get("enabled", True))
            and str(amp_cfg.get("precision", "bf16")).lower() == "fp16"
            and self.device.type == "cuda"
        )
        early_cfg = phase_config.get("early_stop", {})
        early = EarlyStopper(
            patience=int(early_cfg.get("patience", 5)),
            min_delta_relative=float(early_cfg.get("min_delta_relative", 0.003)),
        )

        epochs = int(phase_config.get("epochs", 1))
        min_epochs = int(early_cfg.get("min_epochs", 1))
        ramp_complete_epoch = max(
            int(phase_config.get(name, {}).get("ramp_epochs", 0))
            for name in (
                "beta",
                "gamma",
                "r2_profile",
                "periodic_peak",
                "periodic_spread",
                "periodic_leakage",
                "inner_ring",
                "inner_fft_periodic",
                "nonradial_stain",
                "pre_radial_nonradial_stain",
            )
        )
        post_ramp_observation_epochs = int(
            early_cfg.get("post_ramp_observation_epochs", 0)
        )
        if min_epochs < ramp_complete_epoch:
            raise ValueError(
                f"phase {phase_name}: min_epochs={min_epochs} must be >= "
                f"ramp_epochs={ramp_complete_epoch}"
            )
        if ramp_complete_epoch > epochs:
            raise ValueError(
                f"phase {phase_name}: ramp_epochs={ramp_complete_epoch} exceeds epochs={epochs}"
            )
        early_stop_start_epoch = max(
            1,
            min_epochs,
            ramp_complete_epoch + post_ramp_observation_epochs,
        )
        early_stop_enabled = bool(early_cfg.get("enabled", True))
        terms = self._loss_terms(phase_config)
        fft_hinge_config = self._fft_hinge_config(phase_config)
        accum_steps = self._accum_steps()
        best_image_rank: tuple[float, float] | None = None
        best_fft_safe_rank: tuple[float, float] | None = None
        best_s_safe_rank: tuple[float, float] | None = None
        best_phase_metric_value = float("inf")
        after_ramp_best_value = float("inf")
        self._initialize_phase_summary(
            phase_name,
            ramp_complete_epoch=ramp_complete_epoch,
            min_epochs=min_epochs,
            early_stop_start_epoch=early_stop_start_epoch,
        )
        barrier(self.distributed)
        if self.distributed.is_main:
            print(
                f"[phase-policy] phase={phase_name} epochs={epochs} min_epochs={min_epochs} "
                f"ramp_complete_epoch={ramp_complete_epoch} "
                f"post_ramp_observation={post_ramp_observation_epochs} "
                f"early_stop_enabled={early_stop_enabled} "
                f"early_stop_start_epoch={early_stop_start_epoch} "
                "gates_are_diagnostic_only=True",
                flush=True,
            )

        for epoch_index in range(epochs):
            train_loader = self._loader(
                train_dataset,
                train=True,
                phase_config=phase_config,
                epoch_index=epoch_index,
            )
            if hasattr(train_loader.sampler, "set_epoch"):
                train_loader.sampler.set_epoch(self.global_epoch)
            self.global_epoch += 1
            weights = self._weights(phase_config, epoch_index)
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            totals = {
                "loss": 0.0,
                "pixel": 0.0,
                "S": 0.0,
                "fft": 0.0,
                "fft_target": 0.0,
                "fft_baseline": 0.0,
                "fft_hinge": 0.0,
                "r2_profile": 0.0,
                "periodic": 0.0,
                "periodic_peak": 0.0,
                "periodic_spread": 0.0,
                "periodic_leakage": 0.0,
                "inner_ring": 0.0,
                "inner_fft_periodic": 0.0,
                "inner_fft_periodic_peak": 0.0,
                "inner_fft_periodic_spread": 0.0,
                "inner_fft_periodic_leakage": 0.0,
                "nonradial_stain": 0.0,
                "pre_radial_nonradial_stain": 0.0,
            }
            steps = 0
            total_batches = len(train_loader)
            epoch_started = time.perf_counter()
            if self.distributed.is_main:
                print(
                    f"[train] phase={phase_name} epoch={epoch_index + 1}/{epochs} "
                    f"global_epoch={self.global_epoch}/{self.total_planned_epochs} "
                    f"steps={total_batches}",
                    flush=True,
                )
            for step, raw_batch in enumerate(train_loader, start=1):
                batch = self._move_batch(raw_batch)
                if step == 1:
                    expected_frames = int(
                        self.config.get("model", {}).get("input_frames", 50)
                    )
                    if batch["video"].shape[1] != expected_frames:
                        raise ValueError(
                            f"training baseline expected {expected_frames} frames, got "
                            f"{batch['video'].shape[1]}"
                        )
                baseline = batch["video"].float().mean(dim=1)
                with self._autocast():
                    prediction = self._predict(
                        batch,
                        return_aux=terms["pre_radial_nonradial_stain"],
                    )
                    if isinstance(prediction, dict):
                        pred = prediction["pred"]
                        pre_radial_pred = prediction["pre_radial"]
                    else:
                        pred = prediction
                        pre_radial_pred = None
                    loss_dict = self.loss_fn(
                        pred,
                        batch["target"],
                        target_s=batch["target_s"],
                        weights=weights,
                        use_s=terms["S"],
                        use_fft=terms["fft"],
                        use_r2_profile=terms["r2_profile"],
                        use_periodic=terms["periodic"],
                        use_inner_ring=terms["inner_ring"],
                        use_inner_fft_periodic=terms["inner_fft_periodic"],
                        use_nonradial_stain=terms["nonradial_stain"],
                        use_pre_radial_nonradial_stain=terms["pre_radial_nonradial_stain"],
                        target_center=batch.get("target_center"),
                        target_fft=batch.get("target_fft"),
                        pre_radial_pred=pre_radial_pred,
                        baseline=baseline,
                        fft_hinge_config=fft_hinge_config,
                    )
                    loss = loss_dict["loss"] / accum_steps
                scaler.scale(loss).backward()
                should_step = step % accum_steps == 0 or step == total_batches
                if should_step:
                    clip_cfg = self.config.get("training", {}).get("gradient_clip", {})
                    if clip_cfg.get("enabled", True):
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.base_model.parameters(),
                            max_norm=float(clip_cfg.get("max_norm", 1.0)),
                        )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                step_values = {
                    key: float(loss_dict[key].detach().cpu())
                    for key in totals
                }
                for key, value in step_values.items():
                    totals[key] += value
                steps += 1
                if self.distributed.is_main:
                    elapsed = time.perf_counter() - epoch_started
                    seconds_per_step = elapsed / step
                    eta = seconds_per_step * (total_batches - step)
                    completed_epochs = self.global_epoch - 1 + step / max(total_batches, 1)
                    run_eta, finish_at, run_progress = self._overall_eta(completed_epochs)
                    learning_rates = [float(group["lr"]) for group in optimizer.param_groups]
                    lr = max(learning_rates) if learning_rates else 0.0
                    memory_gib = (
                        torch.cuda.memory_allocated(self.device) / 2**30
                        if self.device.type == "cuda"
                        else 0.0
                    )
                    peak_memory_gib = (
                        torch.cuda.max_memory_allocated(self.device) / 2**30
                        if self.device.type == "cuda"
                        else 0.0
                    )
                    step_progress = step / max(total_batches, 1)
                    print(
                        f"[train] {_progress_bar(step, total_batches)} "
                        f"step={step}/{total_batches} ({step_progress:.1%}) "
                        f"phase={phase_name} epoch={epoch_index + 1}/{epochs} "
                        f"overall={run_progress:.1%} loss={step_values['loss']:.6f} "
                        f"pixel={step_values['pixel']:.6f} S={step_values['S']:.6f} "
                        f"fft_obj={step_values['fft']:.6f} "
                        f"fft_target={step_values['fft_target']:.6f} "
                        f"fft_base={step_values['fft_baseline']:.6f} "
                        f"fft_hinge={step_values['fft_hinge']:.6f} "
                        f"r2={step_values['r2_profile']:.6f} "
                        f"inner={step_values['inner_ring']:.6f} "
                        f"inner_fft={step_values['inner_fft_periodic']:.6f} "
                        f"stain={step_values['nonradial_stain']:.6f} "
                        f"pre_stain={step_values['pre_radial_nonradial_stain']:.6f} "
                        f"periodic={step_values['periodic']:.6f} lr={lr:.3e} "
                        f"avg_step={seconds_per_step:.2f}s epoch_eta={_format_duration(eta)} "
                        f"run_eta_max={run_eta} finish_max={finish_at} "
                        f"gpu_mem_now={memory_gib:.1f}GiB "
                        f"gpu_mem_peak={peak_memory_gib:.1f}GiB",
                        flush=True,
                    )

            train_metrics = self._reduce_average(totals, steps, "train")
            self._cleanup_loader(train_loader)
            val_metrics = self._add_selection_metrics(
                self.validate_phase(phase_name, phase_config, terms, weights),
                phase_name,
            )
            metric_row = {
                "epoch": self.global_epoch,
                "phase": phase_name,
                "rank_world_size": self.distributed.world_size,
                "accum_steps": accum_steps,
                "beta": weights.beta,
                "gamma": weights.gamma,
                "r2_profile_weight": weights.r2_profile,
                "periodic_peak_weight": weights.periodic_peak,
                "periodic_spread_weight": weights.periodic_spread,
                "periodic_leakage_weight": weights.periodic_leakage,
                "inner_ring_weight": weights.inner_ring,
                "inner_fft_periodic_weight": weights.inner_fft_periodic,
                "nonradial_stain_weight": weights.nonradial_stain,
                "pre_radial_nonradial_stain_weight": weights.pre_radial_nonradial_stain,
                **train_metrics,
                **val_metrics,
            }
            monitor_value = self._monitor_value(val_metrics, phase_config)
            metric_row["val_metric"] = monitor_value
            self._write_metrics(metric_row)
            if self.distributed.is_main:
                run_eta, finish_at, run_progress = self._overall_eta(self.global_epoch)
                print(
                    f"[epoch] {_progress_bar(self.global_epoch, self.total_planned_epochs)} "
                    f"phase={phase_name} epoch={epoch_index + 1}/{epochs} "
                    f"global_epoch={self.global_epoch}/{self.total_planned_epochs} "
                    f"overall={run_progress:.1%} train_loss={train_metrics['train_loss']:.6f} "
                    f"val_loss={val_metrics['val_loss']:.6f} val_metric={monitor_value:.6f} "
                    f"S_abs={val_metrics['model_S_rel_abs']:.6f} "
                    f"S/base={val_metrics['model_vs_baseline_S_ratio']:.3f} "
                    f"FFT/base={val_metrics['model_vs_baseline_FFT_ratio']:.3f} "
                    f"inner={val_metrics['val_inner_ring']:.6f} "
                    f"inner_fft={val_metrics['val_inner_fft_periodic']:.6f} "
                    f"stain={val_metrics['val_nonradial_stain']:.6f} "
                    f"pre_stain={val_metrics['val_pre_radial_nonradial_stain']:.6f} "
                    f"gate={'gate_pass' if bool(val_metrics['gate_pass']) else 'gate_fail'} "
                    f"gate_controls_flow=False "
                    f"elapsed={_format_duration(time.perf_counter() - epoch_started)} "
                    f"run_eta_max={run_eta} finish_max={finish_at}",
                    flush=True,
                )

            epoch_in_phase = epoch_index + 1
            early_stop_active = (
                early_stop_enabled and epoch_in_phase >= early_stop_start_epoch
            )
            if early_stop_active:
                early.update(monitor_value)
            if scheduler is not None:
                scheduler.step(monitor_value)
            image_rank = self._image_rank(val_metrics)
            is_best_image = best_image_rank is None or image_rank < best_image_rank
            if is_best_image:
                best_image_rank = image_rank
            is_best_fft_safe = bool(val_metrics["FFT_gate_pass"]) and (
                best_fft_safe_rank is None or image_rank < best_fft_safe_rank
            )
            if is_best_fft_safe:
                best_fft_safe_rank = image_rank
            is_best_s_safe = bool(val_metrics["S_gate_pass"]) and (
                best_s_safe_rank is None or image_rank < best_s_safe_rank
            )
            if is_best_s_safe:
                best_s_safe_rank = image_rank
            is_best_phase_metric = monitor_value < best_phase_metric_value
            if is_best_phase_metric:
                best_phase_metric_value = monitor_value
            after_ramp_eligible = epoch_in_phase >= max(1, ramp_complete_epoch)
            is_after_ramp_best = (
                after_ramp_eligible and monitor_value < after_ramp_best_value
            )
            if is_after_ramp_best:
                after_ramp_best_value = monitor_value

            last_path = self.run_dir / "checkpoints" / f"{phase_name}_last.pt"
            self._save_checkpoint_if_main(
                last_path,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=self.global_epoch,
                phase=phase_name,
                metrics=metric_row,
            )
            self._record_checkpoint(
                phase_name,
                "last",
                last_path,
                metric_row,
                epoch_in_phase=epoch_in_phase,
            )
            if is_best_image:
                path = self.run_dir / "checkpoints" / f"{phase_name}_best_image.pt"
                self._save_checkpoint_if_main(
                    path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=self.global_epoch,
                    phase=phase_name,
                    metrics=metric_row,
                    include_training_state=False,
                )
                self._record_checkpoint(
                    phase_name,
                    "best_image",
                    path,
                    metric_row,
                    epoch_in_phase=epoch_in_phase,
                )
            if is_best_fft_safe:
                path = self.run_dir / "checkpoints" / f"{phase_name}_best_fft_safe.pt"
                self._save_checkpoint_if_main(
                    path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=self.global_epoch,
                    phase=phase_name,
                    metrics=metric_row,
                    include_training_state=False,
                )
                self._record_checkpoint(
                    phase_name,
                    "best_fft_safe",
                    path,
                    metric_row,
                    epoch_in_phase=epoch_in_phase,
                )
            if is_best_s_safe:
                path = self.run_dir / "checkpoints" / f"{phase_name}_best_s_safe.pt"
                self._save_checkpoint_if_main(
                    path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=self.global_epoch,
                    phase=phase_name,
                    metrics=metric_row,
                    include_training_state=False,
                )
                self._record_checkpoint(
                    phase_name,
                    "best_s_safe",
                    path,
                    metric_row,
                    epoch_in_phase=epoch_in_phase,
                )
            if is_best_phase_metric:
                path = self.run_dir / "checkpoints" / f"{phase_name}_best_phase_metric.pt"
                self._save_checkpoint_if_main(
                    path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=self.global_epoch,
                    phase=phase_name,
                    metrics=metric_row,
                    include_training_state=False,
                )
                self._record_checkpoint(
                    phase_name,
                    "best_phase_metric",
                    path,
                    metric_row,
                    epoch_in_phase=epoch_in_phase,
                )
            if is_after_ramp_best:
                path = self.run_dir / "checkpoints" / f"{phase_name}_after_ramp_best.pt"
                self._save_checkpoint_if_main(
                    path,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=self.global_epoch,
                    phase=phase_name,
                    metrics=metric_row,
                    include_training_state=False,
                )
                self._record_checkpoint(
                    phase_name,
                    "after_ramp_best",
                    path,
                    metric_row,
                    epoch_in_phase=epoch_in_phase,
                )
            if early_stop_active and early.should_stop:
                if self.distributed.is_main:
                    print(
                        f"[early-stop] phase={phase_name} epoch={epoch_in_phase} "
                        f"start_epoch={early_stop_start_epoch} patience={early.patience} "
                        "gate_used=False",
                        flush=True,
                    )
                break

        if self.distributed.is_main:
            phase_summary = self.checkpoint_summary["phases"][phase_name]
            phase_summary["epochs_completed"] = int(epoch_in_phase)
            phase_summary["stopped_early"] = bool(epoch_in_phase < epochs)
            self._write_checkpoint_summary()
        self._select_phase_transition(phase_name)

    @torch.no_grad()
    def validate_phase(
        self,
        phase_name: str,
        phase_config: dict[str, Any],
        terms: dict[str, bool],
        weights: LossWeights,
    ) -> dict[str, float]:
        dataset_name = str(phase_config.get("dataset", _default_dataset_name(phase_name)))
        _, val_dataset = self.datasets[dataset_name]
        val_loader = self._loader(val_dataset, train=False, phase_config=phase_config)
        self.model.eval()
        metric_names = (
            "loss",
            "model_MAE",
            "model_SSIM",
            "model_S_rel_abs",
            "model_S_rel_l2",
            "model_FFT_err",
            "model_FFT_objective",
            "model_FFT_hinge",
            "model_R2_profile_err",
            "model_inner_ring_err",
            "model_inner_fft_periodic",
            "model_inner_fft_periodic_peak",
            "model_inner_fft_periodic_spread",
            "model_inner_fft_periodic_leakage",
            "model_periodic_peak_err",
            "model_periodic_spread",
            "model_periodic_leakage",
            "model_periodic_loss",
            "model_nonradial_stain",
            "model_pre_radial_nonradial_stain",
            "baseline_MAE",
            "baseline_SSIM",
            "baseline_S_rel_abs",
            "baseline_S_rel_l2",
            "baseline_FFT_err",
        )
        totals = {name: 0.0 for name in metric_names}
        sample_count = 0
        saved_artifact = False
        total_batches = len(val_loader)
        validation_started = time.perf_counter()
        loss_cfg = self.config.get("loss", {})
        train_s_eps = float(loss_cfg.get("s", {}).get("train_eps", 1e-6))
        eval_s_eps = float(loss_cfg.get("s", {}).get("eval_eps", 1e-8))
        evaluation_cfg = self.config.get("evaluation", {})
        ssim_cfg = evaluation_cfg.get("ssim", {})
        legacy_cfg = evaluation_cfg.get("legacy_physics_diagnostics", {})
        compute_legacy_physics = bool(legacy_cfg.get("enabled", True)) or terms["S"] or terms["fft"]
        fft_hinge_config = self._fft_hinge_config(phase_config)
        expected_frames = int(self.config.get("model", {}).get("input_frames", 50))
        if self.distributed.is_main:
            print(
                f"[val] phase={phase_name} global_epoch={self.global_epoch} "
                f"steps={total_batches}",
                flush=True,
            )
        for validation_step, raw_batch in enumerate(val_loader, start=1):
            batch = self._move_batch(raw_batch)
            video = batch["video"]
            target = batch["target"].float()
            target_s = batch["target_s"].float()
            target_center = batch.get("target_center")
            if validation_step == 1:
                if video.shape[1] != expected_frames:
                    raise ValueError(
                        f"validation baseline expected {expected_frames} frames, got {video.shape[1]}"
                    )
                video_min, video_max = torch.aminmax(video)
                target_min, target_max = torch.aminmax(target)
                if float(video_min) < 0.0 or float(video_max) > 1.0:
                    raise ValueError("validation video is not normalized to [0,1]")
                if float(target_min) < 0.0 or float(target_max) > 1.0:
                    raise ValueError("validation target is not normalized to [0,1]")
            with self._autocast():
                prediction = self._predict(
                    batch,
                    return_aux=terms["pre_radial_nonradial_stain"],
                )
            if isinstance(prediction, dict):
                pred = prediction["pred"].float()
                pre_radial_pred = prediction["pre_radial"].float()
            else:
                pred = prediction.float()
                pre_radial_pred = None
            pred = pred.float()
            baseline = video.float().mean(dim=1)
            if pred.shape != target.shape or baseline.shape != target.shape:
                raise ValueError(
                    "model output, input-window mean baseline, and target must have "
                    f"identical shapes; got pred={tuple(pred.shape)}, "
                    f"baseline={tuple(baseline.shape)}, target={tuple(target.shape)}"
                )

            model_mae = (pred - target).abs().flatten(1).mean(dim=1)
            baseline_mae = (baseline - target).abs().flatten(1).mean(dim=1)
            model_ssim = gaussian_ssim_per_image(
                pred,
                target,
                window_size=int(ssim_cfg.get("window_size", 11)),
                data_range=float(ssim_cfg.get("data_range", 1.0)),
                sigma=float(ssim_cfg.get("sigma", 1.5)),
            )
            baseline_ssim = gaussian_ssim_per_image(
                baseline,
                target,
                window_size=int(ssim_cfg.get("window_size", 11)),
                data_range=float(ssim_cfg.get("data_range", 1.0)),
                sigma=float(ssim_cfg.get("sigma", 1.5)),
            )

            if compute_legacy_physics:
                # All three S paths use this exact MZCompositeLoss-owned estimator,
                # which is built from the current central.py + S_cal.py config.
                model_s = self.loss_fn.s_estimator(pred)
                baseline_s = self.loss_fn.s_estimator(baseline)
                model_s_delta = model_s - target_s
                baseline_s_delta = baseline_s - target_s
                model_s_rel_abs = model_s_delta.abs() / (target_s.abs() + eval_s_eps)
                baseline_s_rel_abs = baseline_s_delta.abs() / (target_s.abs() + eval_s_eps)
                model_s_rel_l2 = (model_s_delta / (target_s.abs() + train_s_eps)).square()
                baseline_s_rel_l2 = (baseline_s_delta / (target_s.abs() + train_s_eps)).square()

                target_fft = batch.get("target_fft")
                model_fft = r2fft_l1_per_sample(
                    pred,
                    target,
                    target_s=target_s,
                    extractor=self.loss_fn.r2fft,
                    target_features=target_fft,
                    center=target_center,
                )
                baseline_fft = r2fft_l1_per_sample(
                    baseline,
                    target,
                    target_s=target_s,
                    extractor=self.loss_fn.r2fft,
                    target_features=target_fft,
                    center=target_center,
                )
                if terms["fft"] and bool(fft_hinge_config.get("enabled", False)):
                    fft_objective, fft_hinge = baseline_relative_fft_objective(
                        model_fft,
                        baseline_fft,
                        tau=float(fft_hinge_config.get("tau", 1.10)),
                        lambda_hinge=float(fft_hinge_config.get("lambda_hinge", 1.0)),
                        eps=float(fft_hinge_config.get("eps", 1e-8)),
                    )
                else:
                    fft_objective = model_fft
                    fft_hinge = torch.zeros_like(model_fft)
            else:
                model_s_rel_abs = torch.zeros_like(model_mae)
                baseline_s_rel_abs = torch.zeros_like(model_mae)
                model_s_rel_l2 = torch.zeros_like(model_mae)
                baseline_s_rel_l2 = torch.zeros_like(model_mae)
                model_fft = torch.zeros_like(model_mae)
                baseline_fft = torch.zeros_like(model_mae)
                fft_objective = torch.zeros_like(model_mae)
                fft_hinge = torch.zeros_like(model_mae)
            r2_profile = torch.zeros_like(model_mae)
            periodic_peak = torch.zeros_like(model_mae)
            periodic_spread = torch.zeros_like(model_mae)
            periodic_leakage = torch.zeros_like(model_mae)
            inner_ring = torch.zeros_like(model_mae)
            inner_fft_periodic = torch.zeros_like(model_mae)
            inner_fft_periodic_peak = torch.zeros_like(model_mae)
            inner_fft_periodic_spread = torch.zeros_like(model_mae)
            inner_fft_periodic_leakage = torch.zeros_like(model_mae)
            nonradial_stain = torch.zeros_like(model_mae)
            pre_radial_nonradial_stain = torch.zeros_like(model_mae)
            periodic_loss = torch.zeros_like(model_mae)
            if terms["r2_profile"]:
                r2_profile = self.loss_fn.r2_profile(pred, target, center=target_center)
            if terms["inner_ring"]:
                inner_ring = self.loss_fn.inner_ring(
                    pred,
                    target,
                    target_s=target_s,
                    center=target_center,
                )
            if terms["inner_fft_periodic"]:
                inner_fft_terms = self.loss_fn.inner_fft_periodic(
                    pred,
                    target_s=target_s,
                    center=target_center,
                )
                inner_fft_periodic = inner_fft_terms["loss"]
                inner_fft_periodic_peak = inner_fft_terms["peak"]
                inner_fft_periodic_spread = inner_fft_terms["spread"]
                inner_fft_periodic_leakage = inner_fft_terms["leakage"]
            if terms["nonradial_stain"]:
                nonradial_stain = self.loss_fn.nonradial_stain(
                    pred,
                    target,
                    center=target_center,
                )
            if terms["pre_radial_nonradial_stain"]:
                if pre_radial_pred is None:
                    raise ValueError(
                        "pre_radial_pred is required when pre_radial_nonradial_stain is enabled"
                    )
                pre_radial_nonradial_stain = self.loss_fn.nonradial_stain(
                    pre_radial_pred,
                    target,
                    center=target_center,
                )
            if terms["periodic"]:
                periodic_terms = self.loss_fn.r2_periodic(
                    pred,
                    target_s=target_s,
                    center=target_center,
                )
                periodic_peak = periodic_terms["peak"]
                periodic_spread = periodic_terms["spread"]
                periodic_leakage = periodic_terms["leakage"]
                periodic_loss = (
                    weights.periodic_peak * periodic_peak
                    + weights.periodic_spread * periodic_spread
                    + weights.periodic_leakage * periodic_leakage
                )

            loss_per_sample = weights.alpha * model_mae
            if terms["S"]:
                loss_per_sample = loss_per_sample + weights.beta * model_s_rel_l2
            if terms["fft"]:
                loss_per_sample = loss_per_sample + weights.gamma * fft_objective
            if terms["r2_profile"]:
                loss_per_sample = loss_per_sample + weights.r2_profile * r2_profile
            if terms["inner_ring"]:
                loss_per_sample = loss_per_sample + weights.inner_ring * inner_ring
            if terms["inner_fft_periodic"]:
                loss_per_sample = loss_per_sample + weights.inner_fft_periodic * inner_fft_periodic
            if terms["nonradial_stain"]:
                loss_per_sample = loss_per_sample + weights.nonradial_stain * nonradial_stain
            if terms["pre_radial_nonradial_stain"]:
                loss_per_sample = (
                    loss_per_sample
                    + weights.pre_radial_nonradial_stain * pre_radial_nonradial_stain
                )
            if terms["periodic"]:
                loss_per_sample = loss_per_sample + periodic_loss

            batch_values = {
                "loss": loss_per_sample,
                "model_MAE": model_mae,
                "model_SSIM": model_ssim,
                "model_S_rel_abs": model_s_rel_abs,
                "model_S_rel_l2": model_s_rel_l2,
                "model_FFT_err": model_fft,
                "model_FFT_objective": fft_objective,
                "model_FFT_hinge": fft_hinge,
                "model_R2_profile_err": r2_profile,
                "model_inner_ring_err": inner_ring,
                "model_inner_fft_periodic": inner_fft_periodic,
                "model_inner_fft_periodic_peak": inner_fft_periodic_peak,
                "model_inner_fft_periodic_spread": inner_fft_periodic_spread,
                "model_inner_fft_periodic_leakage": inner_fft_periodic_leakage,
                "model_periodic_peak_err": periodic_peak,
                "model_periodic_spread": periodic_spread,
                "model_periodic_leakage": periodic_leakage,
                "model_periodic_loss": periodic_loss,
                "model_nonradial_stain": nonradial_stain,
                "model_pre_radial_nonradial_stain": pre_radial_nonradial_stain,
                "baseline_MAE": baseline_mae,
                "baseline_SSIM": baseline_ssim,
                "baseline_S_rel_abs": baseline_s_rel_abs,
                "baseline_S_rel_l2": baseline_s_rel_l2,
                "baseline_FFT_err": baseline_fft,
            }
            for key, value in batch_values.items():
                totals[key] += float(value.sum().item())
            sample_count += int(target.shape[0])
            step_values = {key: float(value.mean().item()) for key, value in batch_values.items()}
            if self.distributed.is_main:
                elapsed = time.perf_counter() - validation_started
                seconds_per_step = elapsed / validation_step
                eta = seconds_per_step * (total_batches - validation_step)
                print(
                    f"[val] {_progress_bar(validation_step, total_batches)} "
                    f"step={validation_step}/{total_batches} "
                    f"({validation_step / max(total_batches, 1):.1%}) "
                    f"phase={phase_name} global_epoch={self.global_epoch} "
                    f"loss={step_values['loss']:.6f} "
                    f"MAE={step_values['model_MAE']:.6f} "
                    f"S_abs={step_values['model_S_rel_abs']:.6f} "
                    f"S_l2={step_values['model_S_rel_l2']:.6f} "
                    f"FFT={step_values['model_FFT_err']:.6f} "
                    f"r2={step_values['model_R2_profile_err']:.6f} "
                    f"inner={step_values['model_inner_ring_err']:.6f} "
                    f"inner_fft={step_values['model_inner_fft_periodic']:.6f} "
                    f"stain={step_values['model_nonradial_stain']:.6f} "
                    f"pre_stain={step_values['model_pre_radial_nonradial_stain']:.6f} "
                    f"periodic={step_values['model_periodic_loss']:.6f} "
                    f"avg_step={seconds_per_step:.2f}s "
                    f"val_eta={_format_duration(eta)}",
                    flush=True,
                )
            if not saved_artifact and self.distributed.is_main:
                self._save_validation_artifacts(batch, pred.detach(), phase_name, self.global_epoch)
                saved_artifact = True

        values = torch.tensor(
            [totals[name] for name in metric_names] + [float(sample_count)],
            device=self.device,
            dtype=torch.float64,
        )
        values = reduce_sum(values, self.distributed)
        total_samples = max(float(values[-1].item()), 1.0)
        averaged = {
            name: float(values[index].item() / total_samples)
            for index, name in enumerate(metric_names)
        }
        baseline_s_abs = max(averaged["baseline_S_rel_abs"], 1e-12)
        baseline_fft_err = max(averaged["baseline_FFT_err"], 1e-12)
        baseline_mae = max(averaged["baseline_MAE"], 1e-12)
        baseline_ssim = max(averaged["baseline_SSIM"], 1e-12)
        result = {
            "val_loss": averaged["loss"],
            "val_pixel": averaged["model_MAE"],
            # val_S remains the squared relative error used by training.
            "val_S": averaged["model_S_rel_l2"],
            "val_fft": averaged["model_FFT_err"],
            "val_fft_objective": averaged["model_FFT_objective"],
            "val_fft_hinge": averaged["model_FFT_hinge"],
            "val_r2_profile": averaged["model_R2_profile_err"],
            "val_inner_ring": averaged["model_inner_ring_err"],
            "val_inner_fft_periodic": averaged["model_inner_fft_periodic"],
            "val_inner_fft_periodic_peak": averaged["model_inner_fft_periodic_peak"],
            "val_inner_fft_periodic_spread": averaged["model_inner_fft_periodic_spread"],
            "val_inner_fft_periodic_leakage": averaged["model_inner_fft_periodic_leakage"],
            "val_periodic": averaged["model_periodic_loss"],
            "val_nonradial_stain": averaged["model_nonradial_stain"],
            "val_pre_radial_nonradial_stain": averaged[
                "model_pre_radial_nonradial_stain"
            ],
            "val_periodic_peak": averaged["model_periodic_peak_err"],
            "val_periodic_spread": averaged["model_periodic_spread"],
            "val_periodic_leakage": averaged["model_periodic_leakage"],
            **{key: value for key, value in averaged.items() if key != "loss"},
            "model_vs_baseline_S_ratio": averaged["model_S_rel_abs"] / baseline_s_abs,
            "model_vs_baseline_FFT_ratio": averaged["model_FFT_err"] / baseline_fft_err,
            "model_vs_baseline_MAE_ratio": averaged["model_MAE"] / baseline_mae,
            "model_vs_baseline_SSIM_ratio": averaged["model_SSIM"] / baseline_ssim,
            "baseline_frame_count": float(expected_frames),
            "validation_samples": total_samples,
        }
        self._cleanup_loader(val_loader)
        return result


def expand_phases(config: dict[str, Any], requested: list[str] | None = None) -> list[tuple[str, dict[str, Any]]]:
    phases = config.get("phases", {})
    if not isinstance(phases, dict):
        raise ValueError("config.phases must be a mapping")

    order = requested or config.get("phase_order") or list(phases.keys())
    expanded: list[tuple[str, dict[str, Any]]] = []
    for requested_name in order:
        phase_name = str(requested_name)
        base_name, _, requested_stage = phase_name.partition(":")
        if base_name not in phases:
            raise KeyError(f"Requested phase is not configured: {phase_name}")
        phase_config = dict(phases[base_name])
        stages = phase_config.get("stages")
        if isinstance(stages, list):
            for stage in stages:
                stage_name = str(stage.get("name")) if isinstance(stage, dict) else ""
                if requested_stage and stage_name != requested_stage:
                    continue
                stage_config = dict(phase_config)
                stage_config.pop("stages", None)
                if isinstance(stage, dict):
                    stage_config.update({key: value for key, value in stage.items() if key != "name"})
                    stage_config["epochs"] = int(stage.get("epochs", stage_config.get("epochs", 1)))
                expanded.append((f"{base_name}:{stage_name}", stage_config))
        else:
            if requested_stage:
                raise KeyError(f"Phase has no configured stages: {phase_name}")
            expanded.append((base_name, phase_config))
    return expanded
