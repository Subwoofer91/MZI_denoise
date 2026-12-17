"""Training loop for configured MZI denoising phases."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from mzdenoise.config import write_yaml
from mzdenoise.io.images import save_grayscale_tensor
from mzdenoise.training.checkpoints import save_checkpoint
from mzdenoise.training.distributed import DistributedContext, barrier, reduce_sum, unwrap_model
from mzdenoise.training.freezing import apply_phase_freeze
from mzdenoise.training.losses import LossWeights, MZCompositeLoss, ramp_value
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
        self.best_overall = float("inf")
        self.jsonl = JsonlLogger(self.run_dir / "logs" / "events.jsonl") if self.distributed.is_main else None
        self.csv_path = self.run_dir / "logs" / "metrics.csv"
        if self.distributed.is_main:
            self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._csv_header_written = False
        self.writer = self._build_tensorboard_writer()
        if self.distributed.is_main:
            write_yaml(config, self.run_dir / "config.yaml")
        barrier(self.distributed)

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

    def _loader(self, dataset: Any, *, train: bool) -> DataLoader:
        training_cfg = self.config.get("training", {})
        batch_cfg = training_cfg.get("batch_size", {})
        loader_cfg = training_cfg.get("dataloader", {})
        batch_size = int(batch_cfg.get("per_device", batch_cfg.get("initial", 1)))
        sampler = None
        shuffle = train
        if self.distributed.enabled:
            sampler = DistributedSampler(
                dataset,
                num_replicas=self.distributed.world_size,
                rank=self.distributed.rank,
                shuffle=train,
                drop_last=bool(loader_cfg.get("drop_last", False)) if train else False,
            )
            shuffle = False
        kwargs: dict[str, Any] = {}
        if int(loader_cfg.get("num_workers", 2)) > 0:
            kwargs["prefetch_factor"] = int(loader_cfg.get("prefetch_factor", 2))
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=int(loader_cfg.get("num_workers", 2)),
            pin_memory=bool(loader_cfg.get("pin_memory", True)),
            persistent_workers=bool(loader_cfg.get("persistent_workers", True))
            and int(loader_cfg.get("num_workers", 2)) > 0,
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
        lr_cfg = phase_config.get("lr", self.config.get("learning_rate", {}).get("pretrain", 1e-4))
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
                    lr_cfg.get("pretrained_layers", self.config["learning_rate"]["final"]),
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
        terms = phase_config.get("loss_terms")
        if isinstance(terms, dict):
            return {
                "pixel": bool(terms.get("pixel", True)),
                "S": bool(terms.get("S", False)),
                "fft": bool(terms.get("fft", False)),
            }
        return {"pixel": True, "S": True, "fft": True}

    def _weights(self, phase_config: dict[str, Any], epoch_index: int) -> LossWeights:
        loss_cfg = self.config.get("loss", {})
        beta_cfg = phase_config.get("beta", {})
        gamma_cfg = phase_config.get("gamma", {})
        beta = ramp_value(
            float(beta_cfg.get("start", 0.0)),
            float(beta_cfg.get("final", loss_cfg.get("beta_final", {}).get("default", 0.0))),
            int(beta_cfg.get("ramp_epochs", 0)),
            epoch_index,
        )
        gamma = ramp_value(
            float(gamma_cfg.get("start", 0.0)),
            float(gamma_cfg.get("final", loss_cfg.get("gamma_final", {}).get("default", 0.0))),
            int(gamma_cfg.get("ramp_epochs", 0)),
            epoch_index,
        )
        return LossWeights(alpha=float(loss_cfg.get("alpha", 1.0)), beta=beta, gamma=gamma)

    def _monitor_value(self, metrics: dict[str, float], phase_config: dict[str, Any]) -> float:
        monitor = phase_config.get("monitor", {"metric": "val_loss"})
        if "metric" in monitor:
            return float(metrics[str(monitor["metric"])])
        weighted = monitor.get("weighted", {})
        value = 0.0
        for key, weight in weighted.items():
            value += float(weight) * float(metrics[key])
        return value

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
        values = torch.tensor(
            [totals["loss"], totals["pixel"], totals["S"], totals["fft"], float(steps)],
            device=self.device,
            dtype=torch.float64,
        )
        values = reduce_sum(values, self.distributed)
        denom = max(float(values[-1].item()), 1.0)
        return {
            f"{prefix}_loss": float(values[0].item() / denom),
            f"{prefix}_pixel": float(values[1].item() / denom),
            f"{prefix}_S": float(values[2].item() / denom),
            f"{prefix}_fft": float(values[3].item() / denom),
        }

    def _save_checkpoint_if_main(
        self,
        path: Path,
        *,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        epoch: int,
        phase: str,
        metrics: dict[str, float],
    ) -> None:
        if self.distributed.is_main:
            save_checkpoint(
                path,
                model=self.base_model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                phase=phase,
                metrics=metrics,
                config=self.config,
            )
        barrier(self.distributed)

    def train_phase(self, phase_name: str, phase_config: dict[str, Any]) -> None:
        dataset_name = str(phase_config.get("dataset", "real" if phase_name.startswith("R") else "synthetic"))
        if dataset_name not in self.datasets:
            raise FileNotFoundError(f"Missing {dataset_name} dataset for phase {phase_name}")
        train_dataset, _ = self.datasets[dataset_name]
        train_loader = self._loader(train_dataset, train=True)

        apply_phase_freeze(self.base_model, phase_name)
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
            min_delta_relative=float(early_cfg.get("min_delta_relative", 0.01)),
        )

        epochs = int(phase_config.get("epochs", 1))
        terms = self._loss_terms(phase_config)
        accum_steps = self._accum_steps()

        for epoch_index in range(epochs):
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(self.global_epoch)
            self.global_epoch += 1
            weights = self._weights(phase_config, epoch_index)
            self.model.train()
            optimizer.zero_grad(set_to_none=True)
            totals = {"loss": 0.0, "pixel": 0.0, "S": 0.0, "fft": 0.0}
            steps = 0
            for step, raw_batch in enumerate(train_loader, start=1):
                batch = self._move_batch(raw_batch)
                with self._autocast():
                    pred = self.model(batch["video"])
                    loss_dict = self.loss_fn(
                        pred,
                        batch["target"],
                        target_s=batch["target_s"],
                        weights=weights,
                        use_s=terms["S"],
                        use_fft=terms["fft"],
                        target_fft=batch.get("target_fft"),
                    )
                    loss = loss_dict["loss"] / accum_steps
                scaler.scale(loss).backward()
                if step % accum_steps == 0:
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
                for key in totals:
                    totals[key] += float(loss_dict[key].detach().cpu())
                steps += 1

            train_metrics = self._reduce_average(totals, steps, "train")
            val_metrics = self.validate_phase(phase_name, phase_config, terms, weights)
            metric_row = {
                "epoch": self.global_epoch,
                "phase": phase_name,
                "rank_world_size": self.distributed.world_size,
                "accum_steps": accum_steps,
                "beta": weights.beta,
                "gamma": weights.gamma,
                **train_metrics,
                **val_metrics,
            }
            monitor_value = self._monitor_value(val_metrics, phase_config)
            metric_row["val_metric"] = monitor_value
            self._write_metrics(metric_row)

            is_phase_best = early.update(monitor_value)
            if scheduler is not None:
                scheduler.step(monitor_value)
            self._save_checkpoint_if_main(
                self.run_dir / "checkpoints" / f"{phase_name}_last.pt",
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=self.global_epoch,
                phase=phase_name,
                metrics=metric_row,
            )
            if is_phase_best:
                self._save_checkpoint_if_main(
                    self.run_dir / "checkpoints" / f"{phase_name}_best.pt",
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=self.global_epoch,
                    phase=phase_name,
                    metrics=metric_row,
                )
            if monitor_value < self.best_overall:
                self.best_overall = monitor_value
                self._save_checkpoint_if_main(
                    self.run_dir / "checkpoints" / "best_overall.pt",
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    epoch=self.global_epoch,
                    phase=phase_name,
                    metrics=metric_row,
                )
            if early.should_stop:
                break

    @torch.no_grad()
    def validate_phase(
        self,
        phase_name: str,
        phase_config: dict[str, Any],
        terms: dict[str, bool],
        weights: LossWeights,
    ) -> dict[str, float]:
        dataset_name = str(phase_config.get("dataset", "real" if phase_name.startswith("R") else "synthetic"))
        _, val_dataset = self.datasets[dataset_name]
        val_loader = self._loader(val_dataset, train=False)
        self.model.eval()
        totals = {"loss": 0.0, "pixel": 0.0, "S": 0.0, "fft": 0.0}
        steps = 0
        saved_artifact = False
        for raw_batch in val_loader:
            batch = self._move_batch(raw_batch)
            with self._autocast():
                pred = self.model(batch["video"])
                loss_dict = self.loss_fn(
                    pred,
                    batch["target"],
                    target_s=batch["target_s"],
                    weights=weights,
                    use_s=terms["S"],
                    use_fft=terms["fft"],
                    target_fft=batch.get("target_fft"),
                )
            for key in totals:
                totals[key] += float(loss_dict[key].detach().cpu())
            steps += 1
            if not saved_artifact and self.distributed.is_main:
                self._save_validation_artifacts(batch, pred.detach(), phase_name, self.global_epoch)
                saved_artifact = True
        return self._reduce_average(totals, steps, "val")


def expand_phases(config: dict[str, Any], requested: list[str] | None = None) -> list[tuple[str, dict[str, Any]]]:
    phases = config.get("phases", {})
    order = ["phase_A", "phase_B", "phase_C", "R1", "R2", "R3", "R4"]
    expanded: list[tuple[str, dict[str, Any]]] = []
    requested_set = set(requested or [])
    for phase_name in order:
        if requested_set and phase_name not in requested_set:
            continue
        if phase_name not in phases:
            continue
        phase_config = dict(phases[phase_name])
        if phase_name == "R3":
            for stage in phase_config.get("stages", []):
                stage_config = dict(phase_config)
                stage_config.pop("stages", None)
                stage_config["epochs"] = int(stage["epochs"])
                expanded.append((f"R3:{stage['name']}", stage_config))
        else:
            expanded.append((phase_name, phase_config))
    return expanded
