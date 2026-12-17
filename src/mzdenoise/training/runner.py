"""Single-device training and validation for the particle-solution curriculum."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from mzdenoise.config import write_yaml
from mzdenoise.datasets.samplers import build_noise_group_sampler
from mzdenoise.evaluation.metrics import gaussian_ssim_per_image, relative_s_error
from mzdenoise.io.images import save_grayscale_tensor
from mzdenoise.physics.r2fft import r2fft_l1_per_sample

from .checkpoints import load_checkpoint, save_checkpoint
from .losses import MZCompositeLoss
from .schedule import (
    EarlyStopper,
    build_scheduler,
    expand_phases,
    monitor_value,
    ramp_complete,
    weight_columns,
    weights_for_epoch,
)


class Trainer:
    """Use one optimizer per phase and transfer the best post-ramp model weights."""

    def __init__(self, config: dict, model, datasets, run_dir: Path, device: torch.device):
        self.config, self.device = config, device
        self.model = model.to(device)
        self.train, self.val = datasets
        self.run_dir = run_dir
        self.loss_fn = MZCompositeLoss(config).to(device)
        self.epoch = 0
        self.summary = {}
        self.training = config["training"]
        if self.training["batch_size"] != 1 or config["optimizer"]["type"] != "AdamW":
            raise ValueError("The reference run uses AdamW with one window per update")
        if self.training["amp"]["precision"] != "bf16" or config["loss"]["pixel"] != "L1":
            raise ValueError("Expected BF16 AMP and pixel L1")
        self.amp = self.training["amp"]["enabled"] and device.type == "cuda"
        if self.amp and not torch.cuda.is_bf16_supported():
            raise RuntimeError("The training profile requires CUDA BF16 support or AMP disabled")
        if not len(self.train) or not len(self.val):
            raise ValueError("The manifest must include both train and val rows")
        (run_dir / "logs").mkdir(parents=True, exist_ok=True)
        write_yaml(config, run_dir / "config.yaml")

    def _loader(self, train: bool, phase: dict, index: int) -> DataLoader:
        dataset = self.train if train else self.val
        sampler = None
        if train:
            sampler = build_noise_group_sampler(
                dataset.rows,
                phase,
                self.config["seed"]["dataloader"],
                index,
            )
        settings = dict(self.training["dataloader"])
        if not settings["num_workers"]:
            settings.pop("prefetch_factor", None)
            settings["persistent_workers"] = False
        settings["pin_memory"] = settings["pin_memory"] and self.device.type == "cuda"
        return DataLoader(dataset, batch_size=1, sampler=sampler, **settings)

    def _batch(self, raw):
        return tuple(
            raw[key].to(self.device, non_blocking=True)
            for key in ("video", "target", "target_s", "target_center")
        )

    def _train_epoch(self, phase, index, weights, optimizer):
        self.model.train()
        totals = defaultdict(float)
        loader = self._loader(True, phase, index)
        clip = self.training["gradient_clip"]
        draws = []
        for step, batch in enumerate(loader, 1):
            video, target, slope, center = self._batch(batch)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                pred = self.model(video)
                losses = self.loss_fn(
                    pred,
                    target,
                    target_s=slope,
                    target_center=center,
                    weights=weights,
                )
            loss = losses["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {self.epoch}, step {step}")
            loss.backward()
            if clip["enabled"]:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    clip["max_norm"],
                    error_if_nonfinite=True,
                )
            optimizer.step()
            draws.extend(batch["sample_id"])
            for key, value in losses.items():
                totals[key] += float(value.detach())
            if step == 1 or step % 25 == 0 or step == len(loader):
                print(f"  train {step}/{len(loader)} loss={float(loss.detach()):.6f}", flush=True)
        path = self.run_dir / "logs/sample_order.txt"
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.writelines(sid + "\n" for sid in draws)
        return {"train_" + key: value / len(loader) for key, value in totals.items()}

    @torch.no_grad()
    def _validate(self, phase, index, weights):
        self.model.eval()
        totals = defaultdict(float)
        loader = self._loader(False, phase, index)
        for step, batch in enumerate(loader, 1):
            video, target, slope, center = self._batch(batch)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                pred = self.model(video)
            # The original validation loop computes the objectives in float32.
            pred = pred.float()
            base = video.mean(dim=1)
            losses = self.loss_fn(
                pred, target, target_s=slope, target_center=center, weights=weights
            )
            for key, value in losses.items():
                totals["val_" + key] += float(value)
            totals["model_MAE"] += float(losses["pixel"])
            totals["baseline_MAE"] += float((base - target).abs().mean())
            for key, image in (("model", pred), ("baseline", base)):
                totals[key + "_SSIM"] += float(gaussian_ssim_per_image(image, target).mean())
                if weights.gamma:
                    estimate = self.loss_fn.s_estimator(image)
                    totals[key + "_S_rel_abs"] += float(
                        relative_s_error(estimate, slope, eps=self.loss_fn.s_eval_eps)
                    )
            if weights.gamma:
                totals["model_FFT_err"] += float(losses["fft"])
                totals["baseline_FFT_err"] += float(
                    r2fft_l1_per_sample(
                        base,
                        target,
                        target_s=slope,
                        extractor=self.loss_fn.r2fft,
                        center=center,
                    ).mean()
                )
            if step == 1:
                folder = self.run_dir / "artifacts" / f"epoch_{self.epoch:04d}"
                for name, image in (
                    ("pred", pred),
                    ("baseline", base),
                    ("error", (pred - target).abs()),
                ):
                    save_grayscale_tensor(image, folder / f"{name}.png")
        metrics = {k: v / len(loader) for k, v in totals.items()}
        metrics["val_fft_objective"] = metrics["val_fft"]
        # A through C never evaluated S and target-band FFT. CSV blanks mean unmeasured.
        for name in ("model_S_rel_abs", "baseline_S_rel_abs", "model_FFT_err", "baseline_FFT_err"):
            metrics.setdefault(name, None)
        metrics["validation_samples"] = len(self.val)
        if any(not math.isfinite(v) for v in metrics.values() if v is not None):
            raise FloatingPointError(f"Non-finite validation metric at epoch {self.epoch}")
        return metrics

    def _log(self, row: dict):
        path = self.run_dir / "logs/metrics.csv"
        if path.exists():
            with path.open(encoding="utf-8", newline="") as fh:
                columns = next(csv.reader(fh))
        else:
            columns = list(row)
        with path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns, lineterminator="\n")
            if fh.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        with (self.run_dir / "logs/events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, allow_nan=False) + "\n")

    def train_phase(self, name: str, phase: dict):
        opt = self.config["optimizer"]
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=phase["lr"],
            betas=tuple(opt["betas"]),
            eps=opt["eps"],
            weight_decay=opt["weight_decay"],
        )
        scheduler = build_scheduler(self.config, name, optimizer)
        stopper = EarlyStopper(phase)
        after_ramp = ramp_complete(phase)
        best = {
            "best_image": (math.inf, math.inf),
            "best_phase_metric": math.inf,
            "after_ramp_best": math.inf,
        }
        records = {}
        folder = self.run_dir / "checkpoints"
        for index in range(phase["epochs"]):
            self.epoch += 1
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[{name}] {index + 1}/{phase['epochs']} epoch={self.epoch} lr={lr:.3g}", flush=True
            )
            weights = weights_for_epoch(self.config, phase, index)
            training = self._train_epoch(phase, index, weights, optimizer)
            val = self._validate(phase, index, weights)
            score = monitor_value(val, phase)
            row = dict(
                epoch=self.epoch,
                phase=name,
                lr=lr,
                **weight_columns(weights),
                **training,
                **val,
                val_metric=score,
            )
            self._log(row)
            if scheduler is not None:
                scheduler.step(score)
            ranks = {
                "best_image": (val["model_MAE"], -val["model_SSIM"]),
                "best_phase_metric": score,
            }
            if index + 1 >= after_ramp:
                ranks["after_ramp_best"] = score
            improved = [key for key, rank in ranks.items() if rank < best[key]]
            for key in improved:
                best[key] = ranks[key]
            for category in ["last", *improved]:
                path = folder / f"{name}_{category}.pt"
                save_checkpoint(
                    path,
                    model=self.model,
                    config=self.config,
                    metrics=row,
                    phase=name,
                    epoch=self.epoch,
                    optimizer=optimizer if category == "last" else None,
                    scheduler=scheduler if category == "last" else None,
                    scaler=None,
                )
                records[category] = {
                    "epoch": self.epoch,
                    "filename": path.name,
                    "val_metric": score,
                }
            print(
                f"  val MAE={val['model_MAE']:.6f} SSIM={val['model_SSIM']:.6f} score={score:.6f}",
                flush=True,
            )
            if stopper.update(index + 1, score):
                break
        selection = records.get("after_ramp_best", records["last"])
        load_checkpoint(folder / selection["filename"], model=self.model)
        self.summary[name] = dict(records, transition=selection)
        (self.run_dir / "logs/checkpoint_summary.json").write_text(
            json.dumps(self.summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"  selected epoch {selection['epoch']} -> {selection['filename']}", flush=True)

    def fit(self):
        for name, phase in expand_phases(self.config):
            self.train_phase(name, phase)
