"""The four phase-local schedules, selection criteria and learning-rate policy."""

from __future__ import annotations

from dataclasses import asdict, fields

from torch.optim.lr_scheduler import ReduceLROnPlateau

from .losses import LossWeights, ramp_value

RAMP_NAMES = tuple(f.name for f in fields(LossWeights) if f.name != "alpha")


def expand_phases(config: dict, requested=None) -> list[tuple[str, dict]]:
    order = requested or config["phase_order"]
    if not order or len(set(order)) != len(order):
        raise ValueError("Expected a nonempty list of distinct phases")
    phases = []
    for name in order:
        if name not in config["phases"]:
            raise ValueError(f"Unknown phase {name!r}")
        phase = config["phases"][name]
        if phase["dataset"] != "particle_solution" or phase["trainable"] != "all":
            raise ValueError("All phases train the entire particle-solution model")
        ramp = ramp_complete(phase)
        if not 1 <= phase["early_stop"]["min_epochs"] <= phase["epochs"]:
            raise ValueError(f"Invalid minimum epoch count for {name}")
        if ramp > phase["early_stop"]["min_epochs"]:
            raise ValueError(f"Early stopping would precede the end of the ramp in {name}")
        phases.append((name, phase))
    return phases


def ramp_complete(phase: dict) -> int:
    return max(1, *(int(phase.get(name, {}).get("ramp_epochs", 0)) for name in RAMP_NAMES))


def weights_for_epoch(config: dict, phase: dict, index: int) -> LossWeights:
    """index is zero-based within the phase. Missing terms are disabled."""
    values = {}
    for name in RAMP_NAMES:
        if name in phase:
            spec = phase[name]
            values[name] = ramp_value(spec["start"], spec["final"], spec["ramp_epochs"], index)
    return LossWeights(alpha=config["loss"]["alpha"], **values)


def weight_columns(weights: LossWeights) -> dict[str, float]:
    return {
        name if name in ("alpha", "gamma") else name + "_weight": value
        for name, value in asdict(weights).items()
    }


def monitor_value(metrics: dict, phase: dict) -> float:
    monitor = phase["monitor"]
    if "metric" in monitor:
        return float(metrics[monitor["metric"]])
    return sum(weight * float(metrics[key]) for key, weight in monitor["weighted"].items())


def build_scheduler(config, phase_name, optimizer):
    spec = config["scheduler"]
    if not spec["enabled"] or spec["stage"] != phase_name:
        return None
    if spec["type"] != "ReduceLROnPlateau" or spec["monitor"] != "val_metric":
        raise ValueError("Expected ReduceLROnPlateau on the phase validation metric")
    return ReduceLROnPlateau(
        optimizer,
        mode=spec["mode"],
        factor=spec["factor"],
        patience=spec["patience"],
        threshold=spec["threshold"],
        min_lr=spec["min_lr"],
    )


class EarlyStopper:
    """Start the patience counter after the configured observation interval."""

    def __init__(self, phase: dict) -> None:
        self.spec = phase["early_stop"]
        self.begin = max(
            self.spec["min_epochs"],
            ramp_complete(phase) + self.spec["post_ramp_observation_epochs"],
        )
        self.best = float("inf")
        self.bad_epochs = 0

    def update(self, epoch_in_phase: int, value: float) -> bool:
        if not self.spec["enabled"] or epoch_in_phase < self.begin:
            return False
        if value < self.best * (1.0 - self.spec["min_delta_relative"]):
            self.best = value
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.spec["patience"]
