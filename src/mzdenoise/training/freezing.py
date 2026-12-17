"""Phase-specific parameter freezing."""

from __future__ import annotations

from typing import Any

from torch import nn


def _set(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = trainable


def set_all_trainable(model: nn.Module, trainable: bool = True) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = trainable


def apply_phase_freeze(
    model: nn.Module,
    phase_name: str,
    phase_config: dict[str, Any] | None = None,
) -> None:
    """Apply the configured trainability policy for a training phase."""

    phase_config = phase_config or {}
    policy = str(phase_config.get("trainable", "")).lower()
    if policy in {"all", "full", "true"}:
        set_all_trainable(model, True)
        return

    set_all_trainable(model, True)
    freeze = phase_config.get("freeze")
    if isinstance(freeze, dict):
        if freeze.get("encoder", False):
            _set(model.encoder, False)
        if freeze.get("temporal", False):
            _set(model.temporal_F2, False)
            _set(model.temporal_F3, False)
            _set(model.temporal_F4, False)
            _set(model.temporal_F5, False)
        if freeze.get("decoder", False):
            _set(model.up54, False)
            _set(model.up43, False)
            _set(model.up32, False)
            _set(model.up21, False)
            _set(model.output, False)
        return

    # Backward-compatible policies for the original pretrain + fine-tune plan.
    if phase_name == "R1":
        _set(model.encoder, False)
        _set(model.temporal_F2, False)
        _set(model.temporal_F3, False)
        _set(model.temporal_F4, False)
        _set(model.temporal_F5, False)
    elif phase_name == "R2":
        _set(model.encoder, False)
    elif phase_name.startswith("R3"):
        _set(model.encoder, False)
        stage = phase_name.split(":", 1)[1] if ":" in phase_name else ""
        if stage == "F1":
            _set(model.encoder.F1, True)
        elif stage == "F2_F3":
            _set(model.encoder.F2, True)
            _set(model.encoder.F3, True)
        elif stage == "F4_F5":
            _set(model.encoder.F4, True)
            _set(model.encoder.F5, True)
    elif phase_name == "R4":
        set_all_trainable(model, True)
