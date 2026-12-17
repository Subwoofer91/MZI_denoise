"""Configuration loading helpers for MZI denoising runs."""

from __future__ import annotations

import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

Config = dict[str, Any]


PROJECT = Path(__file__).resolve().parents[2]
TRAIN_CONFIG = PROJECT / "configs/train_particle_solution_4060.yaml"
DATA_CONFIG = PROJECT / "configs/data_particle_solution.yaml"
REFERENCE = PROJECT / "reference"
WEIGHTS = REFERENCE / "particle_D_hard_polish_after_ramp_best.pt"


def _portable_root(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT / path


def deep_update(base: Config, updates: Config) -> Config:
    """Recursively merge ``updates`` into ``base`` and return a new dict."""

    merged = deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def read_yaml(path: str | Path) -> Config:
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return data


def load_config(path: str | Path) -> Config:
    """Load a YAML config with optional sibling defaults.

    A config may contain:

    ``defaults: ["paths.yaml", "physics.yaml"]``

    Defaults are loaded from the same directory and merged before the current
    file, so explicit values in the requested file win.
    """

    path = Path(path).resolve()
    data = read_yaml(path)
    defaults = data.pop("defaults", [])
    if defaults is None:
        defaults = []
    if not isinstance(defaults, list):
        raise ValueError(f"defaults must be a list in {path}")

    merged: Config = {}
    for item in defaults:
        if not isinstance(item, str):
            raise ValueError(f"default entries must be strings in {path}")
        default_path = (path.parent / item).resolve()
        merged = deep_update(merged, load_config(default_path))
    return deep_update(merged, data)


def write_yaml(data: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)


def resolve_configured_root(config: Config, key: str) -> Path:
    """Resolve a root path from config, allowing an environment override."""

    paths = config.get("paths", {})
    if not isinstance(paths, dict):
        raise ValueError("config.paths must be a mapping")
    env_name = paths.get(f"{key}_env")
    if env_name:
        env_value = os.environ.get(str(env_name))
        if env_value:
            return Path(env_value).expanduser().resolve()
    value = paths.get(key)
    if value is None:
        raise KeyError(f"config.paths.{key} is required")
    return _portable_root(str(value)).resolve()


def resolve_datasets_root(config: Config) -> Path:
    return resolve_configured_root(config, "datasets_root")


def resolve_runs_root(config: Config) -> Path:
    return resolve_configured_root(config, "runs_root")


def resolve_model_root(config: Config, *, fallback: str | Path | None = None) -> Path:
    paths = config.get("paths", {})
    if isinstance(paths, dict):
        env_name = paths.get("model_root_env")
        if env_name:
            env_value = os.environ.get(str(env_name))
            if env_value:
                return Path(env_value).expanduser().resolve()
        value = paths.get("model_root")
    else:
        value = None
    if value:
        return _portable_root(str(value)).resolve()
    if fallback is not None:
        return Path(fallback).expanduser().resolve()
    return Path.cwd().resolve()


def relative_to_root(path: str | Path, root: str | Path) -> str:
    """Return a portable slash-separated path relative to ``root`` when possible."""

    path = Path(path).resolve()
    root = Path(root).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_data_path(path: str | Path, datasets_root: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return Path(datasets_root) / path
