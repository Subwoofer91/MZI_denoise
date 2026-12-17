"""Run directory management."""

from __future__ import annotations

from pathlib import Path


def next_run_dir(runs_root: str | Path, *, pattern: str = "run_{index:04d}") -> Path:
    root = Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    for index in range(1, 10000):
        candidate = root / pattern.format(index=index)
        try:
            candidate.mkdir(parents=True)
        except FileExistsError:
            continue
        return candidate
    raise RuntimeError(f"Could not allocate run directory under {root}")
