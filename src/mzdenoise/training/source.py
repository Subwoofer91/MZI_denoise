"""Source provenance helpers for run directories."""

from __future__ import annotations

import subprocess
from pathlib import Path


def _git(args: list[str], *, cwd: Path) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return result.stdout


def write_source_snapshot(run_dir: str | Path, *, model_root: str | Path, enabled: bool = True) -> None:
    if not enabled:
        return
    run_dir = Path(run_dir)
    model_root = Path(model_root)
    source_dir = run_dir / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    (source_dir / "git_commit.txt").write_text(_git(["rev-parse", "HEAD"], cwd=model_root), encoding="utf-8")
    (source_dir / "git_status.txt").write_text(_git(["status", "--short"], cwd=model_root), encoding="utf-8")
    (source_dir / "git_diff.patch").write_text(_git(["diff", "--"], cwd=model_root), encoding="utf-8")
