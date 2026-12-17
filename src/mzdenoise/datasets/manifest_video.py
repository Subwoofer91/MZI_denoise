"""Manifest-backed video-to-ideal-target dataset."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from mzdenoise.config import resolve_data_path
from mzdenoise.data.particle_solution_manifest import (
    noise_group_for_video_id,
    target_state_for_video_id,
)
from mzdenoise.io.images import load_grayscale_image
from mzdenoise.io.video import read_video_window


def validate_rows(rows: list[dict[str, str]]) -> None:
    """Check custom CSVs before split filtering so cross-split overlap cannot be hidden."""
    seen = set()
    windows = defaultdict(list)
    targets = {}
    video_paths = {}
    video_ids = {}
    for row in rows:
        sid = row["sample_id"]
        if not sid or sid in seen or row["split"] not in {"train", "val", "test"}:
            raise ValueError(f"Invalid sample ID or split: {sid!r}")
        seen.add(sid)
        video_id = int(row["video_state_id"])
        state = target_state_for_video_id(video_id)
        if (
            video_id not in range(1, 23)
            or int(row["target_state_id"]) != state
            or row["noise_group"] != noise_group_for_video_id(video_id)
            or row["has_crystal"].lower() != str(state == 2).lower()
            or row["setup_id"] != "setup_01"
        ):
            raise ValueError(f"Invalid single-path target or noise group for {sid}")
        start, length = int(row["frame_window_start"]), int(row["frame_window_length"])
        if start < 1 or length != 10 or start + length - 1 > int(row["frame_count"]):
            raise ValueError(f"Invalid ten-frame window for {sid}")
        path = Path(row["video_path"])
        if (
            video_paths.setdefault(video_id, path) != path
            or video_ids.setdefault(path, video_id) != video_id
        ):
            raise ValueError(f"Inconsistent video ID or path for {sid}")
        windows[path].append((start, start + length))
        values = tuple(float(row[k]) for k in ("target_s", "target_center_x", "target_center_y"))
        if (
            not all(math.isfinite(v) for v in values)
            or values[0] <= 0
            or not 0 <= values[1] < int(row["target_width"])
            or not 0 <= values[2] < int(row["target_height"])
        ):
            raise ValueError(f"Invalid target parameters for {sid}")
        identity = (row["target_image_path"], *values)
        if targets.setdefault(state, identity) != identity:
            raise ValueError(f"Inconsistent target for state {state}")
    for video, intervals in windows.items():
        intervals.sort()
        if any(right[0] < left[1] for left, right in pairwise(intervals)):
            raise ValueError(f"Overlapping windows for {video}")
    if len(targets) == 2 and targets[1][0] == targets[2][0]:
        raise ValueError("Expected distinct crystal and no-crystal target images")


class ManifestVideoDataset(Dataset[dict[str, Any]]):
    """Read MZI samples from a CSV manifest.

    The manifest stores paths relative to ``datasets_root`` by default. Each
    item returns:

    - ``video``: ``(T, 1, H, W)`` float32 in ``[0, 1]``
    - ``target``: ``(1, H, W)`` float32 in ``[0, 1]``
    - ``target_s``: scalar float32 tensor
    - ``target_center``: ``(2,)`` float32 tensor with ``x,y``
    """

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        datasets_root: str | Path,
        split: str | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.datasets_root = Path(datasets_root)

        with self.manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
            rows = list(csv.DictReader(fh))
        validate_rows(rows)
        if split is not None:
            rows = [row for row in rows if row.get("split") == split]
        self.rows = rows
        for row in self.rows:
            if row["source_type"] != "particle_solution" or row["target_kind"] != "ideal":
                raise ValueError(f"Expected particle_solution/ideal rows in {self.manifest_path}")
            if row["input_normalization"] != "uint8_div_255_to_[0,1]":
                raise ValueError(f"Incompatible normalization in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    @staticmethod
    def _optional_float(row: dict[str, str], key: str) -> torch.Tensor | None:
        value = row.get(key, "")
        if value == "" or value is None:
            return None
        return torch.tensor(float(value), dtype=torch.float32)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        video_path = resolve_data_path(row["video_path"], self.datasets_root)
        target_path = resolve_data_path(row["target_image_path"], self.datasets_root)
        video = read_video_window(
            video_path,
            frame_window_start=int(row["frame_window_start"]),
            frame_window_length=int(row["frame_window_length"]),
            normalize=True,
        )
        target = load_grayscale_image(target_path, normalize=True)
        expected_shape = (int(row["target_height"]), int(row["target_width"]))
        if tuple(target.shape[-2:]) != expected_shape:
            raise ValueError(
                f"Target shape changed for {target_path}: expected {expected_shape}, "
                f"got {tuple(target.shape[-2:])}"
            )
        if tuple(video.shape[-2:]) != expected_shape:
            raise ValueError(
                f"Video/target spatial mismatch for {video_path}: video={tuple(video.shape[-2:])}, "
                f"target={expected_shape}"
            )
        item: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "source_type": row.get("source_type", ""),
            "target_kind": row.get("target_kind", "clean"),
            "setup_id": row.get("setup_id", ""),
            "target_state_id": int(row["target_state_id"]),
            "has_crystal": str(row.get("has_crystal", "")).lower() == "true",
            "noise_group": row.get("noise_group", ""),
            "video_state_id": int(row.get("video_state_id", 0)),
            "video": video,
            "target": target,
            "target_s": torch.tensor(float(row["target_s"]), dtype=torch.float32),
            "target_center": torch.tensor(
                [float(row["target_center_x"]), float(row["target_center_y"])],
                dtype=torch.float32,
            ),
            "frame_window_start": int(row["frame_window_start"]),
            "frame_window_length": int(row["frame_window_length"]),
            "window_index": int(row["window_index"]),
            "video_path": str(video_path),
            "target_image_path": str(target_path),
        }
        for csv_key, item_key in (
            ("ideal_phi_rad", "ideal_phi"),
            ("ideal_bright_c_px2", "ideal_bright_c"),
            ("ideal_target_s_reference_px2", "ideal_target_s_reference"),
            ("ideal_target_s_relative_delta", "ideal_target_s_relative_delta"),
            ("ideal_mean_abs_radius_deviation_px", "ideal_mean_abs_radius_deviation"),
        ):
            tensor = self._optional_float(row, csv_key)
            if tensor is not None:
                item[item_key] = tensor
        if row.get("source_clean_target_image_path", ""):
            item["source_clean_target_image_path"] = str(
                resolve_data_path(row["source_clean_target_image_path"], self.datasets_root)
            )
        if row.get("ideal_rings_csv_path", ""):
            item["ideal_rings_csv_path"] = str(
                resolve_data_path(row["ideal_rings_csv_path"], self.datasets_root)
            )

        return item


def build_datasets_from_manifest(
    manifest_path: str | Path,
    *,
    datasets_root: str | Path,
) -> tuple[ManifestVideoDataset, ManifestVideoDataset]:
    train = ManifestVideoDataset(
        manifest_path,
        datasets_root=datasets_root,
        split="train",
    )
    val = ManifestVideoDataset(
        manifest_path,
        datasets_root=datasets_root,
        split="val",
    )
    return train, val
