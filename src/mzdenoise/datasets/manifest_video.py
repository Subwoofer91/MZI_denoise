"""Manifest-backed video-to-clean-target dataset."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
from torch.utils.data import Dataset

from mzdenoise.config import resolve_data_path
from mzdenoise.io.images import load_grayscale_image
from mzdenoise.io.video import read_video_window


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
        load_target_fft: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.datasets_root = Path(datasets_root)
        self.load_target_fft = load_target_fft

        with self.manifest_path.open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if split is not None:
            rows = [row for row in rows if row.get("split") == split]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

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
        item: dict[str, Any] = {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "source_type": row.get("source_type", ""),
            "setup_id": row.get("setup_id", ""),
            "target_state_id": int(row["target_state_id"]),
            "has_crystal": str(row.get("has_crystal", "")).lower() == "true",
            "noise_group": row.get("noise_group", ""),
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
        target_fft_path = row.get("target_fft_path", "")
        if self.load_target_fft and target_fft_path:
            cache_path = resolve_data_path(target_fft_path, self.datasets_root)
            if cache_path.exists():
                cache = torch.load(cache_path, map_location="cpu", weights_only=True)
                item["target_fft"] = cache["features"].float()
                item["target_fft_path"] = str(cache_path)
        return item


def build_datasets_from_manifest(
    manifest_path: str | Path,
    *,
    datasets_root: str | Path,
    load_target_fft: bool = True,
) -> tuple[ManifestVideoDataset, ManifestVideoDataset]:
    train = ManifestVideoDataset(
        manifest_path,
        datasets_root=datasets_root,
        split="train",
        load_target_fft=load_target_fft,
    )
    val = ManifestVideoDataset(
        manifest_path,
        datasets_root=datasets_root,
        split="val",
        load_target_fft=load_target_fft,
    )
    return train, val
