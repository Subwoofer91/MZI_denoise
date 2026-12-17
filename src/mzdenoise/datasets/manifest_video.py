"""Manifest-backed video-to-clean-target dataset."""

from __future__ import annotations

import csv
import hashlib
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
        self._verify_real_physics_provenance()

    @staticmethod
    def _source_sha256(filename: str) -> str:
        path = Path(__file__).resolve().parents[1] / "intervention" / filename
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _verify_real_physics_provenance(self) -> None:
        real_rows = [row for row in self.rows if row.get("source_type") == "real"]
        if not real_rows:
            return
        expected = {
            "central_sha256": self._source_sha256("central.py"),
            "s_cal_sha256": self._source_sha256("S_cal.py"),
        }
        for field, expected_hash in expected.items():
            values = {row.get(field, "") for row in real_rows}
            if values != {expected_hash}:
                raise RuntimeError(
                    f"{self.manifest_path} has stale or missing {field}; expected "
                    f"{expected_hash}. Re-run precompute_real_targets and build_real_manifest."
                )
        normalizations = {row.get("input_normalization", "") for row in real_rows}
        if normalizations != {"uint8_div_255_to_[0,1]"}:
            raise RuntimeError(
                f"{self.manifest_path} has incompatible target normalization provenance: "
                f"{sorted(normalizations)}"
            )
        spatial_rules = {row.get("spatial_rule", "") for row in real_rows}
        if spatial_rules != {"native_size_no_resize_no_pad_or_crop"}:
            raise RuntimeError(
                f"{self.manifest_path} has incompatible spatial provenance: "
                f"{sorted(spatial_rules)}"
            )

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
