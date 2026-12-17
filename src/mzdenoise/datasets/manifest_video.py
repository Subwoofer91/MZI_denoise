"""Manifest-backed video-to-clean-target dataset."""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F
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
        clean_rows = [
            row
            for row in real_rows
            if str(row.get("target_kind", "clean")).lower() not in {"ideal", "parametric_ideal"}
        ]
        if clean_rows:
            expected = {
                "central_sha256": self._source_sha256("central.py"),
                "s_cal_sha256": self._source_sha256("S_cal.py"),
            }
            for field, expected_hash in expected.items():
                values = {row.get(field, "") for row in clean_rows}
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

        target_fft_path = row.get("target_fft_path", "")
        if self.load_target_fft and target_fft_path:
            cache_path = resolve_data_path(target_fft_path, self.datasets_root)
            if cache_path.exists():
                cache = torch.load(cache_path, map_location="cpu", weights_only=True)
                item["target_fft"] = cache["features"].float()
                item["target_fft_path"] = str(cache_path)
        return item

class IdentitySelfPassDataset(Dataset[dict[str, Any]]):
    """Append target-to-target samples to anchor clean-input identity behavior."""

    def __init__(
        self,
        base: ManifestVideoDataset,
        *,
        repeats_per_sample: int = 1,
        input_frames: int = 10,
        sample_id_suffix: str = "identity",
    ) -> None:
        self.base = base
        self.repeats_per_sample = int(repeats_per_sample)
        if self.repeats_per_sample < 1:
            raise ValueError("identity_self_pass.repeats_per_sample must be positive")
        self.input_frames = int(input_frames)
        if self.input_frames < 1:
            raise ValueError("identity self-pass input_frames must be positive")
        self.sample_id_suffix = str(sample_id_suffix)
        self.rows = list(base.rows)
        for repeat_index in range(self.repeats_per_sample):
            for row in base.rows:
                virtual = dict(row)
                virtual["sample_id"] = f"{row.get('sample_id', 'sample')}::{self.sample_id_suffix}{repeat_index + 1}"
                virtual["sample_role"] = "identity_self_pass"
                virtual["identity_self_pass"] = "true"
                self.rows.append(virtual)

    def __len__(self) -> int:
        return len(self.rows)

    def _target_item(self, base_index: int, repeat_index: int) -> dict[str, Any]:
        row = self.base.rows[base_index]
        target_path = resolve_data_path(row["target_image_path"], self.base.datasets_root)
        target = load_grayscale_image(target_path, normalize=True)
        expected_shape = (int(row["target_height"]), int(row["target_width"]))
        if tuple(target.shape[-2:]) != expected_shape:
            raise ValueError(
                f"Target shape changed for {target_path}: expected {expected_shape}, "
                f"got {tuple(target.shape[-2:])}"
            )
        video = target.unsqueeze(0).repeat(self.input_frames, 1, 1, 1).clone()
        item: dict[str, Any] = {
            "sample_id": f"{row['sample_id']}::{self.sample_id_suffix}{repeat_index + 1}",
            "sample_role": "identity_self_pass",
            "identity_self_pass": True,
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
            "frame_window_start": 0,
            "frame_window_length": self.input_frames,
            "window_index": int(row["window_index"]),
            "video_path": str(target_path),
            "target_image_path": str(target_path),
            "identity_source_image_path": str(target_path),
        }
        for csv_key, item_key in (
            ("ideal_phi_rad", "ideal_phi"),
            ("ideal_bright_c_px2", "ideal_bright_c"),
            ("ideal_target_s_reference_px2", "ideal_target_s_reference"),
            ("ideal_target_s_relative_delta", "ideal_target_s_relative_delta"),
            ("ideal_mean_abs_radius_deviation_px", "ideal_mean_abs_radius_deviation"),
        ):
            tensor = ManifestVideoDataset._optional_float(row, csv_key)
            if tensor is not None:
                item[item_key] = tensor
        if row.get("source_clean_target_image_path", ""):
            item["source_clean_target_image_path"] = str(
                resolve_data_path(row["source_clean_target_image_path"], self.base.datasets_root)
            )
        if row.get("ideal_rings_csv_path", ""):
            item["ideal_rings_csv_path"] = str(
                resolve_data_path(row["ideal_rings_csv_path"], self.base.datasets_root)
            )

        target_fft_path = row.get("target_fft_path", "")
        if self.base.load_target_fft and target_fft_path:
            cache_path = resolve_data_path(target_fft_path, self.base.datasets_root)
            if cache_path.exists():
                cache = torch.load(cache_path, map_location="cpu", weights_only=True)
                item["target_fft"] = cache["features"].float()
                item["target_fft_path"] = str(cache_path)
        return item

    def __getitem__(self, index: int) -> dict[str, Any]:
        base_length = len(self.base)
        if index < base_length:
            item = dict(self.base[index])
            item["sample_role"] = "supervised_video"
            item["identity_self_pass"] = False
            item.setdefault("identity_source_image_path", "")
            return item
        virtual_index = index - base_length
        repeat_index = virtual_index // base_length
        base_index = virtual_index % base_length
        return self._target_item(base_index, repeat_index)


class CorruptedTargetSelfPassDataset(Dataset[dict[str, Any]]):
    """Append corrupted target-to-target samples to teach stain removal from clean structure."""

    def __init__(
        self,
        base: Dataset[dict[str, Any]],
        *,
        repeats_per_sample: int = 1,
        input_frames: int = 10,
        sample_id_suffix: str = "corrupt",
        stain_amplitude: float = 0.10,
        stain_grid_size: int = 96,
        brightness_gain_min: float = 0.70,
        brightness_gain_max: float = 1.20,
        brightness_bias: float = 0.08,
        gaussian_noise_std: float = 0.035,
        blur_probability: float = 0.50,
        downsample_min_scale: float = 0.45,
    ) -> None:
        self.base = base
        self.repeats_per_sample = int(repeats_per_sample)
        if self.repeats_per_sample < 1:
            raise ValueError("target_corruption_self_pass.repeats_per_sample must be positive")
        self.input_frames = int(input_frames)
        if self.input_frames < 1:
            raise ValueError("corrupted target self-pass input_frames must be positive")
        self.sample_id_suffix = str(sample_id_suffix)
        self.stain_amplitude = float(stain_amplitude)
        self.stain_grid_size = int(stain_grid_size)
        self.brightness_gain_min = float(brightness_gain_min)
        self.brightness_gain_max = float(brightness_gain_max)
        self.brightness_bias = float(brightness_bias)
        self.gaussian_noise_std = float(gaussian_noise_std)
        self.blur_probability = float(blur_probability)
        self.downsample_min_scale = float(downsample_min_scale)
        if self.brightness_gain_min <= 0 or self.brightness_gain_max < self.brightness_gain_min:
            raise ValueError("brightness gain range is invalid")
        if self.stain_grid_size < 2:
            raise ValueError("target_corruption_self_pass.stain_grid_size must be at least 2")
        if not 0.0 <= self.blur_probability <= 1.0:
            raise ValueError("target_corruption_self_pass.blur_probability must be in [0,1]")
        if not 0.05 <= self.downsample_min_scale <= 1.0:
            raise ValueError("target_corruption_self_pass.downsample_min_scale must be in [0.05,1]")

        rows = list(getattr(base, "rows", []))
        if not rows:
            raise ValueError("target corruption wrapper requires a dataset with non-empty rows")
        self.source_rows = [row for row in rows if str(row.get("identity_self_pass", "")).lower() != "true"]
        if not self.source_rows:
            raise ValueError("target corruption wrapper found no supervised source rows")
        self.rows = list(rows)
        for repeat_index in range(self.repeats_per_sample):
            for row in self.source_rows:
                virtual = dict(row)
                virtual["sample_id"] = f"{row.get('sample_id', 'sample')}::{self.sample_id_suffix}{repeat_index + 1}"
                virtual["sample_role"] = "corrupted_target_self_pass"
                virtual["target_corruption_self_pass"] = "true"
                self.rows.append(virtual)

        datasets_root = getattr(base, "datasets_root", None)
        if datasets_root is None and hasattr(base, "base"):
            datasets_root = getattr(base.base, "datasets_root", None)
        if datasets_root is None:
            raise ValueError("target corruption wrapper requires datasets_root")
        self.datasets_root = Path(datasets_root)
        self.load_target_fft = bool(getattr(base, "load_target_fft", getattr(getattr(base, "base", None), "load_target_fft", False)))

    def __len__(self) -> int:
        return len(self.base) + len(self.source_rows) * self.repeats_per_sample

    @staticmethod
    def _uniform(low: float, high: float, *, dtype: torch.dtype) -> torch.Tensor:
        return torch.empty((), dtype=dtype).uniform_(float(low), float(high))

    def _corrupt(self, video: Tensor) -> Tensor:
        video = video.clone()
        _, _, height, width = video.shape
        dtype = video.dtype
        gain = self._uniform(self.brightness_gain_min, self.brightness_gain_max, dtype=dtype)
        bias = self._uniform(-self.brightness_bias, self.brightness_bias, dtype=dtype)
        video = video * gain + bias

        if self.stain_amplitude > 0.0:
            grid_h = max(2, int((height + self.stain_grid_size - 1) // self.stain_grid_size))
            grid_w = max(2, int((width + self.stain_grid_size - 1) // self.stain_grid_size))
            stain = torch.randn(1, 1, grid_h, grid_w, dtype=dtype)
            stain = F.interpolate(stain, size=(height, width), mode="bicubic", align_corners=False)
            stain = stain - stain.mean()
            stain = stain / stain.std(unbiased=False).clamp_min(1e-6)
            amp = self._uniform(0.0, self.stain_amplitude, dtype=dtype)
            video = video + amp * stain

        if self.blur_probability > 0.0 and bool(torch.rand(()) < self.blur_probability):
            scale = float(self._uniform(self.downsample_min_scale, 1.0, dtype=dtype))
            down_h = max(2, int(round(height * scale)))
            down_w = max(2, int(round(width * scale)))
            down = F.interpolate(video, size=(down_h, down_w), mode="bilinear", align_corners=False)
            video = F.interpolate(down, size=(height, width), mode="bilinear", align_corners=False)

        if self.gaussian_noise_std > 0.0:
            noise_std = self._uniform(0.0, self.gaussian_noise_std, dtype=dtype)
            video = video + torch.randn_like(video) * noise_std
        return video.clamp(0.0, 1.0)

    def _target_item(self, source_index: int, repeat_index: int) -> dict[str, Any]:
        row = self.source_rows[source_index]
        target_path = resolve_data_path(row["target_image_path"], self.datasets_root)
        target = load_grayscale_image(target_path, normalize=True)
        expected_shape = (int(row["target_height"]), int(row["target_width"]))
        if tuple(target.shape[-2:]) != expected_shape:
            raise ValueError(
                f"Target shape changed for {target_path}: expected {expected_shape}, "
                f"got {tuple(target.shape[-2:])}"
            )
        video = target.unsqueeze(0).repeat(self.input_frames, 1, 1, 1)
        item: dict[str, Any] = {
            "sample_id": f"{row['sample_id']}::{self.sample_id_suffix}{repeat_index + 1}",
            "sample_role": "corrupted_target_self_pass",
            "identity_self_pass": False,
            "target_corruption_self_pass": True,
            "split": row["split"],
            "source_type": row.get("source_type", ""),
            "target_kind": row.get("target_kind", "clean"),
            "setup_id": row.get("setup_id", ""),
            "target_state_id": int(row["target_state_id"]),
            "has_crystal": str(row.get("has_crystal", "")).lower() == "true",
            "noise_group": row.get("noise_group", ""),
            "video_state_id": int(row.get("video_state_id", 0)),
            "video": self._corrupt(video),
            "target": target,
            "target_s": torch.tensor(float(row["target_s"]), dtype=torch.float32),
            "target_center": torch.tensor(
                [float(row["target_center_x"]), float(row["target_center_y"])],
                dtype=torch.float32,
            ),
            "frame_window_start": 0,
            "frame_window_length": self.input_frames,
            "window_index": int(row["window_index"]),
            "video_path": str(target_path),
            "target_image_path": str(target_path),
            "corruption_source_image_path": str(target_path),
        }
        for csv_key, item_key in (
            ("ideal_phi_rad", "ideal_phi"),
            ("ideal_bright_c_px2", "ideal_bright_c"),
            ("ideal_target_s_reference_px2", "ideal_target_s_reference"),
            ("ideal_target_s_relative_delta", "ideal_target_s_relative_delta"),
            ("ideal_mean_abs_radius_deviation_px", "ideal_mean_abs_radius_deviation"),
        ):
            tensor = ManifestVideoDataset._optional_float(row, csv_key)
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
        target_fft_path = row.get("target_fft_path", "")
        if self.load_target_fft and target_fft_path:
            cache_path = resolve_data_path(target_fft_path, self.datasets_root)
            if cache_path.exists():
                cache = torch.load(cache_path, map_location="cpu", weights_only=True)
                item["target_fft"] = cache["features"].float()
                item["target_fft_path"] = str(cache_path)
        return item

    def __getitem__(self, index: int) -> dict[str, Any]:
        base_length = len(self.base)
        if index < base_length:
            return self.base[index]
        virtual_index = index - base_length
        repeat_index = virtual_index // len(self.source_rows)
        source_index = virtual_index % len(self.source_rows)
        return self._target_item(source_index, repeat_index)

def maybe_wrap_identity_self_pass(
    dataset: ManifestVideoDataset,
    config: dict[str, Any],
    *,
    dataset_name: str,
    split: str,
) -> Dataset[dict[str, Any]]:
    cfg = config.get("data", {}).get("identity_self_pass", {})
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
        return dataset
    datasets = {str(value) for value in cfg.get("datasets", ["real"])}
    splits = {str(value) for value in cfg.get("splits", ["train"])}
    if str(dataset_name) not in datasets or str(split) not in splits:
        return dataset
    return IdentitySelfPassDataset(
        dataset,
        repeats_per_sample=int(cfg.get("repeats_per_sample", 1)),
        input_frames=int(config.get("model", {}).get("input_frames", 10)),
        sample_id_suffix=str(cfg.get("sample_id_suffix", "identity")),
    )


def maybe_wrap_target_corruption_self_pass(
    dataset: Dataset[dict[str, Any]],
    config: dict[str, Any],
    *,
    dataset_name: str,
    split: str,
) -> Dataset[dict[str, Any]]:
    cfg = config.get("data", {}).get("target_corruption_self_pass", {})
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
        return dataset
    datasets = {str(value) for value in cfg.get("datasets", ["real"])}
    splits = {str(value) for value in cfg.get("splits", ["train"])}
    if str(dataset_name) not in datasets or str(split) not in splits:
        return dataset
    return CorruptedTargetSelfPassDataset(
        dataset,
        repeats_per_sample=int(cfg.get("repeats_per_sample", 1)),
        input_frames=int(config.get("model", {}).get("input_frames", 10)),
        sample_id_suffix=str(cfg.get("sample_id_suffix", "corrupt")),
        stain_amplitude=float(cfg.get("stain_amplitude", 0.10)),
        stain_grid_size=int(cfg.get("stain_grid_size", 96)),
        brightness_gain_min=float(cfg.get("brightness_gain_min", 0.70)),
        brightness_gain_max=float(cfg.get("brightness_gain_max", 1.20)),
        brightness_bias=float(cfg.get("brightness_bias", 0.08)),
        gaussian_noise_std=float(cfg.get("gaussian_noise_std", 0.035)),
        blur_probability=float(cfg.get("blur_probability", 0.50)),
        downsample_min_scale=float(cfg.get("downsample_min_scale", 0.45)),
    )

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
