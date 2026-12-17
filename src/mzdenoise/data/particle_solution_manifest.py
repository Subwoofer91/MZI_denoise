"""Build manifests for the single-path particle-solution denoising dataset."""

from __future__ import annotations

import argparse
import csv
from itertools import pairwise
from pathlib import Path
from typing import Any

from mzdenoise.config import (
    DATA_CONFIG,
    Config,
    load_config,
    relative_to_root,
    resolve_datasets_root,
)
from mzdenoise.data.targets import MANIFEST_FIELDS as BASE_MANIFEST_FIELDS
from mzdenoise.data.targets import load_target_table
from mzdenoise.io.video import probe_video

EXTRA_MANIFEST_FIELDS = [
    "is_clean",
    "concentration_index",
    "curriculum_level",
]

MANIFEST_FIELDS = BASE_MANIFEST_FIELDS + [
    field for field in EXTRA_MANIFEST_FIELDS if field not in BASE_MANIFEST_FIELDS
]


def _data_config(config: Config) -> dict[str, Any]:
    data = config.get("data")
    if not isinstance(data, dict):
        raise ValueError("config.data is required")
    return data


def target_state_for_video_id(video_id: int) -> int:
    return 1 if int(video_id) % 2 == 1 else 2


def has_crystal_for_video_id(video_id: int) -> bool:
    return int(video_id) % 2 == 0


def concentration_index_for_video_id(video_id: int) -> int:
    video_id = int(video_id)
    if video_id in {1, 2}:
        return 0
    return (video_id - 3) // 2 + 1


def noise_group_for_video_id(video_id: int) -> str:
    concentration = concentration_index_for_video_id(video_id)
    if concentration == 0:
        return "clean"
    return f"concentration_{concentration:02d}"


def _video_ids(data_config: dict[str, Any]) -> list[int]:
    configured = data_config.get("video_ids")
    if not configured:
        raise ValueError("data.video_ids must list the clean and particle-solution videos")
    ids = [int(value) for value in configured]
    if len(ids) != len(set(ids)):
        raise ValueError("data.video_ids contains duplicate IDs")
    if min(ids) < 1 or max(ids) > 22:
        raise ValueError("Expected particle-solution video IDs 1 through 22")
    if 1 not in ids or 2 not in ids:
        raise ValueError("data.video_ids must include clean videos 1 and 2")
    return sorted(ids)


def _find_video_file(setup_dir: Path, video_id: int) -> Path:
    state_dir = setup_dir / str(video_id)
    expected = state_dir / f"{video_id}.mp4"
    if expected.exists():
        return expected
    candidates = sorted(state_dir.glob("*.mp4"))
    if len(candidates) == 1:
        return candidates[0]
    if not state_dir.exists():
        raise FileNotFoundError(f"Missing video directory: {state_dir}")
    raise FileNotFoundError(f"Expected one mp4 in {state_dir}, found {len(candidates)}")


def _window_starts(windows_config: dict[str, Any], split: str) -> list[int]:
    by_split = windows_config.get("split_frame_window_starts")
    if isinstance(by_split, dict) and split in by_split:
        starts = by_split[split]
    else:
        starts = windows_config.get("frame_window_starts", [])
    if not isinstance(starts, list) or not starts:
        raise ValueError(f"No frame window starts configured for split={split!r}")
    values = [int(value) for value in starts]
    if any(value < 1 for value in values):
        raise ValueError("Frame window starts are 1-based and must be positive")
    if values != sorted(set(values)):
        raise ValueError("Frame window starts must be sorted and unique")
    return values


def _validate_non_overlapping(starts: list[int], window_length: int, split: str) -> None:
    for left, right in pairwise(starts):
        if right - left < window_length:
            raise ValueError(f"{split} frame windows overlap despite strict splitting")


def build_particle_solution_manifests(
    config: Config,
    *,
    datasets_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(train_val_rows, test_rows)`` for the particle-solution data."""

    data_config = _data_config(config)
    datasets_root = datasets_root or resolve_datasets_root(config)
    source_type = str(data_config.get("source_type", "particle_solution"))
    sample_id_prefix = str(
        data_config.get("manifest", {}).get("sample_id_prefix", "particle_solution")
    )
    setup_id = str(data_config.get("setup_id", "setup_01"))
    raw_real_dir = datasets_root / str(data_config.get("raw_real_dir", "raw/real"))
    setup_dir = raw_real_dir / setup_id
    target_table_path = datasets_root / str(data_config["target_table"])
    target_table = load_target_table(target_table_path)
    video_ids = _video_ids(data_config)

    windows_config = data_config["windows"]
    window_length = int(windows_config["frame_window_length"])
    if window_length != 10:
        raise ValueError("The single-path model requires ten-frame windows")
    min_frames = int(windows_config.get("require_at_least_frames", window_length))
    split_names = ["train", "val", "test"]
    split_starts = {split: _window_starts(windows_config, split) for split in split_names}
    all_starts = sorted(start for starts in split_starts.values() for start in starts)
    _validate_non_overlapping(all_starts, window_length, "train/val/test")

    train_val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    sample_index = 1
    for video_id in video_ids:
        video_path = _find_video_file(setup_dir, video_id)
        metadata = probe_video(video_path)
        if metadata.frame_count < min_frames:
            raise ValueError(
                f"{video_path} has {metadata.frame_count} frames; expected at least {min_frames}"
            )
        target_state_id = target_state_for_video_id(video_id)
        target_key = (setup_id, target_state_id)
        if target_key not in target_table:
            raise KeyError(f"Missing target metrics for {target_key} in {target_table_path}")
        target = target_table[target_key]
        if (metadata.width, metadata.height) != (
            int(target["target_width"]),
            int(target["target_height"]),
        ):
            raise ValueError(
                f"Unexpected frame size in {video_path}: {metadata.width}x{metadata.height}"
            )
        concentration_index = concentration_index_for_video_id(video_id)
        is_clean = concentration_index == 0
        noise_group = noise_group_for_video_id(video_id)

        for split in split_names:
            starts = split_starts[split]
            for window_index, frame_window_start in enumerate(starts, start=1):
                last_frame = frame_window_start + window_length - 1
                if last_frame > metadata.frame_count:
                    raise ValueError(
                        f"{video_path} has {metadata.frame_count} frames; "
                        f"{split} window starting at {frame_window_start} requires {last_frame}"
                    )
                row = {
                    "sample_id": f"{sample_id_prefix}_{sample_index:06d}",
                    "split": split,
                    "source_type": source_type,
                    "target_kind": target.get("target_kind", "ideal"),
                    "setup_id": setup_id,
                    "target_state_id": target_state_id,
                    "has_crystal": str(has_crystal_for_video_id(video_id)).lower(),
                    "noise_group": noise_group,
                    "video_state_id": video_id,
                    "video_path": relative_to_root(video_path, datasets_root),
                    "target_image_path": target["target_image_path"],
                    "target_s": target["target_s"],
                    "target_center_x": target["target_center_x"],
                    "target_center_y": target["target_center_y"],
                    "target_fft_path": target.get("target_fft_path", ""),
                    "central_sha256": target.get("central_sha256", ""),
                    "s_cal_sha256": target.get("s_cal_sha256", ""),
                    "input_normalization": target.get(
                        "input_normalization",
                        "uint8_div_255_to_[0,1]",
                    ),
                    "target_height": target["target_height"],
                    "target_width": target["target_width"],
                    "spatial_rule": target.get(
                        "spatial_rule",
                        "native_size_reflect_pad_to_multiple_of_8_inside_model",
                    ),
                    "source_clean_target_image_path": target.get(
                        "source_clean_target_image_path",
                        "",
                    ),
                    "ideal_rings_csv_path": target.get("ideal_rings_csv_path", ""),
                    "ideal_phi_rad": target.get("ideal_phi_rad", ""),
                    "ideal_bright_c_px2": target.get("ideal_bright_c_px2", ""),
                    "ideal_target_s_reference_px2": target.get(
                        "ideal_target_s_reference_px2",
                        "",
                    ),
                    "ideal_target_s_relative_delta": target.get(
                        "ideal_target_s_relative_delta",
                        "",
                    ),
                    "ideal_mean_abs_radius_deviation_px": target.get(
                        "ideal_mean_abs_radius_deviation_px",
                        "",
                    ),
                    "frame_count": metadata.frame_count,
                    "frame_window_start": frame_window_start,
                    "frame_window_length": window_length,
                    "window_index": window_index,
                    "is_clean": str(is_clean).lower(),
                    "concentration_index": concentration_index,
                    "curriculum_level": concentration_index,
                }
                if split == "test":
                    test_rows.append(row)
                else:
                    train_val_rows.append(row)
                sample_index += 1
    return train_val_rows, test_rows


def write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=MANIFEST_FIELDS, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DATA_CONFIG)
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument(
        "--replace", action="store_true", help="Replace only the two generated CSVs"
    )
    args = parser.parse_args(argv)

    config = load_config(args.config)
    datasets_root = (
        Path(args.datasets_root).resolve() if args.datasets_root else resolve_datasets_root(config)
    )
    data_config = _data_config(config)
    train_val_path = (datasets_root / data_config["manifest_train_val"]).resolve()
    test_path = (datasets_root / data_config["manifest_test"]).resolve()
    if train_val_path == test_path:
        raise ValueError("Use different train/val and test manifest paths")
    for path in (train_val_path, test_path):
        if path.parent != datasets_root / "manifests" or path.suffix != ".csv":
            raise ValueError(f"Expected a CSV under the dataset's manifests/ folder: {path}")
        if path.exists() and not args.replace:
            raise FileExistsError(f"Refusing to overwrite {path}. Use --replace to rebuild.")
    train_val_rows, test_rows = build_particle_solution_manifests(
        config,
        datasets_root=datasets_root,
    )
    write_manifest(train_val_rows, train_val_path)
    write_manifest(test_rows, test_path)
    print(f"wrote {len(train_val_rows)} train/val rows -> {train_val_path}")
    if test_rows:
        print(f"wrote {len(test_rows)} test rows -> {test_path}")


if __name__ == "__main__":
    main()
