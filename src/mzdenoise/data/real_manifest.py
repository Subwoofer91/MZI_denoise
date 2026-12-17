"""Build deterministic real-data manifests from prepared MZI videos."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Iterable

from mzdenoise.config import (
    Config,
    load_config,
    relative_to_root,
    resolve_datasets_root,
    resolve_model_root,
)
from mzdenoise.io.video import probe_video


TARGET_FIELDS = [
    "setup_id",
    "target_state_id",
    "has_crystal",
    "target_image_path",
    "target_s",
    "target_center_x",
    "target_center_y",
    "target_fft_path",
    "central_sha256",
    "s_cal_sha256",
    "input_normalization",
    "target_height",
    "target_width",
    "spatial_rule",
]

MANIFEST_FIELDS = [
    "sample_id",
    "split",
    "source_type",
    "setup_id",
    "target_state_id",
    "has_crystal",
    "noise_group",
    "video_state_id",
    "video_path",
    "target_image_path",
    "target_s",
    "target_center_x",
    "target_center_y",
    "target_fft_path",
    "central_sha256",
    "s_cal_sha256",
    "input_normalization",
    "target_height",
    "target_width",
    "spatial_rule",
    "frame_count",
    "frame_window_start",
    "frame_window_length",
    "window_index",
]


def _data_config(config: Config) -> dict[str, Any]:
    data = config.get("data")
    if not isinstance(data, dict):
        raise ValueError("config.data is required")
    return data


def _load_target_table(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing target table: {path}\n"
            "Run: python -m mzdenoise.targets.precompute_real_targets "
            "--config configs/data_real.yaml"
        )
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    missing_fields = [field for field in TARGET_FIELDS if rows and field not in rows[0]]
    if missing_fields:
        raise ValueError(f"Target table is missing fields: {missing_fields}")
    table: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        key = (row["setup_id"], int(row["target_state_id"]))
        table[key] = row
    return table


def target_state_for_video_state(video_state_id: int) -> int:
    return 1 if video_state_id % 2 == 1 else 2


def has_crystal_for_state(video_state_id: int) -> bool:
    return video_state_id % 2 == 0


def noise_group_for_state(video_state_id: int, data_config: dict[str, Any]) -> str:
    groups = data_config.get("noise_groups", {})
    for group_name, state_ids in groups.items():
        if int(video_state_id) in {int(value) for value in state_ids}:
            return str(group_name)
    raise KeyError(f"No noise_group configured for video state {video_state_id}")


def _find_video_file(setup_dir: Path, video_state_id: int) -> Path:
    state_dir = setup_dir / str(video_state_id)
    expected = state_dir / f"{video_state_id}.mp4"
    if expected.exists():
        return expected
    candidates = sorted(state_dir.glob("*.mp4"))
    if len(candidates) == 1:
        return candidates[0]
    if not state_dir.exists():
        raise FileNotFoundError(f"Missing video state directory: {state_dir}")
    raise FileNotFoundError(f"Expected one mp4 in {state_dir}, found {len(candidates)}")


def _iter_video_state_ids(
    data_config: dict[str, Any],
    *,
    split: str,
    include_verification: bool,
) -> Iterable[int]:
    state_key = "test_video_states" if split == "test" else "train_video_states"
    state_ids = data_config.get(state_key)
    if state_ids is None and split == "test":
        state_ids = data_config.get("train_video_states", [])
    for value in state_ids or []:
        yield int(value)
    if include_verification and split != "test":
        for value in data_config.get("verification_video_states", []):
            yield int(value)


def build_real_manifest(
    config: Config,
    *,
    datasets_root: Path | None = None,
    include_verification: bool | None = None,
    allow_missing_test: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(train_val_rows, test_rows)`` for the configured real data."""

    data_config = _data_config(config)
    datasets_root = datasets_root or resolve_datasets_root(config)
    target_table_path = datasets_root / str(data_config["target_table"])
    target_table = _load_target_table(target_table_path)

    include_verification = (
        bool(data_config.get("include_verification_videos", False))
        if include_verification is None
        else include_verification
    )
    raw_real_dir = datasets_root / str(data_config["raw_real_dir"])
    setup_splits = data_config.get("setup_splits", {})
    if not isinstance(setup_splits, dict):
        raise ValueError("data.setup_splits must be a mapping")

    windows_config = data_config["windows"]
    window_length = int(windows_config["frame_window_length"])
    max_windows = int(windows_config["max_windows_per_video"])
    min_frames = int(windows_config["require_at_least_frames"])
    configured_starts = windows_config.get("frame_window_starts")
    if configured_starts is not None:
        if not isinstance(configured_starts, list) or not configured_starts:
            raise ValueError("data.windows.frame_window_starts must be a non-empty list")
        frame_window_starts = [int(value) for value in configured_starts[:max_windows]]
        if any(start < 1 for start in frame_window_starts):
            raise ValueError("data.windows.frame_window_starts must use positive 1-based indices")
        if frame_window_starts != sorted(set(frame_window_starts)):
            raise ValueError("data.windows.frame_window_starts must be sorted and unique")
        if bool(windows_config.get("strict_non_overlapping", False)) and any(
            right - left < window_length
            for left, right in zip(frame_window_starts, frame_window_starts[1:])
        ):
            raise ValueError("Configured frame windows overlap despite strict_non_overlapping=true")
    else:
        first_frame_index = int(windows_config.get("first_frame_index", 1))
        frame_window_starts = [
            first_frame_index + window_index * window_length
            for window_index in range(max_windows)
        ]

    train_val_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    sample_index = 1
    for setup_id, split in setup_splits.items():
        setup_dir = raw_real_dir / str(setup_id)
        if not setup_dir.exists():
            if str(split) == "test" and allow_missing_test:
                continue
            raise FileNotFoundError(f"Missing setup directory: {setup_dir}")

        for video_state_id in _iter_video_state_ids(
            data_config,
            split=str(split),
            include_verification=include_verification,
        ):
            video_path = _find_video_file(setup_dir, video_state_id)
            metadata = probe_video(video_path)
            if metadata.frame_count < min_frames:
                raise ValueError(
                    f"{video_path} has {metadata.frame_count} frames; "
                    f"expected at least {min_frames}"
                )
            target_state_id = target_state_for_video_state(video_state_id)
            target_key = (str(setup_id), target_state_id)
            if target_key not in target_table:
                raise KeyError(f"Missing target metrics for {target_key} in {target_table_path}")
            target = target_table[target_key]

            valid_starts = [
                start
                for start in frame_window_starts
                if start + window_length - 1 <= metadata.frame_count
            ]
            if len(valid_starts) != len(frame_window_starts):
                last_required_frame = max(frame_window_starts) + window_length - 1
                raise ValueError(
                    f"{video_path} has {metadata.frame_count} frames; configured windows "
                    f"require frame {last_required_frame}"
                )
            for window_index, frame_window_start in enumerate(valid_starts):
                row = {
                    "sample_id": f"real_{sample_index:06d}",
                    "split": split,
                    "source_type": "real",
                    "setup_id": setup_id,
                    "target_state_id": target_state_id,
                    "has_crystal": str(has_crystal_for_state(video_state_id)).lower(),
                    "noise_group": noise_group_for_state(video_state_id, data_config),
                    "video_state_id": video_state_id,
                    "video_path": relative_to_root(video_path, datasets_root),
                    "target_image_path": target["target_image_path"],
                    "target_s": target["target_s"],
                    "target_center_x": target["target_center_x"],
                    "target_center_y": target["target_center_y"],
                    "target_fft_path": target.get("target_fft_path", ""),
                    "central_sha256": target["central_sha256"],
                    "s_cal_sha256": target["s_cal_sha256"],
                    "input_normalization": target["input_normalization"],
                    "target_height": target["target_height"],
                    "target_width": target["target_width"],
                    "spatial_rule": target["spatial_rule"],
                    "frame_count": metadata.frame_count,
                    "frame_window_start": frame_window_start,
                    "frame_window_length": window_length,
                    "window_index": window_index + 1,
                }
                if str(split) == "test":
                    test_rows.append(row)
                else:
                    train_val_rows.append(row)
                sample_index += 1

    return train_val_rows, test_rows


def write_manifest(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data_real.yaml")
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument("--model-root", default=None)
    parser.add_argument("--include-verification", action="store_true")
    parser.add_argument("--require-test", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    datasets_root = Path(args.datasets_root).resolve() if args.datasets_root else resolve_datasets_root(config)
    model_root = (
        Path(args.model_root).resolve()
        if args.model_root
        else resolve_model_root(config, fallback=Path(args.config).resolve().parents[1])
    )
    train_val_rows, test_rows = build_real_manifest(
        config,
        datasets_root=datasets_root,
        include_verification=args.include_verification,
        allow_missing_test=not args.require_test,
    )
    data_config = _data_config(config)
    train_val_path = model_root / str(data_config["manifest_train_val"])
    test_path = model_root / str(data_config["manifest_test"])
    write_manifest(train_val_rows, train_val_path)
    if test_rows or args.require_test:
        write_manifest(test_rows, test_path)
    print(f"wrote {len(train_val_rows)} train/val rows -> {train_val_path}")
    if test_rows:
        print(f"wrote {len(test_rows)} test rows -> {test_path}")


if __name__ == "__main__":
    main()
