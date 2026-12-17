"""Build a fresh particle dataset from 22 videos without moving existing experiments."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import cv2
import numpy as np

from mzdenoise.config import DATA_CONFIG, REFERENCE, load_config, resolve_datasets_root
from mzdenoise.data.particle_solution_manifest import (
    build_particle_solution_manifests,
    write_manifest,
)
from mzdenoise.io.video import probe_video
from mzdenoise.runtime import choose_device
from mzdenoise.targets.fit_ideal_target import fit_ideal_target_file


def _write_gray_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", clipped)
    if not ok:
        raise ValueError(f"Could not encode PNG: {path}")
    encoded.tofile(str(path))


def _build_average_clean_target(video_path: Path, output_path: Path) -> dict[str, Any]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    try:
        frame_count_reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        accumulator = np.zeros((height, width), dtype=np.float64)
        count = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            accumulator += frame.astype(np.float64)
            count += 1
    finally:
        capture.release()
    if count <= 0:
        raise ValueError(f"No frames read from {video_path}")
    if count != frame_count_reported:
        raise ValueError(f"Truncated clean video {video_path}: {count}/{frame_count_reported}")
    image = accumulator / float(count)
    _write_gray_png(output_path, image)
    return {
        "video": video_path.name,
        "clean_target": output_path.name,
        "frame_count_reported": frame_count_reported,
        "frame_count_used": count,
        "width": width,
        "height": height,
        "fusion": "mean_all_frames",
    }


def _target_row_from_params(
    params_csv: Path,
    *,
    setup_id: str,
    target_state_id: int,
    has_crystal: bool,
) -> dict[str, str]:
    with params_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {params_csv}, found {len(rows)}")
    row = dict(rows[0])
    row["setup_id"] = setup_id
    row["target_state_id"] = str(target_state_id)
    row["has_crystal"] = str(has_crystal).lower()
    row["target_kind"] = "ideal"
    row["s_cal_on_ideal_px2_per_order"] = row["s_px2_per_order"]
    row["input_normalization"] = "uint8_div_255_to_[0,1]"
    row["spatial_rule"] = "native_size_reflect_pad_to_multiple_of_8_inside_model"
    return row


def _write_target_table(rows: list[dict[str, str]], path: Path) -> None:
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def fit_targets(root: Path, config: dict, device: str) -> list[dict]:
    setup = config["data"]["setup_id"]
    folder = root / "derived/real" / setup
    reports, targets = [], []
    for state in (1, 2):
        video = root / "raw/real" / setup / str(state) / f"{state}.mp4"
        clean = folder / f"{setup}_{state}_clean_target.png"
        reports.append(_build_average_clean_target(video, clean))
        params = folder / f"{setup}_{state}_ideal_params.csv"
        fit_ideal_target_file(
            image_path=clean,
            config=config,
            datasets_root=root,
            output_image_path=folder / f"{setup}_{state}_ideal.png",
            params_csv_path=params,
            rings_csv_path=folder / f"{setup}_{state}_ideal_rings.csv",
            s_reference_px2=15000.0,
            device=device,
            strict_size=True,
        )
        targets.append(
            _target_row_from_params(
                params,
                setup_id=setup,
                target_state_id=state,
                has_crystal=state == 2,
            )
        )
    _write_target_table(targets, root / config["data"]["target_table"])
    return reports


def prepare(config: dict, source: Path, root: Path, targets: str, device: str) -> None:
    """Preflight every input before copying. Generate inside a separate staging directory."""
    cfg = config["data"]
    outputs = ("raw", "derived", "manifests")
    for name in outputs:
        path = root / name
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to replace {path}. Use a fresh --datasets-root.")
    if (
        cfg["setup_id"] != "setup_01"
        or cfg["video_ids"] != list(range(1, 23))
        or cfg["raw_real_dir"] != "raw/real"
        or cfg["target_table"] != "derived/real/ideal_targets.csv"
    ):
        raise ValueError("Expected setup_01 and the 22 particle-solution video IDs")
    paths = []
    for video_id in cfg["video_ids"]:
        path = source / str(video_id) / f"{video_id}.mp4"
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Supply --source with directories 1 through 22."
            )
        meta = probe_video(path)
        if (meta.width, meta.height) != (1440, 1080) or meta.frame_count < 550:
            raise ValueError(f"Expected 1440x1080 and at least 550 frames in {path}, got {meta}")
        paths.append(path)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root, prefix=".preparing-") as tmp:
        stage = Path(tmp)
        for path in paths:
            copy = stage / "raw/real/setup_01" / path.parent.name / path.name
            copy.parent.mkdir(parents=True)
            shutil.copyfile(path, copy)
        if targets == "reference":
            shutil.copytree(REFERENCE / "derived", stage / "derived")
            clean = []
        elif targets == "fit":
            clean = fit_targets(stage, config, device)
        else:
            raise ValueError(f"Unknown target source: {targets}")
        train_val, test = build_particle_solution_manifests(config, datasets_root=stage)
        for name, rows in (("manifest_train_val", train_val), ("manifest_test", test)):
            output = (stage / cfg[name]).resolve()
            if not output.is_relative_to(stage.resolve() / "manifests"):
                raise ValueError(f"Expected manifest under manifests/: {cfg[name]}")
            write_manifest(rows, output)
        report = dict(
            targets=targets,
            clean=clean,
            video_count=len(paths),
            train_val=len(train_val),
            test=len(test),
        )
        (stage / "derived/prepare.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        for name in outputs:
            (stage / name).rename(root / name)
    print(f"Prepared {root}: {report}")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DATA_CONFIG)
    parser.add_argument("--source", type=Path, help="Contains 1/1.mp4 through 22/22.mp4")
    parser.add_argument("--datasets-root", type=Path)
    parser.add_argument("--targets", choices=["fit", "reference"], default="fit")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    root = args.datasets_root or resolve_datasets_root(config)
    source = args.source or root / config["data"]["new_dir"]
    prepare(config, source.resolve(), root.resolve(), args.targets, str(choose_device(args.device)))


if __name__ == "__main__":
    main()
