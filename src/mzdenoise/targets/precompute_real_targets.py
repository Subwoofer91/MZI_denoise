"""Precompute real clean-target S labels, centers, and r2-FFT caches."""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path
from typing import Any

import torch

from mzdenoise.config import (
    Config,
    load_config,
    relative_to_root,
    resolve_datasets_root,
)
from mzdenoise.io.images import load_grayscale_image
from mzdenoise.physics.center import build_center_estimator
from mzdenoise.physics.r2fft import R2FFTFeatureExtractor
from mzdenoise.physics.slope import build_s_estimator


TARGET_FIELDS = [
    "setup_id",
    "target_state_id",
    "has_crystal",
    "target_image_path",
    "target_s",
    "target_center_x",
    "target_center_y",
    "target_fft_path",
    "algorithm_version",
    "central_sha256",
    "s_cal_sha256",
    "input_normalization",
    "target_height",
    "target_width",
    "spatial_rule",
]


def _data_config(config: Config) -> dict[str, Any]:
    data = config.get("data")
    if not isinstance(data, dict):
        raise ValueError("config.data is required")
    return data


def _physics_config(config: Config) -> dict[str, Any]:
    physics = config.get("physics")
    if not isinstance(physics, dict):
        raise ValueError("config.physics is required")
    return physics


def _target_path(datasets_root: Path, data_config: dict[str, Any], setup_id: str, state_id: int) -> Path:
    derived_real_dir = datasets_root / str(data_config["derived_real_dir"])
    return derived_real_dir / setup_id / f"{setup_id}_{state_id}_clean_target.png"


def _cache_path(datasets_root: Path, data_config: dict[str, Any], setup_id: str, state_id: int) -> Path:
    cache_dir = datasets_root / str(data_config["target_fft_dir"])
    return cache_dir / f"{setup_id}_{state_id}_r2fft.pt"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def precompute_real_targets(
    config: Config,
    *,
    datasets_root: Path | None = None,
    device: str = "cpu",
    allow_missing_test: bool = True,
) -> list[dict[str, Any]]:
    data_config = _data_config(config)
    physics_config = _physics_config(config)
    datasets_root = datasets_root or resolve_datasets_root(config)

    center_cfg = physics_config.get("center", {})
    s_cfg = dict(physics_config.get("s_cal", {}))
    s_cfg["center"] = center_cfg
    fft_cfg = physics_config.get("r2_fft", {})

    center_estimator = build_center_estimator(center_cfg).to(device)
    s_estimator = build_s_estimator(s_cfg).to(device)
    fft_extractor = R2FFTFeatureExtractor(fft_cfg, center_config=center_cfg).to(device)
    intervention_dir = Path(__file__).resolve().parents[1] / "intervention"
    central_sha256 = _sha256(intervention_dir / "central.py")
    s_cal_sha256 = _sha256(intervention_dir / "S_cal.py")

    rows: list[dict[str, Any]] = []
    setup_splits = data_config.get("setup_splits", {})
    target_states = [int(value) for value in data_config.get("clean_target_states", [1, 2])]
    for setup_id, split in setup_splits.items():
        for target_state_id in target_states:
            image_path = _target_path(datasets_root, data_config, str(setup_id), target_state_id)
            if not image_path.exists():
                if str(split) == "test" and allow_missing_test:
                    continue
                raise FileNotFoundError(f"Missing clean target image: {image_path}")

            image = load_grayscale_image(image_path).unsqueeze(0).to(device)
            height, width = image.shape[-2:]
            with torch.no_grad():
                center = center_estimator(image)
                s_value = s_estimator(image, center=center)
                fft_features = fft_extractor(image, center=center).cpu()

            cache_path = _cache_path(datasets_root, data_config, str(setup_id), target_state_id)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "features": fft_features.squeeze(0),
                    "center": center.cpu().squeeze(0),
                    "target_s": s_value.cpu().squeeze(0),
                    "source_image": relative_to_root(image_path, datasets_root),
                    "physics": {
                        "center": center_cfg,
                        "s_cal": physics_config.get("s_cal", {}),
                        "r2_fft": fft_cfg,
                    },
                    "provenance": {
                        "central_sha256": central_sha256,
                        "s_cal_sha256": s_cal_sha256,
                        "input_normalization": "uint8_div_255_to_[0,1]",
                        "target_height": height,
                        "target_width": width,
                        "spatial_rule": "native_size_no_resize_no_pad_or_crop",
                    },
                },
                cache_path,
            )

            rows.append(
                {
                    "setup_id": setup_id,
                    "target_state_id": target_state_id,
                    "has_crystal": str(target_state_id == 2).lower(),
                    "target_image_path": relative_to_root(image_path, datasets_root),
                    "target_s": f"{float(s_value.item()):.8f}",
                    "target_center_x": f"{float(center[0, 0].item()):.8f}",
                    "target_center_y": f"{float(center[0, 1].item()):.8f}",
                    "target_fft_path": relative_to_root(cache_path, datasets_root),
                    "algorithm_version": "central.py+S_cal.py+r2fft_config_v2_provenance",
                    "central_sha256": central_sha256,
                    "s_cal_sha256": s_cal_sha256,
                    "input_normalization": "uint8_div_255_to_[0,1]",
                    "target_height": height,
                    "target_width": width,
                    "spatial_rule": "native_size_no_resize_no_pad_or_crop",
                }
            )
    return rows


def write_target_table(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=TARGET_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data_real.yaml")
    parser.add_argument("--datasets-root", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--require-test", action="store_true")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    datasets_root = Path(args.datasets_root).resolve() if args.datasets_root else resolve_datasets_root(config)
    rows = precompute_real_targets(
        config,
        datasets_root=datasets_root,
        device=args.device,
        allow_missing_test=not args.require_test,
    )
    output_path = datasets_root / str(_data_config(config)["target_table"])
    write_target_table(rows, output_path)
    print(f"wrote {len(rows)} real clean target rows -> {output_path}")


if __name__ == "__main__":
    main()
