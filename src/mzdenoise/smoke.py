"""Exercise data preparation, training, checkpoint selection and reload on CPU in seconds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch

from .config import TRAIN_CONFIG, load_config
from .data.particle_solution_manifest import (
    build_particle_solution_manifests,
    target_state_for_video_id,
    write_manifest,
)
from .datasets import ManifestVideoDataset
from .io.images import save_grayscale_tensor
from .runtime import load_model, predict
from .targets.fit_ideal_target import generate_ideal_image
from .training.cli import train
from .training.schedule import RAMP_NAMES


def smoke_config() -> dict:
    """Change resolution, physical scale, sample counts and ramp lengths only for this check."""
    config = load_config(TRAIN_CONFIG)
    data = config["data"]
    data["video_ids"] = [1, 2, 3, 4]
    data["windows"].update(
        require_at_least_frames=30,
        split_frame_window_starts={"train": [1], "val": [11], "test": [21]},
    )
    config["training"]["dataloader"].update(num_workers=0, persistent_workers=False)
    for phase in config["phases"].values():
        phase.update(epochs=1, noise_sampling={"clean": 0.5, "concentration_01": 0.5})
        phase["early_stop"].update(min_epochs=1, post_ramp_observation_epochs=0)
        for name in RAMP_NAMES:
            if name in phase:
                phase[name]["ramp_epochs"] = 1
    physics = config["physics"]
    physics["image"].update(input_width=128, input_height=96, pad_to_width=128, pad_to_height=96)
    physics["center"].update(
        search_radius_px=5.0, candidate_count=5, min_radius_px=3.0, max_radius_px=44.0
    )
    physics["s_cal"].update(
        min_radius_px=3.0,
        max_radius_px=44.0,
        num_angles=32,
        num_u=256,
        min_s_px2=200.0,
        max_s_px2=420.0,
        num_s_candidates=51,
        local_window_px2=35.0,
        trend_window=65,
    )
    for name in ("r2_profile", "r2_fft", "inner_fft_periodic", "r2_sector_periodic"):
        physics[name].update(min_radius_px=3.0, num_u=256, trend_window=65)
    config["loss"]["nonradial_stain"].update(kernel_size=9, radius_bin_size_px=2.0)
    return config


def make_fixture(root: Path, config: dict) -> None:
    rng = np.random.default_rng(42)
    table, images = [], {}
    for state in (1, 2):
        slope = 290.0 + 10 * state
        target = generate_ideal_image(
            width=128, height=96, center_x_px=64, center_y_px=48, s_px2=slope, phi_rad=0.7
        )
        rel = f"derived/real/setup_01/setup_01_{state}_ideal.png"
        save_grayscale_tensor(target, root / rel)
        images[state] = target[0].numpy()
        table.append(
            dict(
                setup_id="setup_01",
                target_state_id=state,
                ideal_image_path=rel,
                center_x_px=64,
                center_y_px=48,
                s_px2_per_order=slope,
                width=128,
                height=96,
            )
        )
    with (root / config["data"]["target_table"]).open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    for video_id in config["data"]["video_ids"]:
        path = root / f"raw/real/setup_01/{video_id}/{video_id}.mp4"
        path.parent.mkdir(parents=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 17, (128, 96))
        if not writer.isOpened():
            raise RuntimeError("The smoke fixture needs OpenCV with an MP4V encoder")
        try:
            image = images[target_state_for_video_id(video_id)]
            for _ in range(30):
                gray = np.clip(
                    image * 200 + 20 + rng.normal(0, video_id * 4, image.shape), 0, 255
                ).astype(np.uint8)
                writer.write(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        finally:
            writer.release()
    train_val, test = build_particle_solution_manifests(config, datasets_root=root)
    write_manifest(train_val, root / config["data"]["manifest_train_val"])
    write_manifest(test, root / config["data"]["manifest_test"])


def exercise(root: Path) -> None:
    config = smoke_config()
    make_fixture(root, config)
    run = train(
        config,
        datasets_root=root,
        manifest=root / config["data"]["manifest_train_val"],
        device=torch.device("cpu"),
        run_dir=root / "run",
    )
    summary = json.loads((run / "logs/checkpoint_summary.json").read_text(encoding="utf-8"))
    draws = (run / "logs/sample_order.txt").read_text(encoding="utf-8").splitlines()
    if len(draws) != 16:
        raise RuntimeError("Expected four draws for each of the four synthetic epochs")
    for index, name in enumerate(config["phase_order"], 1):
        if summary[name]["transition"]["epoch"] != index:
            raise RuntimeError(f"Wrong transition for {name}")
    ckpt = run / "checkpoints" / summary[config["phase_order"][-1]]["transition"]["filename"]
    device = torch.device("cpu")
    model, _ = load_model(config, ckpt, device)
    test = ManifestVideoDataset(
        root / config["data"]["manifest_test"], datasets_root=root, split="test"
    )
    with torch.inference_mode():
        pred = predict(model, test[0]["video"], device, "off")
    if pred.shape != (1, 1, 96, 128) or not torch.isfinite(pred).all():
        raise RuntimeError("Invalid prediction after reloading the smoke checkpoint")
    print("PASS: four synthetic stages, transitions and prediction after checkpoint reload")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, help="Keep the generated dataset and run in a new folder"
    )
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=False)
        exercise(args.output_dir)
    else:
        with TemporaryDirectory(prefix="mzi-smoke-") as tmp:
            exercise(Path(tmp))
