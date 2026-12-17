"""Score the final model on held-out windows or complete test1 videos."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path
from statistics import fmean

import cv2
import numpy as np
import torch

from mzdenoise.config import (
    REFERENCE,
    TRAIN_CONFIG,
    WEIGHTS,
    load_config,
    resolve_datasets_root,
    resolve_runs_root,
)
from mzdenoise.data.particle_solution_manifest import (
    has_crystal_for_video_id,
    noise_group_for_video_id,
    target_state_for_video_id,
)
from mzdenoise.data.targets import load_target_table
from mzdenoise.datasets import ManifestVideoDataset
from mzdenoise.evaluation.metrics import gaussian_ssim_per_image, relative_s_error
from mzdenoise.io.images import load_grayscale_image, save_grayscale_tensor
from mzdenoise.io.video import probe_video
from mzdenoise.physics.r2fft import r2fft_l1_per_sample
from mzdenoise.runtime import choose_device, load_model, predict
from mzdenoise.training.losses import MZCompositeLoss
from mzdenoise.training.runs import next_run_dir

METRICS = ("mae", "ssim", "S_rel_abs", "FFT_err")


def image_metrics(image, target, target_s, center, loss_fn) -> dict[str, float]:
    """Compute scores before PNG quantization. The S estimator finds its own center."""
    if image.shape != target.shape:
        raise ValueError(f"Expected {tuple(target.shape)}, got {tuple(image.shape)}")
    scores = {
        "mae": float((image - target).abs().mean()),
        "ssim": float(gaussian_ssim_per_image(image, target).mean()),
        "S_rel_abs": float(
            relative_s_error(loss_fn.s_estimator(image), target_s, eps=loss_fn.s_eval_eps)
        ),
        "FFT_err": float(
            r2fft_l1_per_sample(
                image,
                target,
                target_s=target_s,
                extractor=loss_fn.r2fft,
                center=center,
            ).mean()
        ),
    }
    if not all(math.isfinite(value) for value in scores.values()):
        raise ValueError(f"Non-finite scores: {scores}")
    return scores


def window_starts(frame_count: int, length: int = 10) -> list[int]:
    """Non-overlapping windows followed by the last complete window if needed."""
    if length < 1 or frame_count < length:
        raise ValueError(f"Cannot read a window of {length} from {frame_count} frames")
    last = frame_count - length + 1
    starts = list(range(1, last + 1, length))
    if starts[-1] != last:
        starts.append(last)
    return starts


def aggregate_video(path: Path, starts: list[int], model, device, amp):
    """Decode once. Count tail frames once in the full baseline, twice where windows overlap."""
    length = model.input_frames
    ends = {start + length - 1 for start in starts}
    frames = deque(maxlen=length)
    predictions, means = [], []
    total = None
    capture = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            count += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            if total is None:
                total = np.zeros_like(gray, dtype=np.float64)
            total += gray
            frames.append(gray)
            if count not in ends:
                continue
            window = torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0).unsqueeze(1)
            means.append(window.mean(dim=0)[0].numpy())
            predictions.append(predict(model, window, device, amp)[0, 0].cpu().numpy())
    finally:
        capture.release()
    if total is None or count != max(ends) or len(predictions) != len(starts):
        raise ValueError(f"Frame count mismatch for {path}: expected {max(ends)}, decoded {count}")
    return {
        "model": np.mean(predictions, axis=0, dtype=np.float64).astype(np.float32),
        "model_median": np.median(np.stack(predictions), axis=0, overwrite_input=True),
        "baseline_window": np.mean(means, axis=0, dtype=np.float64).astype(np.float32),
        "baseline_window_median": np.median(np.stack(means), axis=0, overwrite_input=True),
        "baseline_full": (total / (255.0 * count)).astype(np.float32),
    }


def test1_rows(args, config, root, model, device, loss_fn, output):
    test_root = args.test_root or root / "test1"
    targets = args.targets_root or REFERENCE
    table = load_target_table(targets / config["data"]["target_table"])
    for group in args.groups:
        for video_id in args.video_ids:
            path = test_root / group / str(video_id) / f"{video_id}.mp4"
            state = target_state_for_video_id(video_id)
            entry = table[(config["data"]["setup_id"], state)]
            target = (
                load_grayscale_image(targets / entry["target_image_path"]).unsqueeze(0).to(device)
            )
            slope = torch.tensor([float(entry["target_s"])], device=device)
            center = torch.tensor(
                [[float(entry[k]) for k in ("target_center_x", "target_center_y")]], device=device
            )
            meta = probe_video(path)
            if (meta.height, meta.width) != target.shape[-2:]:
                raise ValueError(f"Video/target size mismatch for {path}")
            starts = window_starts(meta.frame_count, model.input_frames)
            arrays = aggregate_video(path, starts, model, device, args.amp)
            row = dict(
                group_id=group,
                video_id=video_id,
                target_state_id=state,
                has_crystal=str(has_crystal_for_video_id(video_id)).lower(),
                noise_group=noise_group_for_video_id(video_id),
                frame_count=meta.frame_count,
                window_count=len(starts),
            )
            for key, array in arrays.items():
                image = torch.from_numpy(array)[None, None].to(device)
                scores = image_metrics(image, target, slope, center, loss_fn)
                row.update({f"{key}_{k}": value for k, value in scores.items()})
                if args.save_images:
                    save_grayscale_tensor(image, output / group / str(video_id) / f"{key}.png")
            yield row


def window_rows(args, config, root, model, device, loss_fn, output):
    key = "manifest_train_val" if args.split == "val" else "manifest_test"
    manifest = args.manifest or root / config["data"][key]
    data = ManifestVideoDataset(manifest, datasets_root=root, split=args.split)
    for item in data:
        video = item["video"]
        result = predict(model, video, device, args.amp)
        baseline = video.to(device).mean(dim=0, keepdim=True)
        target = item["target"].unsqueeze(0).to(device)
        slope = item["target_s"].reshape(1).to(device)
        center = item["target_center"].unsqueeze(0).to(device)
        row = {
            k: item[k]
            for k in (
                "sample_id",
                "split",
                "video_state_id",
                "target_state_id",
                "noise_group",
                "frame_window_start",
            )
        }
        for key, image in (("model", result), ("baseline_window", baseline)):
            scores = image_metrics(image, target, slope, center, loss_fn)
            row.update({f"{key}_{k}": value for k, value in scores.items()})
            if args.save_images:
                save_grayscale_tensor(image, output / f"{Path(item['sample_id']).name}_{key}.png")
        yield row


def summarize(rows: list[dict]) -> dict:
    if not rows:
        raise ValueError("Empty evaluation split")
    summary = {"count": len(rows), "mean": {}, "wins": {}}
    for key in rows[0]:
        if key.startswith(("model_", "baseline_")) and "_vs_" not in key and "_minus_" not in key:
            summary["mean"][key] = fmean(float(row[key]) for row in rows)
    for key in METRICS:
        direction = 1 if key == "ssim" else -1
        summary["wins"][key] = sum(
            direction * (float(row[f"model_{key}"]) - float(row[f"baseline_window_{key}"])) > 0
            for row in rows
        )
    return summary


@torch.inference_mode()
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=TRAIN_CONFIG)
    parser.add_argument("--checkpoint", type=Path, default=WEIGHTS)
    parser.add_argument("--datasets-root", type=Path)
    parser.add_argument("--output-dir", type=Path, help="New directory, must not already exist")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--amp", choices=["bf16", "off"], default="bf16")
    parser.add_argument("--split", required=True, choices=["val", "test", "test1"])
    parser.add_argument("--manifest", type=Path, help="Optional manifest override for val/test")
    parser.add_argument("--save-images", action="store_true")
    group = parser.add_argument_group("test1 only")
    group.add_argument("--test-root", type=Path, help="Folder containing n1 through n4")
    group.add_argument("--targets-root", type=Path, help="Default: released fitted targets")
    group.add_argument("--groups", nargs="+", choices=["n1", "n2", "n3", "n4"])
    group.add_argument("--video-ids", type=int, nargs="+", choices=range(1, 23))
    args = parser.parse_args(argv)
    if args.split == "test1":
        if args.manifest:
            parser.error("test1 uses full recordings and does not accept --manifest")
        args.groups = sorted(set(args.groups or ["n1", "n2", "n3", "n4"]))
        args.video_ids = sorted(set(args.video_ids or range(1, 23)))
    elif any((args.test_root, args.targets_root, args.groups, args.video_ids)):
        parser.error("test1-only options require --split test1")
    config = load_config(args.config)
    root = args.datasets_root or resolve_datasets_root(config)
    device = choose_device(args.device)
    model, metadata = load_model(config, args.checkpoint, device)
    loss_fn = MZCompositeLoss(config).to(device).eval()
    if args.output_dir:
        output = args.output_dir
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = next_run_dir(
            resolve_runs_root(config), pattern="eval_" + args.split + "_{index:04d}"
        )
    print(f"Evaluation: {args.split} on {device} -> {output}", flush=True)
    generate = test1_rows if args.split == "test1" else window_rows
    rows = []
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as fh:
        for index, row in enumerate(
            generate(args, config, root, model, device, loss_fn, output), 1
        ):
            if index == 1:
                writer = csv.DictWriter(fh, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            fh.flush()
            rows.append(row)
            print(
                f"{index} {row.get('group_id', args.split)} "
                f"v{row.get('video_id', row.get('video_state_id'))} "
                f"MAE={row['model_mae']:.6f} FFT={row['model_FFT_err']:.6f}",
                flush=True,
            )
    summary = summarize(rows)
    summary.update(
        metadata,
        split=args.split,
        device=str(device),
        amp=args.amp if device.type == "cuda" else "off",
    )
    text = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
