"""Audit the released model, sample order, curriculum, selection and numerical results."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch

from .config import REFERENCE, TRAIN_CONFIG, WEIGHTS, load_config
from .data.particle_solution_manifest import noise_group_for_video_id, target_state_for_video_id
from .data.targets import load_target_table
from .datasets.manifest_video import validate_rows
from .datasets.samplers import build_noise_group_sampler
from .evaluation.evaluate import METRICS, summarize, window_starts
from .io.checksums import sha256
from .io.images import load_grayscale_image
from .models import build_model
from .training.checkpoints import load_checkpoint
from .training.schedule import (
    EarlyStopper,
    build_scheduler,
    expand_phases,
    monitor_value,
    ramp_complete,
    weight_columns,
    weights_for_epoch,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksums(path):
    return {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in path.read_text(encoding="utf-8").splitlines()
        )
    }


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_manifests(config):
    cfg = config["data"]
    rows = read_csv(REFERENCE / cfg["manifest_train_val"]) + read_csv(
        REFERENCE / cfg["manifest_test"]
    )
    validate_rows(rows)
    require(
        Counter(r["split"] for r in rows) == {"train": 154, "val": 44, "test": 22},
        "Unexpected split counts",
    )
    table = load_target_table(REFERENCE / cfg["target_table"])
    for video_id in cfg["video_ids"]:
        video_rows = [r for r in rows if int(r["video_state_id"]) == video_id]
        for split, starts in cfg["windows"]["split_frame_window_starts"].items():
            recorded = [int(r["frame_window_start"]) for r in video_rows if r["split"] == split]
            require(recorded == starts, f"Window mismatch: video {video_id}, {split}")
        for row in video_rows:
            target = table[(cfg["setup_id"], int(row["target_state_id"]))]
            for key in ("target_image_path", "target_s", "target_center_x", "target_center_y"):
                require(row[key] == target[key], f"Target mismatch for {row['sample_id']}: {key}")
    return [row for row in rows if row["split"] == "train"]


def verify_loss_totals(row, config):
    """Reconstruct the logged train and validation means from the individual terms."""
    inner = config["physics"]["inner_fft_periodic"]
    for prefix in ("train_", "val_"):
        value = float(row["alpha"]) * float(row[prefix + "pixel"])
        value += float(row["gamma"]) * float(row[prefix + "fft"])
        value += float(row["nonradial_stain_weight"]) * float(row[prefix + "nonradial_stain"])
        for name in ("periodic", "sector_periodic", "inner_fft_periodic"):
            subtotal = 0.0
            for term in ("peak", "spread", "leakage"):
                key = f"{name}_{term}"
                weight = (
                    inner[term + "_weight"]
                    if name == "inner_fft_periodic"
                    else float(row[key + "_weight"])
                )
                subtotal += weight * float(row[prefix + key])
            require(
                abs(subtotal - float(row[prefix + name])) < 1e-7,
                f"Inconsistent {prefix}{name} at epoch {row['epoch']}",
            )
            if name == "inner_fft_periodic":
                subtotal *= float(row["inner_fft_periodic_weight"])
            value += subtotal
        require(
            abs(value - float(row[prefix + "loss"])) < 1e-7,
            f"Inconsistent {prefix}loss at epoch {row['epoch']}",
        )


def verify_schedule(config, metadata, training_rows):
    log = read_csv(REFERENCE / "results/training.csv")
    digest = hashlib.sha256()
    offset = 0
    for name, phase in expand_phases(config):
        history = log[offset : offset + phase["epochs"]]
        require(len(history) == phase["epochs"], f"Incomplete phase {name}")
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(()))], lr=phase["lr"])
        scheduler = build_scheduler(config, name, optimizer)
        stopper = EarlyStopper(phase)
        for i, row in enumerate(history):
            epoch = offset + i + 1
            verify_loss_totals(row, config)
            require(row["phase"] == name and int(row["epoch"]) == epoch, f"Wrong phase at {epoch}")
            expected = weight_columns(weights_for_epoch(config, phase, i))
            expected["lr"] = optimizer.param_groups[0]["lr"]
            expected["val_metric"] = monitor_value(row, phase)
            for key, value in expected.items():
                require(
                    math.isclose(float(row[key]), value, abs_tol=1e-12, rel_tol=0),
                    f"Schedule differs at epoch {epoch} for {key}",
                )
            require(
                not stopper.update(i + 1, expected["val_metric"]) or i + 1 == len(history),
                f"Unexpected early stop at {epoch}",
            )
            if scheduler:
                scheduler.step(expected["val_metric"])
            sampler = build_noise_group_sampler(
                training_rows, phase, config["seed"]["dataloader"], i
            )
            for index in sampler:
                digest.update((training_rows[index]["sample_id"] + "\n").encode("ascii"))
        eligible = history[ramp_complete(phase) - 1 :]
        after_ramp = min(eligible, key=lambda r: float(r["val_metric"]))
        by_metric = min(history, key=lambda r: float(r["val_metric"]))
        by_image = min(history, key=lambda r: (float(r["model_MAE"]), -float(r["model_SSIM"])))
        selection = dict(
            after_ramp_best=int(after_ramp["epoch"]),
            best_image=int(by_image["epoch"]),
            best_phase_metric=int(by_metric["epoch"]),
            last=int(history[-1]["epoch"]),
        )
        require(selection == metadata["selection"][name], f"Checkpoint selection differs in {name}")
        print(f"{name}: {len(history)} epochs, selected {selection['after_ramp_best']}")
        offset += len(history)
    require(offset == len(log) == 26, "Expected 26 logged epochs")
    require(digest.hexdigest() == metadata["sample_order_sha256"], "Sampling order differs")


def verify_internal(config):
    final = read_csv(REFERENCE / "results/training.csv")[-1]
    for split, key in (("val", "manifest_train_val"), ("test", "manifest_test")):
        manifest = read_csv(REFERENCE / config["data"][key])
        expected = [r for r in manifest if r["split"] == split]
        rows = read_csv(REFERENCE / "results" / f"{split}.csv")
        require(len(rows) == len(expected), f"Unexpected {split} count")
        for ref, row in zip(expected, rows, strict=True):
            for field in (
                "sample_id",
                "split",
                "video_state_id",
                "target_state_id",
                "noise_group",
                "frame_window_start",
            ):
                require(ref[field] == row[field], f"Unexpected {split} metadata in {field}")
        stats = summarize(rows)
        print(f"{split} | windows={len(rows)} | model vs. window mean")
        for metric in METRICS:
            model, base = (stats["mean"][p + metric] for p in ("model_", "baseline_window_"))
            require(math.isfinite(model) and math.isfinite(base), f"Invalid {split} average")
            print(f"  {metric}: {model:.6f} vs {base:.6f} | wins={stats['wins'][metric]}")
            if split == "val":
                name = metric.upper() if metric in ("mae", "ssim") else metric
                for prefix, value in (("model_", model), ("baseline_", base)):
                    require(
                        abs(float(final[prefix + name]) - value) <= 1e-5,
                        f"Validation mean differs from training log: {prefix}{name}",
                    )


def verify_external():
    rows = read_csv(REFERENCE / "results/test1.csv")
    cases = {(r["group_id"], int(r["video_id"])) for r in rows}
    require(
        len(rows) == 88 and cases == {(f"n{n}", i) for n in range(1, 5) for i in range(1, 23)},
        "Incomplete set of test1 recordings",
    )
    for row in rows:
        video = int(row["video_id"])
        state = target_state_for_video_id(video)
        require(
            int(row["target_state_id"]) == state
            and row["has_crystal"] == str(state == 2).lower()
            and row["noise_group"] == noise_group_for_video_id(video),
            "Unexpected crystal state or noise group in test1",
        )
        require(
            int(row["window_count"]) == len(window_starts(int(row["frame_count"]))),
            "Unexpected test1 window count",
        )
    require(sum(int(r["window_count"]) for r in rows) == 4928, "Unexpected total test1 windows")
    for state in ("all", "1", "2"):
        subset = [r for r in rows if state == "all" or r["target_state_id"] == state]
        stats = summarize(subset)
        print(f"test1 {state} | videos={stats['count']} | model vs. window mean")
        for key in METRICS:
            value, base = (stats["mean"][prefix + key] for prefix in ("model_", "baseline_window_"))
            print(f"  {key}: {value:.6f} vs {base:.6f} | wins={stats['wins'][key]}")


def verify_recordings(root: Path, kind: str):
    hashes = checksums(REFERENCE / "recordings.sha256")
    selected = {
        name.split("/", 1)[1]: value
        for name, value in hashes.items()
        if name.startswith(kind + "/")
    }
    require(len(selected) == (22 if kind == "new" else 88), "Incomplete video checksum list")
    for name, digest in selected.items():
        require(sha256(root / name) == digest, f"Recording differs: {name}")
    print(f"Matched {len(selected)} recordings in {root}")


def verify_prepared(root, config):
    verify_recordings(root / "raw/real/setup_01", "new")
    for key in ("manifest_train_val", "manifest_test", "target_table"):
        rel = config["data"][key]
        require(
            read_csv(root / rel) == read_csv(REFERENCE / rel),
            f"Metadata differs from fitted reference: {rel}. For exact targets use --targets reference.",
        )
    for path in (REFERENCE / "derived/real/setup_01").glob("*_ideal.png"):
        image = load_grayscale_image(root / path.relative_to(REFERENCE))
        require(
            torch.equal(image, load_grayscale_image(path)), f"Target pixels changed: {path.name}"
        )
    for path in (REFERENCE / "derived/real/setup_01").glob("*_ideal_rings.csv"):
        require(
            read_csv(root / path.relative_to(REFERENCE)) == read_csv(path),
            f"Ring measurements changed: {path.name}",
        )
    print("Matched both fitted targets and all 220 manifest rows")


def compare_evaluation(folder, atol):
    info = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    split = info["split"]
    require(split in ("test", "val", "test1"), "Unknown evaluation split")
    ref = read_csv(REFERENCE / "results" / f"{split}.csv")
    actual = read_csv(folder / "metrics.csv")
    require(math.isfinite(atol) and atol >= 0, "Expected a finite, nonnegative tolerance")
    require(len(ref) == len(actual), f"Expected {len(ref)} rows for {split}, got {len(actual)}")
    require(info["count"] == len(actual), "Inconsistent evaluation summary count")
    summary = summarize(actual)
    require(
        summary["wins"] == info["wins"] and summary["mean"] == info["mean"],
        "Summary statistics do not match metrics.csv",
    )
    largest = 0.0
    for expected, found in zip(ref, actual, strict=True):
        for key, value in expected.items():
            if key.startswith(("model_", "baseline_")):
                delta = abs(float(found[key]) - float(value))
                require(math.isfinite(delta), f"Non-finite difference in {key}")
                largest = max(largest, delta)
            else:
                require(
                    found[key] == value, f"Mismatched {key} for {split}: {found[key]} vs {value}"
                )
    print(f"{split}: compared {len(actual)} rows, maximum absolute difference {largest:.8g}")
    require(
        largest <= atol, f"Evaluation differs by more than {atol}. Check device, AMP and targets."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Check original training files in new/")
    parser.add_argument(
        "--sample-order", type=Path, help="Compare logs/sample_order.txt with all 4,004 draws"
    )
    parser.add_argument("--test-root", type=Path, help="Check files in test1/")
    parser.add_argument(
        "--prepared-root", type=Path, help="Check prepared inputs, targets and manifests"
    )
    parser.add_argument(
        "--original-checkpoint", type=Path, help="Compare tensors with the original D file"
    )
    parser.add_argument(
        "--evaluation",
        type=Path,
        action="append",
        default=[],
        help="Compare a full evaluation directory against reference scores",
    )
    parser.add_argument(
        "--atol", type=float, default=1e-5, help="Absolute tolerance for --evaluation"
    )
    args = parser.parse_args(argv)
    for name, digest in checksums(REFERENCE / "SHA256SUMS").items():
        require(sha256(REFERENCE / name) == digest, f"SHA-256 mismatch for {name}")
    meta = json.loads((REFERENCE / "experiment.json").read_text(encoding="utf-8"))
    config = load_config(TRAIN_CONFIG)
    model = build_model(config)
    ckpt = load_checkpoint(WEIGHTS, model=model)
    require(
        ckpt["epoch"] == meta["epoch"] and ckpt["phase"] == config["phase_order"][-1],
        "Unexpected checkpoint",
    )
    require(
        len(ckpt["model"]) == meta["state_dict_entries"]
        and sha256(WEIGHTS) == meta["export_sha256"],
        "Wrong state dictionary",
    )
    require(
        sum(p.numel() for p in model.parameters()) == meta["parameters"], "Parameter count differs"
    )
    print(f"Loaded epoch {ckpt['epoch']} ({meta['parameters']} parameters)")
    if args.original_checkpoint:
        require(
            sha256(args.original_checkpoint) == meta["original_sha256"],
            "Unexpected source checkpoint",
        )
        original = torch.load(args.original_checkpoint, map_location="cpu", weights_only=True)[
            "model"
        ]
        require(
            original.keys() == ckpt["model"].keys()
            and all(torch.equal(original[key], ckpt["model"][key]) for key in original),
            "Exported weights differ",
        )
        print(f"Matched all {len(original)} model tensors")
    verify_schedule(config, meta, verify_manifests(config))
    if args.sample_order:
        require(
            sha256(args.sample_order) == meta["sample_order_sha256"],
            "Training sample sequence differs from the original 26-epoch schedule",
        )
        print("Matched all 4,004 training draws")
    verify_internal(config)
    verify_external()
    if args.source:
        verify_recordings(args.source, "new")
    if args.test_root:
        verify_recordings(args.test_root, "test1")
    if args.prepared_root:
        verify_prepared(args.prepared_root, config)
    for folder in args.evaluation:
        compare_evaluation(folder, args.atol)
    print("PASS: requested reference checks")
