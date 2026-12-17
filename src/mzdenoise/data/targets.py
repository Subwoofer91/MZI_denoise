"""Schema of the fitted targets and 1-based video-window manifests."""

import csv
from pathlib import Path

IDEAL_TARGET_FIELDS = [
    "ideal_image_path",
    "center_x_px",
    "center_y_px",
    "s_px2_per_order",
    "width",
    "height",
]

MANIFEST_FIELDS = [
    "sample_id",
    "split",
    "source_type",
    "target_kind",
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
    "source_clean_target_image_path",
    "ideal_rings_csv_path",
    "ideal_phi_rad",
    "ideal_bright_c_px2",
    "ideal_target_s_reference_px2",
    "ideal_target_s_relative_delta",
    "ideal_mean_abs_radius_deviation_px",
    "frame_count",
    "frame_window_start",
    "frame_window_length",
    "window_index",
]


def _parse_setup_state_from_target_path(raw_path: str) -> tuple[str, int]:
    stem = Path(raw_path.replace("\\", "/")).stem
    for suffix in ("_ideal", "_clean_target"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    setup_id, state_id = stem.rsplit("_", 1)
    return setup_id, int(state_id)


def _normalize_ideal_target_row(row: dict[str, str]) -> dict[str, str]:
    setup_id = row.get("setup_id", "")
    target_state = row.get("target_state_id", "")
    if not setup_id or not target_state:
        source_path = row.get("ideal_image_path") or row.get("source_image_path") or ""
        setup_id, parsed_state = _parse_setup_state_from_target_path(source_path)
        target_state = str(parsed_state)
    return {
        "setup_id": setup_id,
        "target_state_id": str(int(target_state)),
        "has_crystal": row.get("has_crystal", ""),
        "target_kind": "ideal",
        "target_image_path": row["ideal_image_path"],
        "target_s": row.get("s_cal_on_ideal_px2_per_order") or row["s_px2_per_order"],
        "target_center_x": row["center_x_px"],
        "target_center_y": row["center_y_px"],
        "target_fft_path": row.get("target_fft_path", ""),
        "central_sha256": row.get("central_sha256", ""),
        "s_cal_sha256": row.get("s_cal_sha256", ""),
        "input_normalization": row.get("input_normalization", "uint8_div_255_to_[0,1]"),
        "target_height": row["height"],
        "target_width": row["width"],
        "spatial_rule": row.get("spatial_rule", "native_size_no_resize_no_pad_or_crop"),
        "source_clean_target_image_path": row.get("source_image_path", ""),
        "ideal_rings_csv_path": row.get("rings_csv_path", ""),
        "ideal_phi_rad": row.get("phi_rad", ""),
        "ideal_bright_c_px2": row.get("bright_c_px2", ""),
        "ideal_target_s_reference_px2": row.get("target_s_reference_px2", ""),
        "ideal_target_s_relative_delta": row.get("target_s_relative_delta", ""),
        "ideal_mean_abs_radius_deviation_px": row.get("mean_abs_radius_deviation_px", ""),
    }


def load_target_table(path: Path) -> dict[tuple[str, int], dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        missing = set(IDEAL_TARGET_FIELDS) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing target fields {sorted(missing)} in {path}")
        table = {}
        for raw in reader:
            row = _normalize_ideal_target_row(raw)
            key = (row["setup_id"], int(row["target_state_id"]))
            if key in table:
                raise ValueError(f"Duplicate target {key} in {path}")
            table[key] = row
    return table
