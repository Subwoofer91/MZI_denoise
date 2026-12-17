from __future__ import annotations

import argparse
import csv
import json
import math
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


METRIC_COLUMNS = (
    "Frame",
    "CenterX",
    "CenterY",
    "CenterFitRMSPx",
    "CenterInlierFraction",
    "SlopePx2PerOrder",
    "InterceptPx2",
    "FitRSquared",
    "FitRmsOrders",
)


@dataclass(frozen=True)
class GeneratorConfig:
    stable_sigma: float = 3.0
    center_sigma: float = 4.0
    min_fit_r_squared: float = 0.995
    max_fit_rms_orders: float = 0.18
    min_center_inlier_fraction: float = 0.42
    max_center_fit_rms_px: float = 5.0
    min_stable_frames: int = 30
    radial_min_px: float = 20.0
    radial_max_px: float = 500.0
    radial_shift_max_px: float = 0.0
    radial_shift_step_px: float = 0.25
    pixel_outlier_sigma: float = 3.0
    pixel_min_sigma: float = 1.0
    chunk_rows: int = 64
    min_intensity_gain: float = 0.5
    max_intensity_gain: float = 2.0
    interpolation: str = "linear"
    max_frames: int | None = None
    keep_temp: bool = False


@dataclass(frozen=True)
class RobustRuleReport:
    column: str
    median: float
    robust_sigma: float
    cutoff: float
    kept: int
    rejected: int


@dataclass(frozen=True)
class FrameDiagnostic:
    frame: int
    center_x: float
    center_y: float
    slope_px2_per_order: float
    intercept_px2: float
    radial_shift_px: float
    radial_correlation: float
    intensity_gain: float
    intensity_bias: float


@dataclass
class MetricsTable:
    rows: list[dict[str, float]]

    @property
    def frames(self) -> np.ndarray:
        return np.asarray([int(row["Frame"]) for row in self.rows], dtype=np.int64)

    def column(self, name: str) -> np.ndarray:
        return np.asarray([row[name] for row in self.rows], dtype=np.float64)

    def subset(self, keep: np.ndarray) -> "MetricsTable":
        return MetricsTable([row for row, flag in zip(self.rows, keep) if flag])


@dataclass(frozen=True)
class RadiusContext:
    center: tuple[float, float]
    height: int
    width: int
    max_radius: int
    mask: np.ndarray
    radius_index_flat: np.ndarray
    radial_counts: np.ndarray
    grid_x: np.ndarray
    grid_y: np.ndarray
    unit_x: np.ndarray
    unit_y: np.ndarray


def finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def robust_sigma(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan")
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))


def read_metrics_csv(path: Path) -> MetricsTable:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Metrics CSV not found: {path}")

    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in METRIC_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"Metrics CSV is missing columns: {', '.join(missing)}")
        for line_number, raw in enumerate(reader, start=2):
            row: dict[str, float] = {}
            try:
                row["Frame"] = float(int(float(raw["Frame"])))
                for column in METRIC_COLUMNS[1:]:
                    row[column] = float(raw[column])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid numeric value in {path} line {line_number}"
                ) from error
            rows.append(row)

    if not rows:
        raise ValueError(f"Metrics CSV has no rows: {path}")
    return MetricsTable(rows)


def infer_metrics_csv(video_path: Path) -> Path | None:
    resolved = video_path.expanduser().resolve()
    parts = resolved.parts
    lowered = [part.lower() for part in parts]
    for index in range(len(parts) - 3):
        if lowered[index] == "raw" and lowered[index + 1] == "real":
            dataset_root = Path(*parts[:index])
            setup = parts[index + 2]
            state = parts[index + 3]
            candidate = dataset_root / "derived" / "real" / setup / f"{state}.csv"
            if candidate.is_file():
                return candidate
    return None


def read_frame_list(path: Path | None) -> set[int] | None:
    if path is None:
        return None
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Frame-list file not found: {path}")

    frames: set[int] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        sample = handle.read(2048)
        handle.seek(0)
        has_header = "Frame" in sample.splitlines()[0] if sample.splitlines() else False
        if has_header:
            reader = csv.DictReader(handle)
            if "Frame" not in (reader.fieldnames or []):
                raise ValueError(f"Frame-list CSV must contain a Frame column: {path}")
            for row in reader:
                frames.add(int(float(row["Frame"])))
        else:
            for line in handle:
                text = line.strip()
                if text:
                    frames.add(int(float(text.split(",")[0])))
    if not frames:
        raise ValueError(f"Frame-list file contains no frame numbers: {path}")
    return frames


def robust_column_mask(
    values: np.ndarray,
    base_mask: np.ndarray,
    sigma_multiplier: float,
    minimum_cutoff: float,
    column: str,
) -> tuple[np.ndarray, RobustRuleReport]:
    selected = values[base_mask]
    selected = selected[np.isfinite(selected)]
    if selected.size == 0:
        raise ValueError(f"No finite values available for robust filtering: {column}")

    median = float(np.median(selected))
    spread = robust_sigma(selected)
    if not math.isfinite(spread) or spread <= 1e-12:
        fallback = float(np.std(selected))
        spread = fallback if fallback > 1e-12 else minimum_cutoff / max(sigma_multiplier, 1.0)
    cutoff = max(float(sigma_multiplier * spread), float(minimum_cutoff))
    keep = base_mask & np.isfinite(values) & (np.abs(values - median) <= cutoff)
    report = RobustRuleReport(
        column=column,
        median=median,
        robust_sigma=float(spread),
        cutoff=float(cutoff),
        kept=int(np.count_nonzero(keep)),
        rejected=int(np.count_nonzero(base_mask) - np.count_nonzero(keep)),
    )
    return keep, report


def select_stable_rows(
    metrics: MetricsTable,
    cfg: GeneratorConfig,
    frame_subset: set[int] | None,
) -> tuple[MetricsTable, dict[str, Any]]:
    frames = metrics.frames
    base = np.ones(frames.shape, dtype=bool)
    if frame_subset is not None:
        base &= np.isin(frames, np.fromiter(frame_subset, dtype=np.int64))

    for column in METRIC_COLUMNS:
        base &= np.isfinite(metrics.column(column))

    base &= metrics.column("FitRSquared") >= cfg.min_fit_r_squared
    base &= metrics.column("FitRmsOrders") <= cfg.max_fit_rms_orders
    base &= metrics.column("CenterInlierFraction") >= cfg.min_center_inlier_fraction
    base &= metrics.column("CenterFitRMSPx") <= cfg.max_center_fit_rms_px

    reports: list[RobustRuleReport] = []
    slope_mask, report = robust_column_mask(
        metrics.column("SlopePx2PerOrder"),
        base,
        cfg.stable_sigma,
        minimum_cutoff=5.0,
        column="SlopePx2PerOrder",
    )
    reports.append(report)
    center_x_mask, report = robust_column_mask(
        metrics.column("CenterX"),
        slope_mask,
        cfg.center_sigma,
        minimum_cutoff=0.5,
        column="CenterX",
    )
    reports.append(report)
    center_y_mask, report = robust_column_mask(
        metrics.column("CenterY"),
        center_x_mask,
        cfg.center_sigma,
        minimum_cutoff=0.5,
        column="CenterY",
    )
    reports.append(report)

    stable_mask = center_y_mask
    if cfg.max_frames is not None:
        stable_positions = np.flatnonzero(stable_mask)
        stable_mask[stable_positions[cfg.max_frames :]] = False

    stable = metrics.subset(stable_mask)
    if len(stable.rows) < cfg.min_stable_frames:
        raise ValueError(
            "Too few stable frames after filtering: "
            f"{len(stable.rows)} < {cfg.min_stable_frames}"
        )

    report_payload = {
        "total_metric_rows": int(frames.size),
        "candidate_rows_after_quality_filters": int(np.count_nonzero(base)),
        "stable_rows": len(stable.rows),
        "robust_rules": [asdict(item) for item in reports],
    }
    return stable, report_payload


def open_video(path: Path) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    return capture


def video_properties(path: Path) -> tuple[int, int, int, float]:
    capture = open_video(path)
    try:
        frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"Video has invalid dimensions: {path}")
    return frame_count, width, height, fps


def read_video_frame(path: Path, frame_number: int) -> np.ndarray:
    capture = open_video(path)
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_number - 1))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise ValueError(f"Could not read frame {frame_number} from {path}")
    return gray_float(frame)


def gray_float(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 3:
        if frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame.astype(np.float32, copy=False)


def make_radius_context(
    height: int,
    width: int,
    center: tuple[float, float],
    requested_max_radius: float,
) -> RadiusContext:
    center_x, center_y = center
    max_radius = int(
        math.floor(
            min(
                requested_max_radius,
                center_x - 1.0,
                center_y - 1.0,
                width - center_x - 3.0,
                height - center_y - 3.0,
            )
        )
    )
    if max_radius < 32:
        raise ValueError(f"Usable radial range is too small: {max_radius}px")

    yy, xx = np.indices((height, width), dtype=np.float32)
    rel_x = xx - np.float32(center_x)
    rel_y = yy - np.float32(center_y)
    radius = np.sqrt(rel_x * rel_x + rel_y * rel_y, dtype=np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        unit_x = np.divide(rel_x, radius, out=np.zeros_like(rel_x), where=radius > 0)
        unit_y = np.divide(rel_y, radius, out=np.zeros_like(rel_y), where=radius > 0)

    radius_index = np.rint(radius).astype(np.int32, copy=False)
    mask = radius_index <= max_radius
    radius_index_flat = radius_index[mask].ravel()
    counts = np.bincount(radius_index_flat, minlength=max_radius + 1).astype(np.float32)
    counts[counts == 0] = np.nan

    return RadiusContext(
        center=(float(center_x), float(center_y)),
        height=height,
        width=width,
        max_radius=max_radius,
        mask=mask,
        radius_index_flat=radius_index_flat,
        radial_counts=counts,
        grid_x=xx,
        grid_y=yy,
        unit_x=unit_x,
        unit_y=unit_y,
    )


def radial_profile(frame: np.ndarray, ctx: RadiusContext) -> np.ndarray:
    sums = np.bincount(
        ctx.radius_index_flat,
        weights=frame[ctx.mask].ravel(),
        minlength=ctx.max_radius + 1,
    ).astype(np.float32)
    profile = sums / ctx.radial_counts
    missing = ~np.isfinite(profile)
    if np.any(missing):
        known = np.flatnonzero(~missing)
        if known.size:
            profile[missing] = np.interp(np.flatnonzero(missing), known, profile[known])
        else:
            profile[missing] = 0.0
    return profile


def translate_to_center(
    frame: np.ndarray,
    source_center: tuple[float, float],
    target_center: tuple[float, float],
    interpolation: int,
) -> np.ndarray:
    shift_x = float(target_center[0] - source_center[0])
    shift_y = float(target_center[1] - source_center[1])
    transform = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]], dtype=np.float32)
    return cv2.warpAffine(
        frame,
        transform,
        (frame.shape[1], frame.shape[0]),
        flags=interpolation,
        borderMode=cv2.BORDER_REFLECT101,
    )


def normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
    valid = np.isfinite(a) & np.isfinite(b)
    if np.count_nonzero(valid) < 16:
        return float("-inf")
    aa = a[valid].astype(np.float64)
    bb = b[valid].astype(np.float64)
    aa -= np.mean(aa)
    bb -= np.mean(bb)
    denom = math.sqrt(float(np.sum(aa * aa) * np.sum(bb * bb)))
    if denom <= 1e-12:
        return float("-inf")
    return float(np.sum(aa * bb) / denom)


def estimate_radial_shift(
    profile: np.ndarray,
    reference_profile: np.ndarray,
    min_radius: float,
    max_radius: float,
    max_shift: float,
    step: float,
) -> tuple[float, float]:
    radius = np.arange(
        max(0, int(math.ceil(min_radius + max_shift))),
        min(len(profile), int(math.floor(max_radius - max_shift))) + 1,
        dtype=np.float32,
    )
    if radius.size < 32:
        return 0.0, float("nan")

    ref = np.interp(radius, np.arange(reference_profile.size), reference_profile)
    shift_values = np.arange(-max_shift, max_shift + step * 0.5, step, dtype=np.float32)
    correlations = np.empty(shift_values.size, dtype=np.float64)
    source_axis = np.arange(profile.size, dtype=np.float32)
    for index, shift in enumerate(shift_values):
        shifted = np.interp(radius + shift, source_axis, profile)
        correlations[index] = normalized_correlation(shifted, ref)

    best_index = int(np.nanargmax(correlations))
    best_shift = float(shift_values[best_index])
    best_corr = float(correlations[best_index])
    if 0 < best_index < len(correlations) - 1:
        left = correlations[best_index - 1]
        middle = correlations[best_index]
        right = correlations[best_index + 1]
        denominator = left - 2.0 * middle + right
        if denominator < -1e-12:
            offset = 0.5 * (left - right) / denominator
            best_shift += float(np.clip(offset, -1.0, 1.0) * step)
    return best_shift, best_corr


def radial_shift_frame(
    frame: np.ndarray,
    ctx: RadiusContext,
    shift_px: float,
    interpolation: int,
) -> np.ndarray:
    if abs(shift_px) < 0.025:
        return frame
    map_x = ctx.grid_x + ctx.unit_x * np.float32(shift_px)
    map_y = ctx.grid_y + ctx.unit_y * np.float32(shift_px)
    return cv2.remap(
        frame,
        map_x,
        map_y,
        interpolation=interpolation,
        borderMode=cv2.BORDER_REFLECT101,
    )


def intensity_stats(frame: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    values = frame[mask].astype(np.float64)
    return float(np.mean(values)), float(np.std(values))


def normalize_intensity(
    frame: np.ndarray,
    mask: np.ndarray,
    reference_mean: float,
    reference_std: float,
    cfg: GeneratorConfig,
) -> tuple[np.ndarray, float, float]:
    mean, std = intensity_stats(frame, mask)
    if not math.isfinite(std) or std <= 1e-6:
        gain = 1.0
    else:
        gain = reference_std / std
    gain = float(np.clip(gain, cfg.min_intensity_gain, cfg.max_intensity_gain))
    bias = float(reference_mean - gain * mean)
    return frame * np.float32(gain) + np.float32(bias), gain, bias


def write_gray_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", clipped)
    if not ok:
        raise ValueError(f"Could not encode PNG: {path}")
    encoded.tofile(str(path))


def interpolation_flag(name: str) -> int:
    if name == "nearest":
        return cv2.INTER_NEAREST
    if name == "cubic":
        return cv2.INTER_CUBIC
    return cv2.INTER_LINEAR


def choose_anchor_row(stable: MetricsTable) -> dict[str, float]:
    slopes = stable.column("SlopePx2PerOrder")
    fit_rms = stable.column("FitRmsOrders")
    center_rms = stable.column("CenterFitRMSPx")
    slope_median = float(np.median(slopes))
    slope_scale = max(robust_sigma(slopes), 1.0)
    score = np.abs(slopes - slope_median) / slope_scale
    score += fit_rms / max(float(np.median(fit_rms)), 1e-6)
    score += center_rms / max(float(np.median(center_rms)), 1e-6)
    return stable.rows[int(np.argmin(score))]


def iter_selected_video_frames(
    video_path: Path,
    selected_frames: Iterable[int],
) -> Iterable[tuple[int, np.ndarray]]:
    targets = sorted(set(int(frame) for frame in selected_frames))
    if not targets:
        return
    target_set = set(targets)
    capture = open_video(video_path)
    try:
        current = 0
        last_target = targets[-1]
        while current < last_target:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            current += 1
            if current in target_set:
                yield current, gray_float(frame)
    finally:
        capture.release()


def fuse_registered_stack(
    memmap_path: Path,
    frame_count: int,
    height: int,
    width: int,
    cfg: GeneratorConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    stack = np.memmap(
        memmap_path,
        mode="r",
        dtype=np.uint8,
        shape=(frame_count, height, width),
    )
    output = np.empty((height, width), dtype=np.float32)
    valid_total = 0
    pixel_total = 0
    for row0 in range(0, height, cfg.chunk_rows):
        row1 = min(height, row0 + cfg.chunk_rows)
        block = stack[:, row0:row1, :].astype(np.float32)
        median = np.median(block, axis=0)
        mad = 1.4826 * np.median(np.abs(block - median), axis=0)
        cutoff = np.maximum(cfg.pixel_outlier_sigma * mad, cfg.pixel_min_sigma)
        keep = np.abs(block - median) <= cutoff
        counts = np.count_nonzero(keep, axis=0)
        summed = np.sum(np.where(keep, block, 0.0), axis=0)
        fused = np.divide(
            summed,
            counts,
            out=median.astype(np.float32),
            where=counts > 0,
        )
        output[row0:row1, :] = fused
        valid_total += int(np.sum(counts))
        pixel_total += int(counts.size * frame_count)
    del stack
    report = {
        "mean_pixel_observation_keep_fraction": (
            valid_total / pixel_total if pixel_total else float("nan")
        )
    }
    return output, report


def generate_pseudo_clean_target(
    video_path: Path,
    output_path: Path,
    metrics_csv: Path | None,
    frame_list_csv: Path | None,
    report_json: Path | None,
    diagnostics_csv: Path | None,
    temp_dir: Path | None,
    cfg: GeneratorConfig,
    overwrite: bool,
) -> dict[str, Any]:
    video_path = video_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Output already exists, pass --overwrite: {output_path}")

    if metrics_csv is None:
        metrics_csv = infer_metrics_csv(video_path)
    if metrics_csv is None:
        raise ValueError(
            "Could not infer metrics CSV from the video path. "
            "Pass --metrics-csv explicitly."
        )
    metrics_csv = metrics_csv.expanduser().resolve()

    frame_subset = read_frame_list(frame_list_csv)
    metrics = read_metrics_csv(metrics_csv)
    stable, stability_report = select_stable_rows(metrics, cfg, frame_subset)
    frame_count_video, width, height, fps = video_properties(video_path)

    reference_center = (
        float(np.median(stable.column("CenterX"))),
        float(np.median(stable.column("CenterY"))),
    )
    reference_slope = float(np.median(stable.column("SlopePx2PerOrder")))
    reference_intercept = float(np.median(stable.column("InterceptPx2")))
    interpolation = interpolation_flag(cfg.interpolation)

    anchor = choose_anchor_row(stable)
    anchor_frame = read_video_frame(video_path, int(anchor["Frame"]))
    anchor_registered = translate_to_center(
        anchor_frame,
        (anchor["CenterX"], anchor["CenterY"]),
        reference_center,
        interpolation,
    )
    ctx = make_radius_context(height, width, reference_center, cfg.radial_max_px)
    reference_profile = radial_profile(anchor_registered, ctx)
    reference_mean, reference_std = intensity_stats(anchor_registered, ctx.mask)

    temp_root = temp_dir.expanduser().resolve() if temp_dir else output_path.parent
    temp_root.mkdir(parents=True, exist_ok=True)
    temp_file = Path(
        tempfile.mktemp(
            prefix=f".{output_path.stem}.registered.",
            suffix=".uint8.dat",
            dir=str(temp_root),
        )
    )

    frame_to_row = {int(row["Frame"]): row for row in stable.rows}
    requested_frames = sorted(frame_to_row)
    expected_count = len(requested_frames)
    stack = np.memmap(
        temp_file,
        mode="w+",
        dtype=np.uint8,
        shape=(expected_count, height, width),
    )

    diagnostics: list[FrameDiagnostic] = []
    processed_frames: list[int] = []
    write_index = 0
    try:
        for frame_number, frame in iter_selected_video_frames(video_path, requested_frames):
            row = frame_to_row[frame_number]
            registered = translate_to_center(
                frame,
                (row["CenterX"], row["CenterY"]),
                reference_center,
                interpolation,
            )
            profile = radial_profile(registered, ctx)
            shift_px, correlation = estimate_radial_shift(
                profile,
                reference_profile,
                cfg.radial_min_px,
                ctx.max_radius,
                cfg.radial_shift_max_px,
                cfg.radial_shift_step_px,
            )
            registered = radial_shift_frame(registered, ctx, shift_px, interpolation)
            registered, gain, bias = normalize_intensity(
                registered,
                ctx.mask,
                reference_mean,
                reference_std,
                cfg,
            )
            stack[write_index, :, :] = np.clip(np.rint(registered), 0, 255).astype(
                np.uint8
            )
            diagnostics.append(
                FrameDiagnostic(
                    frame=frame_number,
                    center_x=float(row["CenterX"]),
                    center_y=float(row["CenterY"]),
                    slope_px2_per_order=float(row["SlopePx2PerOrder"]),
                    intercept_px2=float(row["InterceptPx2"]),
                    radial_shift_px=float(shift_px),
                    radial_correlation=float(correlation),
                    intensity_gain=float(gain),
                    intensity_bias=float(bias),
                )
            )
            processed_frames.append(frame_number)
            write_index += 1
        stack.flush()
        del stack

        if write_index < cfg.min_stable_frames:
            raise ValueError(
                f"Only {write_index} stable frames were read from the video; "
                f"need at least {cfg.min_stable_frames}"
            )

        fused, fusion_report = fuse_registered_stack(
            temp_file,
            write_index,
            height,
            width,
            cfg,
        )
        write_gray_png(output_path, fused)
    finally:
        if not cfg.keep_temp and temp_file.exists():
            temp_file.unlink()

    if diagnostics_csv is not None:
        diagnostics_csv = diagnostics_csv.expanduser().resolve()
        diagnostics_csv.parent.mkdir(parents=True, exist_ok=True)
        with diagnostics_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "Frame",
                    "CenterX",
                    "CenterY",
                    "SlopePx2PerOrder",
                    "InterceptPx2",
                    "RadialShiftPx",
                    "RadialCorrelation",
                    "IntensityGain",
                    "IntensityBias",
                ],
            )
            writer.writeheader()
            for row in diagnostics:
                writer.writerow(
                    {
                        "Frame": row.frame,
                        "CenterX": row.center_x,
                        "CenterY": row.center_y,
                        "SlopePx2PerOrder": row.slope_px2_per_order,
                        "InterceptPx2": row.intercept_px2,
                        "RadialShiftPx": row.radial_shift_px,
                        "RadialCorrelation": row.radial_correlation,
                        "IntensityGain": row.intensity_gain,
                        "IntensityBias": row.intensity_bias,
                    }
                )

    radial_shifts = np.asarray([row.radial_shift_px for row in diagnostics])
    radial_corrs = np.asarray([row.radial_correlation for row in diagnostics])
    gains = np.asarray([row.intensity_gain for row in diagnostics])
    payload: dict[str, Any] = {
        "schema_version": 1,
        "video": {
            "path": str(video_path),
            "frame_count": frame_count_video,
            "width": width,
            "height": height,
            "fps": fps,
        },
        "metrics_csv": str(metrics_csv),
        "output": str(output_path),
        "config": asdict(cfg),
        "reference": {
            "center_x": reference_center[0],
            "center_y": reference_center[1],
            "slope_px2_per_order": reference_slope,
            "intercept_px2_median_raw": reference_intercept,
            "anchor_frame": int(anchor["Frame"]),
            "radial_max_px": ctx.max_radius,
        },
        "selection": stability_report,
        "processing": {
            "requested_stable_frames": expected_count,
            "processed_frames": write_index,
            "first_processed_frame": processed_frames[0] if processed_frames else None,
            "last_processed_frame": processed_frames[-1] if processed_frames else None,
        },
        "registration": {
            "radial_shift_mean_px": finite_or_none(np.mean(radial_shifts)),
            "radial_shift_std_px": finite_or_none(np.std(radial_shifts)),
            "radial_shift_min_px": finite_or_none(np.min(radial_shifts)),
            "radial_shift_max_px": finite_or_none(np.max(radial_shifts)),
            "radial_correlation_mean": finite_or_none(np.mean(radial_corrs)),
            "intensity_gain_mean": finite_or_none(np.mean(gains)),
            "intensity_gain_std": finite_or_none(np.std(gains)),
        },
        "fusion": fusion_report,
    }

    if report_json is not None:
        report_json = report_json.expanduser().resolve()
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build a pseudo-clean target image from a clean MZI video using "
            "stable physical-frame selection, registration, normalization, "
            "and robust temporal fusion."
        )
    )
    parser.add_argument("video", type=Path, help="Input clean video")
    parser.add_argument("output", type=Path, help="Output clean_target PNG")
    parser.add_argument("--metrics-csv", type=Path, default=None)
    parser.add_argument("--frame-list-csv", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--diagnostics-csv", type=Path, default=None)
    parser.add_argument("--temp-dir", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--stable-sigma", type=float, default=3.0)
    parser.add_argument("--center-sigma", type=float, default=4.0)
    parser.add_argument("--min-fit-r-squared", type=float, default=0.995)
    parser.add_argument("--max-fit-rms-orders", type=float, default=0.18)
    parser.add_argument("--min-center-inlier-fraction", type=float, default=0.42)
    parser.add_argument("--max-center-fit-rms-px", type=float, default=5.0)
    parser.add_argument("--min-stable-frames", type=int, default=30)
    parser.add_argument("--radial-min-px", type=float, default=20.0)
    parser.add_argument("--radial-max-px", type=float, default=500.0)
    parser.add_argument(
        "--radial-shift-max-px",
        type=float,
        default=0.0,
        help=(
            "Maximum radial remap search. Default 0 keeps the physical S "
            "conservative; set a positive value only when phase-drift alignment "
            "has been separately validated."
        ),
    )
    parser.add_argument("--radial-shift-step-px", type=float, default=0.25)
    parser.add_argument("--pixel-outlier-sigma", type=float, default=3.0)
    parser.add_argument("--pixel-min-sigma", type=float, default=1.0)
    parser.add_argument("--chunk-rows", type=int, default=64)
    parser.add_argument("--min-intensity-gain", type=float, default=0.5)
    parser.add_argument("--max-intensity-gain", type=float, default=2.0)
    parser.add_argument(
        "--interpolation",
        choices=("nearest", "linear", "cubic"),
        default="linear",
    )
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--keep-temp", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = GeneratorConfig(
        stable_sigma=args.stable_sigma,
        center_sigma=args.center_sigma,
        min_fit_r_squared=args.min_fit_r_squared,
        max_fit_rms_orders=args.max_fit_rms_orders,
        min_center_inlier_fraction=args.min_center_inlier_fraction,
        max_center_fit_rms_px=args.max_center_fit_rms_px,
        min_stable_frames=args.min_stable_frames,
        radial_min_px=args.radial_min_px,
        radial_max_px=args.radial_max_px,
        radial_shift_max_px=args.radial_shift_max_px,
        radial_shift_step_px=args.radial_shift_step_px,
        pixel_outlier_sigma=args.pixel_outlier_sigma,
        pixel_min_sigma=args.pixel_min_sigma,
        chunk_rows=args.chunk_rows,
        min_intensity_gain=args.min_intensity_gain,
        max_intensity_gain=args.max_intensity_gain,
        interpolation=args.interpolation,
        max_frames=args.max_frames,
        keep_temp=args.keep_temp,
    )
    payload = generate_pseudo_clean_target(
        video_path=args.video,
        output_path=args.output,
        metrics_csv=args.metrics_csv,
        frame_list_csv=args.frame_list_csv,
        report_json=args.report_json,
        diagnostics_csv=args.diagnostics_csv,
        temp_dir=args.temp_dir,
        cfg=cfg,
        overwrite=args.overwrite,
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
