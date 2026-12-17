import csv
from pathlib import Path

from mzdenoise.data import particle_solution_manifest as manifest
from mzdenoise.io.video import VideoMetadata


def _write_target_table(path: Path) -> None:
    fieldnames = [
        "setup_id",
        "target_state_id",
        "has_crystal",
        "source_image_path",
        "ideal_image_path",
        "rings_csv_path",
        "center_x_px",
        "center_y_px",
        "s_px2_per_order",
        "s_cal_on_ideal_px2_per_order",
        "width",
        "height",
    ]
    rows = [
        {
            "setup_id": "setup_01",
            "target_state_id": "1",
            "has_crystal": "false",
            "source_image_path": "derived/real/setup_01/setup_01_1_clean_target.png",
            "ideal_image_path": "derived/real/setup_01/setup_01_1_ideal.png",
            "rings_csv_path": "derived/real/setup_01/setup_01_1_ideal_rings.csv",
            "center_x_px": "715.5",
            "center_y_px": "543.5",
            "s_px2_per_order": "14740.0",
            "s_cal_on_ideal_px2_per_order": "14740.0",
            "width": "1440",
            "height": "1080",
        },
        {
            "setup_id": "setup_01",
            "target_state_id": "2",
            "has_crystal": "true",
            "source_image_path": "derived/real/setup_01/setup_01_2_clean_target.png",
            "ideal_image_path": "derived/real/setup_01/setup_01_2_ideal.png",
            "rings_csv_path": "derived/real/setup_01/setup_01_2_ideal_rings.csv",
            "center_x_px": "716.5",
            "center_y_px": "544.5",
            "s_px2_per_order": "14750.0",
            "s_cal_on_ideal_px2_per_order": "14750.0",
            "width": "1440",
            "height": "1080",
        },
    ]
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_particle_solution_numbering_and_target_mapping(tmp_path, monkeypatch) -> None:
    datasets_root = tmp_path / "MZI_datasets"
    setup_dir = datasets_root / "raw" / "real" / "setup_01"
    for video_id in range(1, 7):
        video_dir = setup_dir / str(video_id)
        video_dir.mkdir(parents=True)
        (video_dir / f"{video_id}.mp4").write_bytes(b"")
    _write_target_table(datasets_root / "derived" / "real" / "ideal_targets.csv")

    def fake_probe(path: Path) -> VideoMetadata:
        return VideoMetadata(path=Path(path), frame_count=572, width=1440, height=1080, fps=17.0)

    monkeypatch.setattr(manifest, "probe_video", fake_probe)
    config = {
        "data": {
            "source_type": "particle_solution",
            "dataset_name": "particle_solution",
            "setup_id": "setup_01",
            "raw_real_dir": "raw/real",
            "target_table": "derived/real/ideal_targets.csv",
            "video_ids": [1, 2, 3, 4, 5, 6],
            "windows": {
                "frame_window_length": 10,
                "split_frame_window_starts": {
                    "train": [1],
                    "val": [61],
                    "test": [121],
                },
                "strict_non_overlapping": True,
                "require_at_least_frames": 130,
            },
            "manifest": {"sample_id_prefix": "particle_solution"},
        }
    }

    train_val_rows, test_rows = manifest.build_particle_solution_manifests(
        config,
        datasets_root=datasets_root,
    )

    assert len(train_val_rows) == 12
    assert len(test_rows) == 6
    by_video = {
        int(row["video_state_id"]): row for row in train_val_rows if row["split"] == "train"
    }

    assert by_video[1]["target_state_id"] == 1
    assert by_video[1]["noise_group"] == "clean"
    assert by_video[1]["concentration_index"] == 0
    assert by_video[1]["is_clean"] == "true"

    assert by_video[2]["target_state_id"] == 2
    assert by_video[2]["has_crystal"] == "true"

    assert by_video[3]["target_state_id"] == 1
    assert by_video[3]["noise_group"] == "concentration_01"
    assert by_video[3]["concentration_index"] == 1

    assert by_video[4]["target_state_id"] == 2
    assert by_video[4]["noise_group"] == "concentration_01"

    assert by_video[5]["concentration_index"] == 2
    assert by_video[6]["concentration_index"] == 2
