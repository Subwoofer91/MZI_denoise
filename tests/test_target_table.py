import csv

from mzdenoise.data.targets import load_target_table


def test_ideal_target_table_maps_to_training_target_schema(tmp_path) -> None:
    table_path = tmp_path / "ideal_targets.csv"
    fieldnames = [
        "source_image_path",
        "ideal_image_path",
        "rings_csv_path",
        "center_x_px",
        "center_y_px",
        "s_px2_per_order",
        "s_cal_on_ideal_px2_per_order",
        "width",
        "height",
        "phi_rad",
        "bright_c_px2",
        "target_s_reference_px2",
        "target_s_relative_delta",
        "mean_abs_radius_deviation_px",
    ]
    with table_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "source_image_path": "derived/real/setup_01/setup_01_1_clean_target.png",
                "ideal_image_path": "derived/real/setup_01/setup_01_1_ideal.png",
                "rings_csv_path": "derived/real/setup_01/setup_01_1_ideal_rings.csv",
                "center_x_px": "715.5",
                "center_y_px": "543.5",
                "s_px2_per_order": "14740.0",
                "s_cal_on_ideal_px2_per_order": "14740.86914062",
                "width": "1440",
                "height": "1080",
                "phi_rad": "0.3",
                "bright_c_px2": "1200.0",
                "target_s_reference_px2": "14725.0",
                "target_s_relative_delta": "0.001",
                "mean_abs_radius_deviation_px": "0.7",
            }
        )

    table = load_target_table(table_path)
    row = table[("setup_01", 1)]

    assert row["target_kind"] == "ideal"
    assert row["target_image_path"] == "derived/real/setup_01/setup_01_1_ideal.png"
    assert row["target_s"] == "14740.86914062"
    assert row["target_center_x"] == "715.5"
    assert row["target_center_y"] == "543.5"
    assert row["target_height"] == "1080"
    assert row["target_width"] == "1440"
    assert row["input_normalization"] == "uint8_div_255_to_[0,1]"
    assert row["spatial_rule"] == "native_size_no_resize_no_pad_or_crop"
