"""Merge fitted parameters for four setups and both crystal states into one CSV."""

import argparse
import csv
import math
from pathlib import Path

SETUPS = ("setup_01", "setup_02", "setup_03", "setup_04_test")


def collect(root: Path) -> Path:
    folder = root / "derived/real"
    rows = []
    for setup in SETUPS:
        for state in (1, 2):
            stem = f"{setup}_{state}_ideal"
            params = folder / setup / f"{stem}_params.csv"
            with params.open(encoding="utf-8-sig", newline="") as fh:
                records = list(csv.DictReader(fh))
            if len(records) != 1:
                raise ValueError(f"Expected one fitted row in {params}")
            row = records[0]
            expected = folder / setup / f"{stem}.png"
            if (root / row["ideal_image_path"]).resolve() != expected.resolve():
                raise ValueError(f"Unexpected target image in {params}")
            if not expected.is_file():
                raise FileNotFoundError(expected)
            for key in ("center_x_px", "center_y_px", "s_px2_per_order"):
                if not math.isfinite(float(row[key])):
                    raise ValueError(f"Invalid {key} in {params}")
            row.update(setup_id=setup, target_state_id=state, target_kind="ideal",
                       has_crystal=str(state == 2).lower(),
                       input_normalization="uint8_div_255_to_[0,1]",
                       spatial_rule="native_size_reflect_pad_to_multiple_of_8_inside_model")
            if rows and row.keys() != rows[0].keys():
                raise ValueError(f"Parameter columns differ in {params}")
            rows.append(row)
    output = folder / "ideal_targets.csv"
    with output.open("x", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=Path("data"))
    print(collect(parser.parse_args().datasets_root))
