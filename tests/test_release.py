"""Regression checks that do not depend on private recordings."""

from pathlib import Path

import pytest
import torch

from mzdenoise.config import REFERENCE, TRAIN_CONFIG, WEIGHTS, load_config
from mzdenoise.data.particle_solution_manifest import main as rebuild
from mzdenoise.data.prepare import prepare
from mzdenoise.datasets.manifest_video import validate_rows
from mzdenoise.datasets.samplers import build_noise_group_sampler, noise_group_weights
from mzdenoise.evaluation.evaluate import summarize
from mzdenoise.runtime import load_model
from mzdenoise.training.schedule import expand_phases, ramp_complete, weights_for_epoch
from mzdenoise.verify import read_csv


def train_rows():
    return read_csv(REFERENCE / "manifests/particle_solution_train_val.csv")


def test_release_forward_regression_and_frame_order():
    model, metadata = load_model(load_config(TRAIN_CONFIG), WEIGHTS, torch.device("cpu"))
    assert metadata["phase"] == "particle_D_hard_polish" and metadata["epoch"] == 26
    assert metadata["checkpoint_sha256"] == (
        "cabcdd47b6603e8069f7405f84cfb06664a9aa090d2c1507997aba65b9a78a51"
    )
    x = torch.linspace(0, 1, 10 * 33 * 41).reshape(1, 10, 1, 33, 41)
    with torch.inference_mode():
        result = model(x)
        reverse = model(x.flip(1))
    assert result.shape == (1, 1, 33, 41)
    expected = torch.tensor([0.3668020, 0.1765751, 0.2115902, 0.1365076, 0.7851461, 0.7258424])
    torch.testing.assert_close(result.flatten()[::256], expected, rtol=0, atol=2e-5)
    torch.testing.assert_close(result, reverse, rtol=0, atol=2e-5)


def test_validate_cross_split_and_touching_windows():
    rows = train_rows()
    first = rows[0]
    other = next(r for r in rows if r["split"] == "val" and r["video_path"] == first["video_path"])
    other["frame_window_start"] = "11"
    validate_rows([first, other])
    other["frame_window_start"] = "10"
    with pytest.raises(ValueError, match="Overlapping"):
        validate_rows([first, other])


@pytest.mark.parametrize(
    "key,bad",
    [
        ("sample_id", ""),
        ("has_crystal", "true"),
        ("target_state_id", "2"),
        ("noise_group", "concentration_01"),
        ("frame_window_length", "9"),
        ("frame_window_start", "0"),
        ("frame_count", "9"),
        ("target_s", "nan"),
        ("target_center_x", "-3"),
        ("target_center_y", "1080"),
        ("setup_id", "setup_02"),
    ],
)
def test_reject_inconsistent_metadata(key, bad):
    row = train_rows()[0]
    row[key] = bad
    with pytest.raises(ValueError):
        validate_rows([row])


def test_preparation_preserves_existing_files(tmp_path: Path):
    sentinel = tmp_path / "raw/data.txt"
    sentinel.parent.mkdir()
    sentinel.write_text("existing")
    with pytest.raises(FileExistsError):
        prepare(load_config(TRAIN_CONFIG), tmp_path, tmp_path, "fit", "cpu")
    assert sentinel.read_text() == "existing"
    generated = tmp_path / "manifests/particle_solution_test.csv"
    generated.parent.mkdir()
    generated.write_text("existing")
    with pytest.raises(FileExistsError):
        rebuild(["--datasets-root", str(tmp_path)])
    assert generated.read_text() == "existing"


def test_sampling_uses_group_mass_and_seed():
    rows = [{"noise_group": name} for name in ("a", "b", "b", "c")]
    phase = {"noise_sampling": {"a": 0.5, "b": 0.5}}
    assert noise_group_weights(rows, phase["noise_sampling"]).tolist() == [0.5, 0.25, 0.25, 0.0]
    samples = list(build_noise_group_sampler(rows, phase, 42, 0))
    assert len(samples) == 4 and 3 not in samples
    assert samples == list(build_noise_group_sampler(rows, phase, 42, 0))
    with pytest.raises(ValueError):
        noise_group_weights(rows, {"missing": 1.0})
    with pytest.raises(ValueError):
        noise_group_weights(rows, {"a": 0.2})


def test_d_ramp_and_profile():
    config = load_config(TRAIN_CONFIG)
    phases = expand_phases(config)
    assert [ramp_complete(p) for _, p in phases] == [1, 4, 6, 3]
    _, d = phases[-1]
    weights = [weights_for_epoch(config, d, i) for i in range(5)]
    assert [w.gamma for w in weights] == pytest.approx([0.005, 0.01, 0.015, 0.015, 0.015])
    assert weights[2].inner_fft_periodic == pytest.approx(0.035)
    assert weights[2] == weights[-1]


def test_test1_crystal_subgroup_regression():
    rows = read_csv(REFERENCE / "results/test1.csv")
    assert summarize(rows)["wins"] == {"mae": 88, "ssim": 77, "S_rel_abs": 64, "FFT_err": 43}
    for state, wins in [("1", 43), ("2", 0)]:
        stats = summarize([r for r in rows if r["target_state_id"] == state])
        assert stats["count"] == 44 and stats["wins"]["FFT_err"] == wins
