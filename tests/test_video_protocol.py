import cv2
import numpy as np
import pytest
import torch

from mzdenoise.evaluation.evaluate import aggregate_video, window_starts
from mzdenoise.io.video import read_video_window


@pytest.mark.parametrize(
    "count,size,last", [(10, 1, 1), (20, 2, 11), (537, 54, 528), (572, 58, 563)]
)
def test_tail_alignment(count, size, last):
    starts = window_starts(count)
    assert len(starts) == size
    assert starts[-1] == last and len(set(starts)) == size
    assert starts[:-1] == list(range(1, last, 10))


def test_too_few_frames():
    with pytest.raises(ValueError):
        window_starts(9)


def test_decode_seek_tail_weighting_and_median(tmp_path):
    class MeanModel:
        input_frames = 10

        def __call__(self, x):
            return x.mean(dim=1)

    path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 17, (64, 48))
    assert writer.isOpened()
    try:
        for i in range(23):
            writer.write(np.full((48, 64, 3), i * 10, dtype=np.uint8))
    finally:
        writer.release()
    video = read_video_window(path, frame_window_start=1, frame_window_length=23)
    tail = read_video_window(path, frame_window_start=14, frame_window_length=10)
    assert torch.equal(video[-10:], tail)
    with pytest.raises(ValueError):
        read_video_window(path, frame_window_start=15, frame_window_length=10)
    starts = window_starts(23)
    assert starts == [1, 11, 14]
    results = aggregate_video(path, starts, MeanModel(), torch.device("cpu"), "off")
    windows = np.stack([video[s - 1 : s + 9].mean(0)[0].numpy() for s in starts])
    for key in ("model", "baseline_window"):
        np.testing.assert_allclose(results[key], windows.mean(0), atol=1e-6)
        np.testing.assert_allclose(results[key + "_median"], np.median(windows, axis=0), atol=1e-6)
    np.testing.assert_allclose(results["baseline_full"], video.mean(0)[0].numpy(), atol=1e-6)
    assert not np.allclose(results["baseline_window"], results["baseline_full"])
