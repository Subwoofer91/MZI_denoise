"""Video reading utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class VideoMetadata:
    path: Path
    frame_count: int
    width: int
    height: int
    fps: float


def _cv2():
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "OpenCV is required for video IO. Install opencv-python-headless."
        ) from exc
    return cv2


def probe_video(path: str | Path) -> VideoMetadata:
    cv2 = _cv2()
    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    try:
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        return VideoMetadata(
            path=path, frame_count=frame_count, width=width, height=height, fps=fps
        )
    finally:
        capture.release()


def read_video_window(
    path: str | Path,
    *,
    frame_window_start: int,
    frame_window_length: int,
    normalize: bool = True,
) -> Tensor:
    """Read a 1-based contiguous video window as ``(T, 1, H, W)``."""

    if frame_window_start < 1:
        raise ValueError("frame_window_start is 1-based and must be >= 1")
    if frame_window_length <= 0:
        raise ValueError("frame_window_length must be positive")

    import torch

    cv2 = _cv2()
    path = Path(path)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    try:
        index = frame_window_start - 1
        if index and (
            not capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            or abs(capture.get(cv2.CAP_PROP_POS_FRAMES) - index) > 0.5
        ):
            raise ValueError(f"Cannot seek to frame {frame_window_start} in {path}")
        frames: list[np.ndarray] = []
        for _ in range(frame_window_length):
            ok, frame = capture.read()
            if not ok:
                break
            if frame.ndim == 3:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            frames.append(frame)
        if len(frames) != frame_window_length:
            raise ValueError(
                f"Video window is short: {path}, start={frame_window_start}, "
                f"requested={frame_window_length}, read={len(frames)}"
            )
        array = np.stack(frames).astype(np.float32)
        if normalize:
            array /= 255.0
        return torch.from_numpy(array).unsqueeze(1)
    finally:
        capture.release()
