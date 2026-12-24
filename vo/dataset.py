"""Loaders for image sources: phone video now, KITTI from M2."""

from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np


def iter_video_frames(path: str | Path, step: int = 1) -> Iterator[tuple[int, np.ndarray]]:
    """Read every `step`-th frame of a video as a grayscale image.

    OpenCV applies the phone's rotation metadata, so frames come out the way the video plays.

    Args:
        path: video file.
        step: keep frames 0, step, 2*step, ...

    Yields:
        (frame_index, image): index in the full video, and an (H, W) uint8 grayscale image
        in pixel coordinates (u = column, v = row).
    """
    if step < 1:
        raise ValueError(f"step must be at least 1, got {step}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    try:
        index = 0
        while capture.grab():  # grab() skips decoding work for frames we do not keep
            if index % step == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                yield index, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            index += 1
    finally:
        capture.release()
