"""Offline ``FrameSource`` backed by a video file.

It implements the same ``FrameSource`` protocol as the hardware sources, so the
rest of the vision pipeline is unchanged when replaying a recorded video.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from ...core.types import ImageFrame

_DEFAULT_FPS = 30.0


class VideoFileSource:
    """Decode video frames in order until EOF (``read()`` returns ``None``)."""

    def __init__(self, path: str | Path, *, camera_id: int = 0) -> None:
        self._path = Path(path)
        self._camera_id = camera_id
        self._capture: Any | None = None
        self._seq = 0
        self._fallback_fps = _DEFAULT_FPS

    # Open the video file using OpenCV
    @property
    def fps(self) -> float:
        """Frame rate used for playback/timestamps after ``open()``."""
        return self._fallback_fps

    def open(self) -> None:
        import cv2

        # VideoCapture is a class used to read video files frame by frame.
        capture = cv2.VideoCapture(str(self._path))
        if not capture.isOpened():
            capture.release()
            raise FileNotFoundError(f"cannot open video file '{self._path}'")
        # Get the fps of the video using cv2.CAP_PROP_FPS.
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        # If it cannot be determined, use a default value.
        if not math.isfinite(fps) or fps <= 0.0:
            fps = _DEFAULT_FPS
        self._fallback_fps = fps
        self._seq = 0
        self._capture = capture

    def read(self) -> ImageFrame | None:
        import cv2

        if self._capture is None:
            raise RuntimeError("VideoFileSource.read() called before open()")
        # .read() returns a tuple (ret, frame), where ret is a boolean and frame is a NumPy array representing the current frame.
        ok, image = self._capture.read()
        if not ok or image is None:
            return None
        seq = self._seq
        self._seq += 1
        # Get the current position of the video file in milliseconds using cv2.CAP_PROP_POS_MSEC.
        pos_ms = float(self._capture.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        if math.isfinite(pos_ms) and pos_ms > 0.0:
            timestamp_ns = int(round(pos_ms * 1_000_000.0))
        else:
            timestamp_ns = int(round(seq * 1_000_000_000.0 / self._fallback_fps))
        # Return an ImageFrame object containing the image, timestamp, sequence number, and camera ID.
        return ImageFrame(image=image, timestamp_ns=timestamp_ns, seq=seq, camera_id=self._camera_id)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
