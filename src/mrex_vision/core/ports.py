"""Capability protocols implemented by backends and consumed by pipelines."""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np

from .types import ImageFrame, MarkerPoseObservation, RotatedBox, TipObservation


@runtime_checkable
class FrameSource(Protocol):
    """A source of timestamped image frames (camera, video file or image folder)."""

    def open(self) -> None: ...

    def read(self) -> ImageFrame | None: ...

    def close(self) -> None: ...


@runtime_checkable
class Detector(Protocol):
    """Detects objects and returns rotated bounding boxes."""

    def detect(self, frame: ImageFrame) -> Sequence[RotatedBox]: ...


@runtime_checkable
class FiducialDetector(Protocol):
    """Detects fiducial markers and estimates their 6-DOF pose."""

    def detect(self, frame: ImageFrame) -> Sequence[MarkerPoseObservation]: ...


@runtime_checkable
class Segmenter(Protocol):
    """Segments the tool body and locates its tip."""

    def detect_tip(self, frame: ImageFrame) -> TipObservation | None: ...


@runtime_checkable
class TemporalFilter(Protocol):
    """Smooths a time series and gates stale samples."""

    def update(self, timestamp_s: float, value: np.ndarray | None) -> np.ndarray | None: ...

    def reset(self) -> None: ...
