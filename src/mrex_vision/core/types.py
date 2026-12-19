"""Data types shared across vision layers.

They use plain Python containers plus NumPy arrays only, so ``core``,
``backends`` and ``pipelines`` can exchange observations without importing
OpenCV, PyTorch or Pylon.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ImageFrame:
    """One timestamped camera frame (BGR or grayscale NumPy array)."""

    image: np.ndarray
    timestamp_ns: int
    seq: int = 0
    camera_id: int = 0

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


@dataclass(frozen=True)
class RotatedBox:
    """Rotated bounding box in pixel coordinates (Ultralytics OBB convention).

    ``width`` and ``height`` keep the raw detector output. Axis normalisation
    (long axis -> ``length_px``, short axis -> ``width_px``) happens in
    :mod:`mrex_vision.core.embryo_model`.
    """

    xc: float
    yc: float
    width: float
    height: float
    angle_rad: float
    confidence: float = 0.0
    class_id: int = 0


@dataclass(frozen=True)
class RigidPose:
    """Rigid transform: 3x3 rotation matrix plus translation in millimetres."""

    rotation: np.ndarray
    translation_mm: tuple[float, float, float]


@dataclass(frozen=True)
class MarkerPoseObservation:
    """Estimated pose of one detected fiducial marker."""

    marker_id: int
    pose: RigidPose
    reprojection_error_px: float


@dataclass(frozen=True)
class TipObservation:
    """Detected tool-tip position in pixel coordinates."""

    tip_px: tuple[float, float]
    confidence: float = 1.0
