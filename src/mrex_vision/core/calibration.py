"""Camera calibration model: validation, JSON serialisation and content digest."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

FORMAT_VERSION = 1


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole intrinsics + distortion coefficients of one camera."""

    camera_id: str
    image_width: int
    image_height: int
    fx: float
    fy: float
    cx: float
    cy: float
    distortion: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
    reprojection_error_px: float | None = None

    def __post_init__(self) -> None:
        if not self.camera_id:
            raise ValueError("camera_id must not be empty")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("image dimensions must be positive")
        for name in ("fx", "fy"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("cx", "cy"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if any(not math.isfinite(float(d)) for d in self.distortion):
            raise ValueError("distortion coefficients must be finite")
        if self.reprojection_error_px is not None:
            error = float(self.reprojection_error_px)
            if not math.isfinite(error) or error < 0.0:
                raise ValueError("reprojection_error_px must be finite and non-negative")

    @property
    def image_size(self) -> tuple[int, int]:
        return (self.image_width, self.image_height)

    @property
    def camera_matrix(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def distortion_coefficients(self) -> np.ndarray:
        return np.asarray(self.distortion, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "format_version": FORMAT_VERSION,
            "camera_id": self.camera_id,
            "image_size": [self.image_width, self.image_height],
            "camera_matrix": [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            "distortion_coefficients": list(self.distortion),
            "reprojection_error_px": self.reprojection_error_px,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraCalibration":
        try:
            version = int(data.get("format_version", FORMAT_VERSION))
            if version != FORMAT_VERSION:
                raise ValueError(f"unsupported format_version {version}")
            matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
            if matrix.shape != (3, 3):
                raise ValueError("camera_matrix must be 3x3")
            size = data["image_size"]
            if len(size) != 2:
                raise ValueError("image_size must be [width, height]")
            distortion = data.get("distortion_coefficients", (0.0, 0.0, 0.0, 0.0, 0.0))
            error = data.get("reprojection_error_px")
            return cls(
                camera_id=str(data["camera_id"]),
                image_width=int(size[0]),
                image_height=int(size[1]),
                fx=float(matrix[0, 0]),
                fy=float(matrix[1, 1]),
                cx=float(matrix[0, 2]),
                cy=float(matrix[1, 2]),
                distortion=tuple(float(v) for v in distortion),
                reprojection_error_px=None if error is None else float(error),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid camera calibration document: {exc}") from exc

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)

    def digest(self) -> str:
        """SHA-256 of the canonical JSON representation."""
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalibration":
        try:
            document = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read camera calibration '{path}': {exc}") from exc
        if not isinstance(document, Mapping):
            raise ValueError("calibration document must be a JSON object")
        return cls.from_dict(document)
