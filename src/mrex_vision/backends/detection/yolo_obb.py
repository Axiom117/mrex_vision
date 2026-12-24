"""Ultralytics YOLOv8-OBB detector backend."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ...core.types import ImageFrame, RotatedBox


class YoloObbDetector:
    """Run a trained YOLO-OBB model and return ``RotatedBox`` detections."""

    def __init__(
        self,
        weights: str | Path,
        *,
        imgsz: int = 1024,
        conf: float = 0.3,
        device: str | None = None,
    ) -> None:
        from ultralytics import YOLO

        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"weights file not found: '{weights_path}'")
        self._model = YOLO(str(weights_path))
        self._imgsz = int(imgsz)
        self._conf = float(conf)
        self._device = device
        names = getattr(self._model, "names", {}) or {}
        self.class_names: dict[int, str] = {int(key): str(value) for key, value in names.items()}

    def detect(self, frame: ImageFrame) -> Sequence[RotatedBox]:
        results = self._model.predict(
            frame.image,
            imgsz=self._imgsz,
            conf=self._conf,
            device=self._device,
            verbose=False,
        )
        boxes: list[RotatedBox] = []
        for result in results:
            obb = getattr(result, "obb", None)
            if obb is None or len(obb) == 0:
                continue
            xywhr = _to_numpy(obb.xywhr)
            confs = _to_numpy(obb.conf)
            classes = _to_numpy(obb.cls)
            for row, confidence, class_id in zip(xywhr, confs, classes):
                boxes.append(
                    RotatedBox(
                        xc=float(row[0]),
                        yc=float(row[1]),
                        width=float(row[2]),
                        height=float(row[3]),
                        angle_rad=float(row[4]),
                        confidence=float(confidence),
                        class_id=int(class_id),
                    )
                )
        return boxes


def _to_numpy(value: Any) -> Any:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return value
