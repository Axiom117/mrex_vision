import numpy as np

from mrex_vision.core.types import ImageFrame, RotatedBox
from mrex_vision.pipelines.embryo import detect_embryos, detect_embryos_detailed


class _FakeDetector:
    class_names = {0: "Embryo", 1: "Embryo_shriveled"}

    def __init__(self, boxes):
        self._boxes = boxes

    def detect(self, frame):
        return self._boxes


def _frame():
    return ImageFrame(image=np.zeros((10, 10, 3), dtype=np.uint8), timestamp_ns=0)


def test_detect_embryos_filters_ignored_overlapping_and_low_conf():
    boxes = [
        RotatedBox(xc=10.0, yc=10.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.9, class_id=0),
        RotatedBox(xc=10.0, yc=10.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.9, class_id=0),
        RotatedBox(xc=50.0, yc=50.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.8, class_id=0),
        RotatedBox(xc=90.0, yc=90.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.9, class_id=1),
        RotatedBox(xc=120.0, yc=120.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.2, class_id=0),
    ]
    geometries = detect_embryos(
        _frame(),
        _FakeDetector(boxes),
        conf=0.3,
        ignored_labels=["Embryo_shriveled"],
        reject_overlapping=True,
    )
    assert len(geometries) == 1
    assert geometries[0].center_px == (50.0, 50.0)
    assert geometries[0].length_px == 20.0
    assert geometries[0].width_px == 10.0
    assert geometries[0].confidence == 0.8


def test_detect_embryos_detailed_keeps_overlapping_for_display():
    boxes = [
        RotatedBox(xc=10.0, yc=10.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.9, class_id=0),
        RotatedBox(xc=10.0, yc=10.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.8, class_id=0),
        RotatedBox(xc=50.0, yc=50.0, width=20.0, height=10.0, angle_rad=0.0, confidence=0.7, class_id=0),
    ]
    kept, overlapping = detect_embryos_detailed(
        _frame(),
        _FakeDetector(boxes),
        conf=0.3,
        reject_overlapping=True,
    )
    assert [geometry.center_px for geometry in kept] == [(50.0, 50.0)]
    assert sorted(geometry.confidence for geometry in overlapping) == [0.8, 0.9]
