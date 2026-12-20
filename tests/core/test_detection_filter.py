import math

from mrex_vision.core.detection import boxes_overlap, filter_ignored_labels, filter_isolated_boxes
from mrex_vision.core.types import RotatedBox

CLASS_NAMES = {0: "Embryo", 1: "Embryo_shriveled"}


def _box(
    class_id: int = 0,
    *,
    xc: float = 0.0,
    yc: float = 0.0,
    width: float = 10.0,
    height: float = 4.0,
    angle_rad: float = 0.0,
) -> RotatedBox:
    return RotatedBox(
        xc=xc,
        yc=yc,
        width=width,
        height=height,
        angle_rad=angle_rad,
        class_id=class_id,
    )


def test_filter_ignored_labels_drops_ignored_classes():
    boxes = [_box(0), _box(1)]
    result = filter_ignored_labels(boxes, CLASS_NAMES, ["Embryo_shriveled"])
    assert result == [boxes[0]]


def test_filter_ignored_labels_accepts_sequence_names_and_empty_ignore_list():
    boxes = [_box(0), _box(1)]
    names = ["Embryo", "Embryo_shriveled"]
    assert filter_ignored_labels(boxes, names, []) == boxes
    assert filter_ignored_labels(boxes, names, ["Embryo_shriveled"]) == [boxes[0]]


def test_boxes_overlap_axis_aligned():
    a = _box(xc=0.0, yc=0.0, width=10.0, height=4.0)
    assert boxes_overlap(a, _box(xc=8.0, yc=0.0, width=10.0, height=4.0))
    assert not boxes_overlap(a, _box(xc=12.0, yc=0.0, width=10.0, height=4.0))
    # Edge contact only: no positive-area overlap.
    assert not boxes_overlap(a, _box(xc=10.0, yc=0.0, width=10.0, height=4.0))


def test_boxes_overlap_rotated():
    a = _box(xc=0.0, yc=0.0, width=20.0, height=4.0, angle_rad=0.0)
    crossing = _box(xc=0.0, yc=0.0, width=20.0, height=4.0, angle_rad=math.pi / 2.0)
    assert boxes_overlap(a, crossing)
    assert not boxes_overlap(a, _box(xc=30.0, yc=0.0, width=20.0, height=4.0, angle_rad=math.pi / 2.0))


def test_filter_isolated_boxes_drops_overlapping_pair_but_keeps_single():
    isolated = _box(xc=-100.0, yc=0.0)
    first = _box(xc=0.0, yc=0.0)
    second = _box(xc=6.0, yc=0.0)
    assert filter_isolated_boxes([isolated, first, second]) == [isolated]
