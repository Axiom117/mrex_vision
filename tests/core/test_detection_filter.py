from mrex_vision.core.detection import filter_ignored_labels
from mrex_vision.core.types import RotatedBox

CLASS_NAMES = {0: "Embryo", 1: "Embryo_shriveled", 2: "Embryo_cluster"}


def _box(class_id: int) -> RotatedBox:
    return RotatedBox(xc=0.0, yc=0.0, width=10.0, height=4.0, angle_rad=0.0, class_id=class_id)


def test_filter_ignored_labels_drops_ignored_classes():
    boxes = [_box(0), _box(1), _box(2)]
    result = filter_ignored_labels(boxes, CLASS_NAMES, ["Embryo_shriveled", "Embryo_cluster"])
    assert result == [boxes[0]]


def test_filter_ignored_labels_accepts_sequence_names_and_empty_ignore_list():
    boxes = [_box(0), _box(1)]
    names = ["Embryo", "Embryo_shriveled"]
    assert filter_ignored_labels(boxes, names, []) == boxes
    assert filter_ignored_labels(boxes, names, ["Embryo_shriveled"]) == [boxes[0]]
