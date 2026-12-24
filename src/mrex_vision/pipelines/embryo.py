"""Embryo OBB pipeline: detection, filtering and geometry in pixel space."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..core.detection import filter_ignored_labels, filter_isolated_boxes
from ..core.embryo_model import EmbryoGeometry, embryo_geometry_from_box
from ..core.ports import Detector
from ..core.types import ImageFrame, RotatedBox


def detect_embryos_detailed(
    frame: ImageFrame,
    detector: Detector,
    *,
    conf: float = 0.0,
    ignored_labels: Sequence[str] = (),
    reject_overlapping: bool = False,
    class_names: Mapping[int, str] | Sequence[str] | None = None,
) -> tuple[list[EmbryoGeometry], list[EmbryoGeometry]]:
    """Return ``(kept, overlapping)`` geometries for one frame.

    ``kept`` is the filtered result used by downstream logic; ``overlapping``
    holds the boxes dropped by ``reject_overlapping`` so overlays can still
    display them.
    """
    boxes: list[RotatedBox] = list(detector.detect(frame))
    names: Mapping[int, str] | Sequence[str]
    if class_names is not None:
        names = class_names
    else:
        names = getattr(detector, "class_names", {})
    boxes = filter_ignored_labels(boxes, names, ignored_labels)
    overlapping: list[RotatedBox] = []
    if reject_overlapping:
        kept_boxes = filter_isolated_boxes(boxes)
        kept_ids = {id(box) for box in kept_boxes}
        overlapping = [box for box in boxes if id(box) not in kept_ids]
        boxes = kept_boxes
    boxes = [box for box in boxes if box.confidence >= conf]
    overlapping = [box for box in overlapping if box.confidence >= conf]
    return (
        [embryo_geometry_from_box(box) for box in boxes],
        [embryo_geometry_from_box(box) for box in overlapping],
    )


def detect_embryos(
    frame: ImageFrame,
    detector: Detector,
    *,
    conf: float = 0.0,
    ignored_labels: Sequence[str] = (),
    reject_overlapping: bool = False,
    class_names: Mapping[int, str] | Sequence[str] | None = None,
) -> list[EmbryoGeometry]:
    """Run the detector on one frame and return filtered embryo geometries."""
    kept, _ = detect_embryos_detailed(
        frame,
        detector,
        conf=conf,
        ignored_labels=ignored_labels,
        reject_overlapping=reject_overlapping,
        class_names=class_names,
    )
    return kept
