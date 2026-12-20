"""Class-label filtering for detector outputs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

from .types import RotatedBox


def filter_ignored_labels(
    boxes: Sequence[RotatedBox],
    class_names: Mapping[int, str] | Sequence[str],
    ignored_labels: Iterable[str],
) -> list[RotatedBox]:
    """Return ``boxes`` excluding detections whose class name is ignored."""
    ignored = set(ignored_labels)
    if not ignored:
        return list(boxes)
    names: Mapping[int, str] = class_names if isinstance(class_names, Mapping) else dict(enumerate(class_names))
    return [box for box in boxes if names.get(box.class_id) not in ignored]
