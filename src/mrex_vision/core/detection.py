"""Post-detection filtering: class labels and overlapping OBBs."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

import numpy as np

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


def _box_corners(box: RotatedBox) -> np.ndarray:
    ux, uy = math.cos(box.angle_rad), math.sin(box.angle_rad)
    vx, vy = -uy, ux
    hw, hh = box.width / 2.0, box.height / 2.0
    return np.array(
        [
            [box.xc - hw * ux - hh * vx, box.yc - hw * uy - hh * vy],
            [box.xc + hw * ux - hh * vx, box.yc + hw * uy - hh * vy],
            [box.xc + hw * ux + hh * vx, box.yc + hw * uy + hh * vy],
            [box.xc - hw * ux + hh * vx, box.yc - hw * uy + hh * vy],
        ],
        dtype=np.float64,
    )


def boxes_overlap(a: RotatedBox, b: RotatedBox) -> bool:
    """Return True when two rotated boxes overlap with positive area.

    Uses the separating axis theorem on the four edges of each rectangle;
    boxes that only touch along an edge or corner do not count as overlapping.
    """
    if a.width <= 0.0 or a.height <= 0.0 or b.width <= 0.0 or b.height <= 0.0:
        return False
    corners_a = _box_corners(a)
    corners_b = _box_corners(b)
    edges = np.vstack(
        [
            np.roll(corners_a, -1, axis=0) - corners_a,
            np.roll(corners_b, -1, axis=0) - corners_b,
        ]
    )
    for edge in edges:
        axis = np.array([-edge[1], edge[0]], dtype=np.float64)
        if float(np.linalg.norm(axis)) < 1e-12:
            continue
        proj_a = corners_a @ axis
        proj_b = corners_b @ axis
        if float(proj_a.max()) <= float(proj_b.min()) or float(proj_b.max()) <= float(proj_a.min()):
            return False
    return True


def filter_isolated_boxes(boxes: Sequence[RotatedBox]) -> list[RotatedBox]:
    """Drop every box that overlaps another box (touching/cluster candidates)."""
    return [
        box
        for i, box in enumerate(boxes)
        if all(not boxes_overlap(box, other) for j, other in enumerate(boxes) if j != i)
    ]
