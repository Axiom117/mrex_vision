"""OBB -> embryo geometry in pixel space."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .types import RotatedBox

Point2D = tuple[float, float]


@dataclass(frozen=True)
class EmbryoGeometry:
    """Ellipse-like geometry derived from one OBB detection.

    ``angle_rad`` is the heading of the long axis, normalised to
    ``(-pi/2, pi/2]`` because the OBB alone carries no polarity.
    ``anterior_pole_px`` is reserved for a future polarity stage.
    """

    center_px: Point2D
    angle_rad: float
    length_px: float
    width_px: float
    axis_endpoints_px: tuple[Point2D, Point2D]
    grasp_points_px: tuple[Point2D, Point2D]
    confidence: float = 0.0
    anterior_pole_px: Point2D | None = None

    @property
    def grip_width_px(self) -> float:
        return self.width_px


def normalize_axis_angle(angle_rad: float) -> float:
    """Wrap an undirected axis angle into ``(-pi/2, pi/2]``."""
    wrapped = (angle_rad + math.pi / 2.0) % math.pi - math.pi / 2.0
    if wrapped <= -math.pi / 2.0:
        wrapped += math.pi
    return wrapped


def embryo_geometry_from_box(box: RotatedBox) -> EmbryoGeometry:
    """Convert an OBB detection into centre, long-axis heading and grasp points."""
    if box.width <= 0.0 or box.height <= 0.0:
        raise ValueError("rotated box dimensions must be positive")

    length_px = float(box.width)
    width_px = float(box.height)
    angle = float(box.angle_rad)
    if width_px > length_px:
        length_px, width_px = width_px, length_px
        angle += math.pi / 2.0
    angle = normalize_axis_angle(angle)

    cx, cy = float(box.xc), float(box.yc)
    ux, uy = math.cos(angle), math.sin(angle)
    vx, vy = -uy, ux
    half_length = length_px / 2.0
    half_width = width_px / 2.0

    axis_endpoints = (
        (cx + half_length * ux, cy + half_length * uy),
        (cx - half_length * ux, cy - half_length * uy),
    )
    grasp_points = (
        (cx + half_width * vx, cy + half_width * vy),
        (cx - half_width * vx, cy - half_width * vy),
    )
    return EmbryoGeometry(
        center_px=(cx, cy),
        angle_rad=angle,
        length_px=length_px,
        width_px=width_px,
        axis_endpoints_px=axis_endpoints,
        grasp_points_px=grasp_points,
        confidence=float(box.confidence),
    )
