import math

import pytest

from mrex_vision.core.embryo_model import embryo_geometry_from_box, normalize_axis_angle
from mrex_vision.core.types import RotatedBox


def test_normalize_axis_angle_maps_to_half_open_interval():
    assert normalize_axis_angle(0.0) == pytest.approx(0.0)
    assert normalize_axis_angle(math.pi / 2.0) == pytest.approx(math.pi / 2.0)
    assert normalize_axis_angle(-math.pi / 2.0) == pytest.approx(math.pi / 2.0)
    assert normalize_axis_angle(math.pi) == pytest.approx(0.0, abs=1e-12)
    assert normalize_axis_angle(2.0 * math.pi + 0.3) == pytest.approx(0.3)


def test_geometry_with_long_axis_as_width():
    geometry = embryo_geometry_from_box(
        RotatedBox(xc=100.0, yc=50.0, width=80.0, height=20.0, angle_rad=0.3, confidence=0.9)
    )
    assert geometry.center_px == pytest.approx((100.0, 50.0))
    assert geometry.length_px == pytest.approx(80.0)
    assert geometry.width_px == pytest.approx(20.0)
    assert geometry.grip_width_px == pytest.approx(20.0)
    assert geometry.angle_rad == pytest.approx(0.3)
    assert geometry.confidence == pytest.approx(0.9)
    assert geometry.anterior_pole_px is None

    ux, uy = math.cos(0.3), math.sin(0.3)
    assert geometry.axis_endpoints_px[0] == pytest.approx((100.0 + 40.0 * ux, 50.0 + 40.0 * uy))
    assert geometry.axis_endpoints_px[1] == pytest.approx((100.0 - 40.0 * ux, 50.0 - 40.0 * uy))
    assert geometry.grasp_points_px[0] == pytest.approx((100.0 - 10.0 * uy, 50.0 + 10.0 * ux))
    assert geometry.grasp_points_px[1] == pytest.approx((100.0 + 10.0 * uy, 50.0 - 10.0 * ux))


def test_swapped_axes_rotate_angle_by_ninety_degrees():
    geometry = embryo_geometry_from_box(RotatedBox(xc=0.0, yc=0.0, width=20.0, height=80.0, angle_rad=0.1))
    assert geometry.length_px == pytest.approx(80.0)
    assert geometry.width_px == pytest.approx(20.0)
    assert geometry.angle_rad == pytest.approx(normalize_axis_angle(0.1 + math.pi / 2.0))


def test_grasp_points_are_perpendicular_to_long_axis():
    geometry = embryo_geometry_from_box(
        RotatedBox(xc=10.0, yc=-5.0, width=100.0, height=30.0, angle_rad=-0.7)
    )
    cx, cy = geometry.center_px
    axis_dir = (geometry.axis_endpoints_px[0][0] - cx, geometry.axis_endpoints_px[0][1] - cy)
    grasp_dir = (geometry.grasp_points_px[0][0] - cx, geometry.grasp_points_px[0][1] - cy)
    dot = axis_dir[0] * grasp_dir[0] + axis_dir[1] * grasp_dir[1]
    assert dot == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("width,height", [(0.0, 10.0), (10.0, 0.0), (-5.0, 10.0)])
def test_non_positive_dimensions_are_rejected(width, height):
    with pytest.raises(ValueError, match="dimensions"):
        embryo_geometry_from_box(RotatedBox(xc=0.0, yc=0.0, width=width, height=height, angle_rad=0.0))
