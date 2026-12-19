import math

import numpy as np
import pytest

from mrex_vision.core.geometry import (
    angular_difference_deg,
    angular_error_deg,
    aruco_pose_from_rvec_tvec,
    matrix_to_quaternion_xyzw,
    matrix_to_rotation_vector,
    matrix_to_zyx_euler_deg,
    quaternion_xyzw_to_matrix,
    rotation_angle_deg,
    rotation_vector_to_matrix,
    zyx_euler_deg_to_matrix,
)


def test_rotation_vector_to_matrix_quarter_turn():
    rotation = rotation_vector_to_matrix((0.0, 0.0, math.pi / 2.0))
    np.testing.assert_allclose(rotation @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rotation @ [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], atol=1e-12)


def test_rotation_vector_roundtrip():
    rvec = np.array([0.3, -0.5, 0.2])
    rotation = rotation_vector_to_matrix(rvec)
    back = matrix_to_rotation_vector(rotation)
    np.testing.assert_allclose(rotation_vector_to_matrix(back), rotation, atol=1e-12)


def test_quaternion_roundtrip():
    rotation = zyx_euler_deg_to_matrix(15.0, -30.0, 70.0)
    quaternion = matrix_to_quaternion_xyzw(rotation)
    assert math.isclose(float(np.linalg.norm(quaternion)), 1.0, abs_tol=1e-12)
    np.testing.assert_allclose(quaternion_xyzw_to_matrix(quaternion), rotation, atol=1e-12)


def test_zyx_euler_roundtrip():
    angles = (25.0, -40.0, 65.0)
    rotation = zyx_euler_deg_to_matrix(*angles)
    np.testing.assert_allclose(matrix_to_zyx_euler_deg(rotation), angles, atol=1e-9)


def test_zyx_euler_gimbal_lock_branch():
    rotation = zyx_euler_deg_to_matrix(10.0, 90.0, 20.0)
    rx, ry, rz = matrix_to_zyx_euler_deg(rotation)
    assert rz == 0.0
    np.testing.assert_allclose(zyx_euler_deg_to_matrix(rx, ry, rz), rotation, atol=1e-9)


def test_rotation_angle_deg():
    identity = np.eye(3)
    rot_z_90 = zyx_euler_deg_to_matrix(0.0, 0.0, 90.0)
    assert rotation_angle_deg(identity, rot_z_90) == pytest.approx(90.0)
    assert rotation_angle_deg(rot_z_90, rot_z_90) == pytest.approx(0.0, abs=1e-9)
    assert rotation_angle_deg(identity, zyx_euler_deg_to_matrix(0.0, 0.0, -90.0)) == pytest.approx(90.0)


def test_angular_difference_wraps():
    assert angular_difference_deg(359.0, 1.0) == pytest.approx(-2.0)
    assert angular_error_deg(359.0, 1.0) == pytest.approx(2.0)
    assert angular_error_deg(90.0, 270.0) == pytest.approx(180.0)


def test_aruco_pose_remap_and_mm_conversion():
    pose = aruco_pose_from_rvec_tvec((0.0, 0.0, 0.0), (0.1, -0.2, 0.3))
    expected_rotation = rotation_vector_to_matrix((0.0, 0.0, math.radians(-90.0)))
    np.testing.assert_allclose(pose.rotation, expected_rotation, atol=1e-12)
    assert pose.translation_mm == pytest.approx((100.0, -200.0, 300.0))
