"""Rotation and pose geometry shared by all vision pipelines.

Pure NumPy implementations of the conventions used by the legacy scripts
(OpenCV rotation vectors, ZYX Euler angles, geodesic rotation error, and the
in-plane remap applied to ArUco marker poses).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .types import RigidPose

ARUCO_REMAP_DEG = -90.0


def _matrix3(rotation: np.ndarray) -> np.ndarray:
    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError(f"rotation matrix must be 3x3, got shape {matrix.shape}")
    return matrix


def rotation_vector_to_matrix(rvec: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a rotation vector (axis * angle, radians) to a 3x3 matrix."""
    vector = np.asarray(rvec, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    axis = vector / angle
    skew = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


def matrix_to_quaternion_xyzw(rotation: np.ndarray) -> tuple[float, float, float, float]:
    """Convert a rotation matrix to a unit quaternion ``(x, y, z, w)``."""
    r = _matrix3(rotation)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm < 1e-12:
        raise ValueError("rotation matrix produced a zero quaternion")
    return (float(x / norm), float(y / norm), float(z / norm), float(w / norm))


def quaternion_xyzw_to_matrix(quaternion: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert a quaternion ``(x, y, z, w)`` to a 3x3 rotation matrix."""
    q = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        raise ValueError("quaternion must be non-zero")
    x, y, z, w = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def matrix_to_rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a rotation vector with angle in ``[0, pi]``."""
    x, y, z, w = matrix_to_quaternion_xyzw(rotation)
    if w < 0.0:
        x, y, z, w = -x, -y, -z, -w
    norm = math.sqrt(x * x + y * y + z * z)
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(norm, w)
    return np.array([x, y, z], dtype=np.float64) * (angle / norm)


def zyx_euler_deg_to_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Build ``R = Rz(rz) @ Ry(ry) @ Rx(rx)`` from ZYX Euler angles in degrees."""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ],
        dtype=np.float64,
    )


def matrix_to_zyx_euler_deg(rotation: np.ndarray) -> tuple[float, float, float]:
    """Extract ZYX Euler angles ``(rx, ry, rz)`` in degrees from a rotation matrix."""
    r = _matrix3(rotation)
    sy = math.sqrt(r[0, 0] * r[0, 0] + r[1, 0] * r[1, 0])
    singular = sy < 1e-6
    if not singular:
        rad_x = math.atan2(r[2, 1], r[2, 2])
        rad_y = math.atan2(-r[2, 0], sy)
        rad_z = math.atan2(r[1, 0], r[0, 0])
    else:
        rad_x = math.atan2(-r[1, 2], r[1, 1])
        rad_y = math.atan2(-r[2, 0], sy)
        rad_z = 0.0
    return (math.degrees(rad_x), math.degrees(rad_y), math.degrees(rad_z))


def rotation_angle_deg(rotation_a: np.ndarray, rotation_b: np.ndarray) -> float:
    """Geodesic angle between two rotations, in degrees (``[0, 180]``)."""
    relative = _matrix3(rotation_a).T @ _matrix3(rotation_b)
    cosine = (float(np.trace(relative)) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def angular_difference_deg(current_deg: float, target_deg: float) -> float:
    """Signed shortest difference ``current - target`` in ``[-180, 180)``."""
    return (current_deg - target_deg + 180.0) % 360.0 - 180.0


def angular_error_deg(current_deg: float, target_deg: float) -> float:
    """Absolute shortest difference between two angles, in ``[0, 180]``."""
    return abs(angular_difference_deg(current_deg, target_deg))


def aruco_pose_from_rvec_tvec(
    rvec: Sequence[float] | np.ndarray,
    tvec_m: Sequence[float] | np.ndarray,
    remap_deg: float = ARUCO_REMAP_DEG,
) -> RigidPose:
    """Convert a solvePnP result (metres) into the display/tool frame (mm).

    Matches ``transformed_pose_from_rvec_tvec`` from the legacy tracker: the
    marker rotation is right-multiplied by a fixed in-plane rotation before
    further use.
    """
    rotation = rotation_vector_to_matrix(rvec)
    if remap_deg:
        remap = rotation_vector_to_matrix((0.0, 0.0, math.radians(remap_deg)))
        rotation = rotation @ remap
    translation = np.asarray(tvec_m, dtype=np.float64).reshape(3) * 1000.0
    return RigidPose(
        rotation=rotation,
        translation_mm=(float(translation[0]), float(translation[1]), float(translation[2])),
    )
