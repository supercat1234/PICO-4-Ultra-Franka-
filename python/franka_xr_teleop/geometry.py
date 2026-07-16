"""Hardware-independent Cartesian pose conversion and relative XR mapping."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation


_TRANSFORM_SHAPE = (4, 4)


def _as_transform(value: object, *, name: str) -> np.ndarray:
    try:
        transform = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain numeric values") from exc
    if transform.shape != _TRANSFORM_SHAPE:
        raise ValueError(f"{name} must have shape (4, 4)")
    if not np.all(np.isfinite(transform)):
        raise ValueError(f"{name} must contain only finite values")
    if not np.allclose(transform[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise ValueError(f"{name} must be a homogeneous transform")
    rotation = transform[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-7
    ):
        raise ValueError(f"{name} rotation must be orthonormal with determinant +1")
    return transform


def pose7_to_matrix(pose: Sequence[float] | np.ndarray) -> np.ndarray:
    """Convert an ``[x, y, z, qx, qy, qz, qw]`` pose to a transform."""
    try:
        pose_array = np.asarray(pose, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("pose must contain numeric values") from exc
    if pose_array.shape != (7,):
        raise ValueError("pose must have shape (7,)")
    if not np.all(np.isfinite(pose_array)):
        raise ValueError("pose must contain only finite values")
    quaternion_norm = np.linalg.norm(pose_array[3:])
    if quaternion_norm <= np.finfo(float).eps:
        raise ValueError("pose quaternion must be non-zero")
    if not np.isclose(quaternion_norm, 1.0, atol=1e-6):
        raise ValueError("pose quaternion must have unit norm")

    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_quat(pose_array[3:]).as_matrix()
    transform[:3, 3] = pose_array[:3]
    return transform


def matrix_to_pose7(matrix: np.ndarray) -> np.ndarray:
    """Convert a homogeneous transform to ``xyz + xyzw`` pose order."""
    transform = _as_transform(matrix, name="matrix")
    return np.concatenate(
        (transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_quat())
    )


def matrix_to_action6(matrix: np.ndarray) -> np.ndarray:
    """Convert a homogeneous transform to ``xyz + rotation-vector`` action."""
    transform = _as_transform(matrix, name="matrix")
    return np.concatenate(
        (transform[:3, 3], Rotation.from_matrix(transform[:3, :3]).as_rotvec())
    )


class RelativePoseMapper:
    """Map XR motion relative to captured XR and robot reference poses."""

    def __init__(
        self,
        xr_to_robot: np.ndarray,
        position_scale: float,
        rotation_scale: float,
    ) -> None:
        axis_map = np.asarray(xr_to_robot, dtype=float)
        if axis_map.shape != (3, 3) or not np.all(np.isfinite(axis_map)):
            raise ValueError("xr_to_robot must be a finite (3, 3) matrix")
        if not np.allclose(axis_map.T @ axis_map, np.eye(3), atol=1e-7):
            raise ValueError("xr_to_robot must be orthonormal")
        if not np.isclose(np.linalg.det(axis_map), 1.0, atol=1e-7):
            raise ValueError("xr_to_robot must have determinant +1")
        for name, value in (
            ("position_scale", position_scale),
            ("rotation_scale", rotation_scale),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")

        self._xr_to_robot = axis_map.copy()
        self._position_scale = float(position_scale)
        self._rotation_scale = float(rotation_scale)
        self._xr_reference: np.ndarray | None = None
        self._robot_reference: np.ndarray | None = None

    def capture(self, xr_reference: np.ndarray, robot_reference: np.ndarray) -> None:
        """Capture independent copies of the current XR and robot references."""
        captured_xr = _as_transform(xr_reference, name="xr_reference").copy()
        captured_robot = _as_transform(
            robot_reference, name="robot_reference"
        ).copy()
        self._xr_reference = captured_xr
        self._robot_reference = captured_robot

    def target(self, xr_now: np.ndarray) -> np.ndarray:
        """Return the robot target corresponding to the current XR pose."""
        if self._xr_reference is None or self._robot_reference is None:
            raise RuntimeError("capture() must be called before target()")
        current = _as_transform(xr_now, name="xr_now")
        xr_reference = self._xr_reference
        robot_reference = self._robot_reference

        delta_p_robot = (
            self._position_scale
            * self._xr_to_robot
            @ (current[:3, 3] - xr_reference[:3, 3])
        )
        delta_r_xr = current[:3, :3] @ xr_reference[:3, :3].T
        delta_r_robot = self._xr_to_robot @ delta_r_xr @ self._xr_to_robot.T
        scaled = Rotation.from_rotvec(
            self._rotation_scale
            * Rotation.from_matrix(delta_r_robot).as_rotvec()
        )

        target = np.eye(4)
        target[:3, :3] = scaled.as_matrix() @ robot_reference[:3, :3]
        target[:3, 3] = robot_reference[:3, 3] + delta_p_robot
        return target
