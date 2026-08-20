"""Hardware-independent Cartesian pose conversion and relative XR mapping."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation


_TRANSFORM_SHAPE = (4, 4)
_FRONT_FACING_WORLD_TO_FRANKA = np.diag([-1.0, -1.0, 1.0])


def _positive_real(value: object, *, name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0.0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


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


def front_facing_franka_axis_map(xr_to_world: np.ndarray) -> np.ndarray:
    """Compose the XR sample world frame with a front-facing Franka base.

    XRoboToolkit's sample ``R_HEADSET_TO_WORLD`` produces a forward-left-up
    operator frame. A Franka viewed from the front has the opposite horizontal
    X/Y directions, while Z remains up.
    """
    axis_map = np.asarray(xr_to_world, dtype=float)
    if axis_map.shape != (3, 3) or not np.all(np.isfinite(axis_map)):
        raise ValueError("xr_to_world must be a finite (3, 3) matrix")
    result = _FRONT_FACING_WORLD_TO_FRANKA @ axis_map
    if not np.allclose(result.T @ result, np.eye(3), atol=1e-7) or not np.isclose(
        np.linalg.det(result), 1.0, atol=1e-7
    ):
        raise ValueError("xr_to_world must be a proper rotation matrix")
    return result


class XrPoseStabilizer:
    """Suppress small tracking noise and low-pass larger raw XR pose changes."""

    def __init__(
        self,
        translation_deadband_m: float,
        rotation_deadband_rad: float,
        alpha: float,
    ) -> None:
        self.translation_deadband_m = _positive_real(
            translation_deadband_m, name="translation_deadband_m"
        )
        self.rotation_deadband_rad = _positive_real(
            rotation_deadband_rad, name="rotation_deadband_rad"
        )
        if (
            isinstance(alpha, bool)
            or not isinstance(alpha, Real)
            or not np.isfinite(alpha)
            or not 0.0 < alpha <= 1.0
        ):
            raise ValueError("alpha must be within (0, 1]")
        self.alpha = float(alpha)
        self._filtered: np.ndarray | None = None

    def reset(self, pose: np.ndarray) -> np.ndarray:
        self._filtered = _as_transform(pose, name="pose").copy()
        return self._filtered.copy()

    def update(self, pose: np.ndarray) -> np.ndarray:
        current = _as_transform(pose, name="pose")
        if self._filtered is None:
            return self.reset(current)

        delta_translation = current[:3, 3] - self._filtered[:3, 3]
        if np.linalg.norm(delta_translation) > self.translation_deadband_m:
            self._filtered[:3, 3] += self.alpha * delta_translation

        delta_rotation = current[:3, :3] @ self._filtered[:3, :3].T
        rotation_vector = Rotation.from_matrix(delta_rotation).as_rotvec()
        if np.linalg.norm(rotation_vector) > self.rotation_deadband_rad:
            self._filtered[:3, :3] = (
                Rotation.from_rotvec(self.alpha * rotation_vector).as_matrix()
                @ self._filtered[:3, :3]
            )
        return self._filtered.copy()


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

    def target(
        self,
        xr_now: np.ndarray,
        *,
        translation_enabled: bool = True,
        rotation_enabled: bool = True,
    ) -> np.ndarray:
        """Return a target with independently clutched translation and rotation."""
        if self._xr_reference is None or self._robot_reference is None:
            raise RuntimeError("capture() must be called before target()")
        if type(translation_enabled) is not bool:
            raise ValueError("translation_enabled must be a boolean")
        if type(rotation_enabled) is not bool:
            raise ValueError("rotation_enabled must be a boolean")
        current = _as_transform(xr_now, name="xr_now")
        xr_reference = self._xr_reference
        robot_reference = self._robot_reference

        delta_p_robot = np.zeros(3)
        if translation_enabled:
            delta_p_robot = (
                self._position_scale
                * self._xr_to_robot
                @ (current[:3, 3] - xr_reference[:3, 3])
            )

        scaled_rotation = np.eye(3)
        if rotation_enabled:
            delta_r_xr = current[:3, :3] @ xr_reference[:3, :3].T
            delta_r_robot = self._xr_to_robot @ delta_r_xr @ self._xr_to_robot.T
            scaled_rotation = Rotation.from_rotvec(
                self._rotation_scale
                * Rotation.from_matrix(delta_r_robot).as_rotvec()
            ).as_matrix()

        target = np.eye(4)
        target[:3, :3] = scaled_rotation @ robot_reference[:3, :3]
        target[:3, 3] = robot_reference[:3, 3] + delta_p_robot
        return target

    def align_translation_reference(
        self,
        xr_now: np.ndarray,
        accepted_robot_position: Sequence[float] | np.ndarray,
    ) -> None:
        """Discard translation overshoot while preserving the robot envelope.

        After a target is clamped, remap the current XR position exactly onto
        the accepted boundary. A subsequent reverse hand movement therefore
        moves the target immediately instead of first traversing hidden
        out-of-envelope distance.
        """
        if self._xr_reference is None or self._robot_reference is None:
            raise RuntimeError("capture() must be called before alignment")
        current = _as_transform(xr_now, name="xr_now")
        try:
            accepted = np.asarray(accepted_robot_position, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "accepted_robot_position must contain numeric values"
            ) from exc
        if accepted.shape != (3,) or not np.all(np.isfinite(accepted)):
            raise ValueError("accepted_robot_position must be a finite 3-vector")
        if self._position_scale == 0.0:
            return
        accepted_delta_robot = accepted - self._robot_reference[:3, 3]
        accepted_delta_xr = (
            self._xr_to_robot.T @ accepted_delta_robot / self._position_scale
        )
        self._xr_reference[:3, 3] = current[:3, 3] - accepted_delta_xr
