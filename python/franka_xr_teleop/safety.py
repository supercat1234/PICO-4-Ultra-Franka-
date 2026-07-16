"""Cartesian target validation and deterministic motion limits."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation


class UnsafeTargetError(ValueError):
    """Raised when a target cannot safely be accepted or limited."""


def _transform(value: object, name: str) -> np.ndarray:
    try:
        result = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise UnsafeTargetError(f"{name} must contain numeric values") from exc
    if result.shape != (4, 4):
        raise UnsafeTargetError(f"{name} must have shape (4, 4)")
    if not np.all(np.isfinite(result)):
        raise UnsafeTargetError(f"{name} must contain only finite values")
    if not np.allclose(result[3], [0.0, 0.0, 0.0, 1.0], atol=1e-9):
        raise UnsafeTargetError(f"{name} must be a homogeneous transform")
    rotation = result[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7) or not np.isclose(
        np.linalg.det(rotation), 1.0, atol=1e-7
    ):
        raise UnsafeTargetError(
            f"{name} rotation must be orthonormal with determinant +1"
        )
    return result


def _positive(name: str, value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not np.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _optional_positive(name: str, value: object | None) -> float | None:
    if value is None:
        return None
    return _positive(name, value)


def _clamp_norm(vector: np.ndarray, maximum: float) -> np.ndarray:
    magnitude = float(np.linalg.norm(vector))
    if magnitude <= maximum or magnitude == 0.0:
        return vector.copy()
    return vector * (maximum / magnitude)


class SafetyLimiter:
    """Validate, envelope-clamp, and rate-limit Cartesian targets."""

    def __init__(
        self,
        max_translation_velocity: float,
        max_rotation_velocity: float,
        activation_envelope_m: float,
        jump_translation_m: float,
        jump_rotation_rad: float,
        *,
        max_translation_acceleration: float | None = None,
        max_rotation_acceleration: float | None = None,
        max_translation_jerk: float | None = None,
        max_rotation_jerk: float | None = None,
    ) -> None:
        self.max_translation_velocity = _positive(
            "max_translation_velocity", max_translation_velocity
        )
        self.max_rotation_velocity = _positive(
            "max_rotation_velocity", max_rotation_velocity
        )
        self.activation_envelope_m = _positive(
            "activation_envelope_m", activation_envelope_m
        )
        self.jump_translation_m = _positive(
            "jump_translation_m", jump_translation_m
        )
        self.jump_rotation_rad = _positive("jump_rotation_rad", jump_rotation_rad)
        self.max_translation_acceleration = _optional_positive(
            "max_translation_acceleration", max_translation_acceleration
        )
        self.max_rotation_acceleration = _optional_positive(
            "max_rotation_acceleration", max_rotation_acceleration
        )
        self.max_translation_jerk = _optional_positive(
            "max_translation_jerk", max_translation_jerk
        )
        self.max_rotation_jerk = _optional_positive(
            "max_rotation_jerk", max_rotation_jerk
        )
        self.reset()

    def reset(self) -> None:
        """Clear raw-target and derivative history for a new activation."""
        self._last_requested: np.ndarray | None = None
        self._translation_velocity = np.zeros(3)
        self._rotation_velocity = np.zeros(3)
        self._translation_acceleration = np.zeros(3)
        self._rotation_acceleration = np.zeros(3)

    @staticmethod
    def _rate_step(
        delta: np.ndarray,
        dt_s: float,
        max_velocity: float,
        previous_velocity: np.ndarray,
        previous_acceleration: np.ndarray,
        max_acceleration: float | None,
        max_jerk: float | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        velocity = _clamp_norm(delta / dt_s, max_velocity)
        if max_acceleration is None and max_jerk is None:
            return velocity * dt_s, velocity, np.zeros(3)

        acceleration = (velocity - previous_velocity) / dt_s
        if max_acceleration is not None:
            acceleration = _clamp_norm(acceleration, max_acceleration)
        if max_jerk is not None:
            acceleration_change = acceleration - previous_acceleration
            acceleration = previous_acceleration + _clamp_norm(
                acceleration_change, max_jerk * dt_s
            )
        new_velocity = previous_velocity + acceleration * dt_s
        new_velocity = _clamp_norm(new_velocity, max_velocity)
        return new_velocity * dt_s, new_velocity, acceleration

    def limit(
        self,
        reference: np.ndarray,
        previous: np.ndarray,
        requested: np.ndarray,
        dt_s: float,
    ) -> np.ndarray:
        """Return a new safe target without mutating any input transform."""
        reference_array = _transform(reference, "reference")
        previous_array = _transform(previous, "previous")
        requested_array = _transform(requested, "requested")
        try:
            dt = _positive("dt_s", dt_s)
        except ValueError as exc:
            raise UnsafeTargetError(str(exc)) from exc

        raw_reference = (
            previous_array if self._last_requested is None else self._last_requested
        )
        raw_translation = requested_array[:3, 3] - raw_reference[:3, 3]
        raw_rotation = Rotation.from_matrix(
            requested_array[:3, :3] @ raw_reference[:3, :3].T
        ).magnitude()
        if np.linalg.norm(raw_translation) > self.jump_translation_m:
            raise UnsafeTargetError("raw translation jump exceeds configured limit")
        if raw_rotation > self.jump_rotation_rad:
            raise UnsafeTargetError("raw rotation jump exceeds configured limit")

        envelope_position = np.clip(
            requested_array[:3, 3],
            reference_array[:3, 3] - self.activation_envelope_m,
            reference_array[:3, 3] + self.activation_envelope_m,
        )
        translation_step, translation_velocity, translation_acceleration = (
            self._rate_step(
                envelope_position - previous_array[:3, 3],
                dt,
                self.max_translation_velocity,
                self._translation_velocity,
                self._translation_acceleration,
                self.max_translation_acceleration,
                self.max_translation_jerk,
            )
        )

        rotation_delta = Rotation.from_matrix(
            requested_array[:3, :3] @ previous_array[:3, :3].T
        ).as_rotvec()
        rotation_step, rotation_velocity, rotation_acceleration = self._rate_step(
            rotation_delta,
            dt,
            self.max_rotation_velocity,
            self._rotation_velocity,
            self._rotation_acceleration,
            self.max_rotation_acceleration,
            self.max_rotation_jerk,
        )

        limited = np.eye(4)
        limited[:3, 3] = previous_array[:3, 3] + translation_step
        limited[:3, :3] = (
            Rotation.from_rotvec(rotation_step).as_matrix()
            @ previous_array[:3, :3]
        )

        self._last_requested = requested_array.copy()
        self._translation_velocity = translation_velocity
        self._rotation_velocity = rotation_velocity
        self._translation_acceleration = translation_acceleration
        self._rotation_acceleration = rotation_acceleration
        return limited
