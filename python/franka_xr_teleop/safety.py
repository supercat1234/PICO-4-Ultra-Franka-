"""Cartesian target validation and deterministic motion limits."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation


class UnsafeTargetError(ValueError):
    """Raised when a target cannot safely be accepted or limited."""


class SafetyViolation(UnsafeTargetError):
    """Raised when derivative limits and target bounds have no safe solution."""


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


class SafetyLimiter:
    """Validate, envelope-clamp, and rate-limit Cartesian targets."""

    def __init__(
        self,
        max_translation_velocity: float = 0.05,
        max_rotation_velocity: float = 0.3,
        activation_envelope_m: float = 0.15,
        jump_translation_m: float = 0.05,
        jump_rotation_rad: float = float(np.deg2rad(20.0)),
        *,
        max_translation_acceleration: float = 0.2,
        max_rotation_acceleration: float = 1.0,
        max_translation_jerk: float = 1.0,
        max_rotation_jerk: float = 5.0,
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
        self.max_translation_acceleration = _positive(
            "max_translation_acceleration", max_translation_acceleration
        )
        self.max_rotation_acceleration = _positive(
            "max_rotation_acceleration", max_rotation_acceleration
        )
        self.max_translation_jerk = _positive(
            "max_translation_jerk", max_translation_jerk
        )
        self.max_rotation_jerk = _positive(
            "max_rotation_jerk", max_rotation_jerk
        )
        self.reset()

    def reset(self) -> None:
        """Clear raw-target and derivative history for a new activation."""
        self._translation_velocity = np.zeros(3)
        self._rotation_velocity = np.zeros(3)
        self._translation_acceleration = np.zeros(3)
        self._rotation_acceleration = np.zeros(3)

    @staticmethod
    def _conservative(limit: float) -> float:
        return max(0.0, limit - 1e-12)

    @staticmethod
    def _intersect_ray_with_ball(
        lower: float,
        upper: float,
        direction: np.ndarray,
        center: np.ndarray,
        radius: float,
    ) -> tuple[float, float]:
        projection = float(direction @ center)
        perpendicular_squared = float(center @ center) - projection**2
        remaining_squared = radius**2 - max(0.0, perpendicular_squared)
        if remaining_squared < -1e-15:
            raise SafetyViolation("no feasible derivative-limited target step")
        half_width = float(np.sqrt(max(0.0, remaining_squared)))
        lower = max(lower, projection - half_width)
        upper = min(upper, projection + half_width)
        if lower > upper:
            raise SafetyViolation("no feasible derivative-limited target step")
        return lower, upper

    @classmethod
    def _has_feasible_followup(
        cls,
        speed: float,
        direction: np.ndarray,
        distance: float,
        dt_s: float,
        max_velocity: float,
        previous_velocity: np.ndarray,
        max_acceleration: float,
        max_jerk: float,
    ) -> bool:
        velocity = direction * speed
        acceleration = (velocity - previous_velocity) / dt_s
        remaining = max(0.0, distance - speed * dt_s)
        if remaining <= 1e-15:
            next_velocity = np.zeros(3)
            next_acceleration = (next_velocity - velocity) / dt_s
            next_jerk = (next_acceleration - acceleration) / dt_s
            return bool(
                np.linalg.norm(next_acceleration) <= max_acceleration
                and np.linalg.norm(next_jerk) <= max_jerk
            )

        try:
            lower, upper = cls._intersect_ray_with_ball(
                0.0,
                min(cls._conservative(max_velocity), remaining / dt_s),
                direction,
                velocity,
                cls._conservative(max_acceleration * dt_s),
            )
            cls._intersect_ray_with_ball(
                lower,
                upper,
                direction,
                velocity + acceleration * dt_s,
                cls._conservative(max_jerk * dt_s**2),
            )
        except SafetyViolation:
            return False
        return True

    @classmethod
    def _rate_step(
        cls,
        delta: np.ndarray,
        dt_s: float,
        max_velocity: float,
        previous_velocity: np.ndarray,
        previous_acceleration: np.ndarray,
        max_acceleration: float,
        max_jerk: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-15:
            velocity = np.zeros(3)
        else:
            direction = delta / distance
            lower = 0.0
            upper = min(cls._conservative(max_velocity), distance / dt_s)
            lower, upper = cls._intersect_ray_with_ball(
                lower,
                upper,
                direction,
                previous_velocity,
                cls._conservative(max_acceleration * dt_s),
            )
            lower, upper = cls._intersect_ray_with_ball(
                lower,
                upper,
                direction,
                previous_velocity + previous_acceleration * dt_s,
                cls._conservative(max_jerk * dt_s**2),
            )
            speed = upper
            if not cls._has_feasible_followup(
                speed,
                direction,
                distance,
                dt_s,
                max_velocity,
                previous_velocity,
                max_acceleration,
                max_jerk,
            ):
                if not cls._has_feasible_followup(
                    lower,
                    direction,
                    distance,
                    dt_s,
                    max_velocity,
                    previous_velocity,
                    max_acceleration,
                    max_jerk,
                ):
                    raise SafetyViolation("no feasible derivative-limited target step")
                infeasible = speed
                feasible = lower
                for _ in range(60):
                    candidate = (feasible + infeasible) / 2.0
                    if cls._has_feasible_followup(
                        candidate,
                        direction,
                        distance,
                        dt_s,
                        max_velocity,
                        previous_velocity,
                        max_acceleration,
                        max_jerk,
                    ):
                        feasible = candidate
                    else:
                        infeasible = candidate
                speed = feasible
            velocity = direction * speed

        acceleration = (velocity - previous_velocity) / dt_s
        jerk = (acceleration - previous_acceleration) / dt_s
        if np.linalg.norm(velocity) > max_velocity:
            raise SafetyViolation("no feasible velocity-limited target step")
        if np.linalg.norm(acceleration) > max_acceleration:
            raise SafetyViolation("no feasible acceleration-limited target step")
        if np.linalg.norm(jerk) > max_jerk:
            raise SafetyViolation("no feasible jerk-limited target step")
        step = velocity * dt_s
        if np.linalg.norm(step) > distance + 1e-12:
            raise SafetyViolation("no feasible step without target overshoot")
        return step, velocity, acceleration

    def limit(
        self,
        reference: np.ndarray,
        previous: np.ndarray,
        requested: np.ndarray,
        dt_s: float,
        *,
        raw_previous_xr: np.ndarray,
        raw_current_xr: np.ndarray,
    ) -> np.ndarray:
        """Return a safe target using consecutive, unscaled XR poses for jumps.

        On the first active frame, callers pass the captured XR reference as both
        ``raw_previous_xr`` and ``raw_current_xr``. Later calls must pass the two
        consecutive raw XR samples; jump checks therefore happen before mapping
        scales can attenuate them.
        """
        reference_array = _transform(reference, "reference")
        previous_array = _transform(previous, "previous")
        requested_array = _transform(requested, "requested")
        raw_previous_array = _transform(raw_previous_xr, "raw_previous_xr")
        raw_current_array = _transform(raw_current_xr, "raw_current_xr")
        try:
            dt = _positive("dt_s", dt_s)
        except ValueError as exc:
            raise UnsafeTargetError(str(exc)) from exc

        raw_translation = raw_current_array[:3, 3] - raw_previous_array[:3, 3]
        raw_rotation = Rotation.from_matrix(
            raw_current_array[:3, :3] @ raw_previous_array[:3, :3].T
        ).magnitude()
        if np.linalg.norm(raw_translation) > self.jump_translation_m:
            raise UnsafeTargetError("raw XR translation jump exceeds configured limit")
        if raw_rotation > self.jump_rotation_rad:
            raise UnsafeTargetError("raw XR rotation jump exceeds configured limit")

        envelope_minimum = reference_array[:3, 3] - self.activation_envelope_m
        envelope_maximum = reference_array[:3, 3] + self.activation_envelope_m
        if np.any(previous_array[:3, 3] < envelope_minimum - 1e-10) or np.any(
            previous_array[:3, 3] > envelope_maximum + 1e-10
        ):
            raise SafetyViolation("previous target is outside activation envelope")
        envelope_position = np.clip(
            requested_array[:3, 3],
            envelope_minimum,
            envelope_maximum,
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

        self._translation_velocity = translation_velocity
        self._rotation_velocity = rotation_velocity
        self._translation_acceleration = translation_acceleration
        self._rotation_acceleration = rotation_acceleration
        return limited
