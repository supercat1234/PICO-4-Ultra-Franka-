"""Geometric validation for Cartesian teleoperation goals."""

from __future__ import annotations

from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation


class UnsafeTargetError(ValueError):
    """Raised when a target cannot safely be accepted."""


class SafetyViolation(UnsafeTargetError):
    """Raised when a Cartesian target violates a configured bound."""


class XrTrackingJumpError(UnsafeTargetError):
    """Raised when consecutive XR poses are not a continuous tracking stream."""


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
    """Reject XR jumps and bound target lead from the measured EE pose."""

    def __init__(
        self,
        activation_envelope_m: float = 0.15,
        jump_translation_m: float = 0.05,
        jump_rotation_rad: float = float(np.deg2rad(20.0)),
    ) -> None:
        self.activation_envelope_m = _positive(
            "activation_envelope_m", activation_envelope_m
        )
        self.jump_translation_m = _positive(
            "jump_translation_m", jump_translation_m
        )
        self.jump_rotation_rad = _positive("jump_rotation_rad", jump_rotation_rad)

    def limit(
        self,
        envelope_center: np.ndarray,
        requested: np.ndarray,
        *,
        raw_previous_xr: np.ndarray,
        raw_current_xr: np.ndarray,
    ) -> np.ndarray:
        """Return a validated goal; the 1 kHz bridge owns derivative limiting."""
        center_array = _transform(envelope_center, "envelope_center")
        requested_array = _transform(requested, "requested")
        raw_previous_array = _transform(raw_previous_xr, "raw_previous_xr")
        raw_current_array = _transform(raw_current_xr, "raw_current_xr")

        raw_translation = raw_current_array[:3, 3] - raw_previous_array[:3, 3]
        raw_rotation = Rotation.from_matrix(
            raw_current_array[:3, :3] @ raw_previous_array[:3, :3].T
        ).magnitude()
        if np.linalg.norm(raw_translation) > self.jump_translation_m:
            raise XrTrackingJumpError(
                "raw XR translation jump exceeds configured limit"
            )
        if raw_rotation > self.jump_rotation_rad:
            raise XrTrackingJumpError("raw XR rotation jump exceeds configured limit")

        limited = requested_array.copy()
        offset = requested_array[:3, 3] - center_array[:3, 3]
        distance = np.linalg.norm(offset)
        if distance > self.activation_envelope_m:
            limited[:3, 3] = center_array[:3, 3] + (
                offset * self.activation_envelope_m / distance
            )
        return limited


__all__ = [
    "SafetyLimiter",
    "SafetyViolation",
    "UnsafeTargetError",
    "XrTrackingJumpError",
]
