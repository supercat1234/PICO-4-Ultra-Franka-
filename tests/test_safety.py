from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from franka_xr_teleop.config import load_config
from franka_xr_teleop.geometry import RelativePoseMapper
from franka_xr_teleop.safety import (
    SafetyLimiter,
    SafetyViolation,
    UnsafeTargetError,
)


def _pose(*, xyz=(0.0, 0.0, 0.0), rotvec=(0.0, 0.0, 0.0)):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    result[:3, 3] = xyz
    return result


def _limit(limiter, reference, previous, requested, *, dt_s=0.1):
    raw = np.eye(4)
    return limiter.limit(
        reference,
        previous,
        requested,
        dt_s=dt_s,
        raw_previous_xr=raw,
        raw_current_xr=raw,
    )


def test_raw_xr_translation_jump_is_rejected_before_position_scale():
    mapper = RelativePoseMapper(np.eye(3), position_scale=0.5, rotation_scale=0.5)
    mapper.capture(np.eye(4), np.eye(4))
    raw_previous = np.eye(4)
    raw_current = _pose(xyz=(0.08, 0, 0))
    requested = mapper.target(raw_current)
    limiter = SafetyLimiter()

    with pytest.raises(UnsafeTargetError, match="raw XR translation jump"):
        limiter.limit(
            np.eye(4),
            np.eye(4),
            requested,
            dt_s=0.1,
            raw_previous_xr=raw_previous,
            raw_current_xr=raw_current,
        )


def test_raw_xr_rotation_jump_is_rejected_before_rotation_scale():
    mapper = RelativePoseMapper(np.eye(3), position_scale=0.5, rotation_scale=0.5)
    mapper.capture(np.eye(4), np.eye(4))
    raw_previous = np.eye(4)
    raw_current = _pose(rotvec=(0, 0, np.deg2rad(30)))
    requested = mapper.target(raw_current)
    limiter = SafetyLimiter()

    with pytest.raises(UnsafeTargetError, match="raw XR rotation jump"):
        limiter.limit(
            np.eye(4),
            np.eye(4),
            requested,
            dt_s=0.1,
            raw_previous_xr=raw_previous,
            raw_current_xr=raw_current,
        )


def test_limiter_defaults_enable_all_approved_derivative_limits():
    limiter = SafetyLimiter()

    assert limiter.max_translation_velocity == pytest.approx(0.05)
    assert limiter.max_rotation_velocity == pytest.approx(0.3)
    assert limiter.max_translation_acceleration == pytest.approx(0.2)
    assert limiter.max_rotation_acceleration == pytest.approx(1.0)
    assert limiter.max_translation_jerk == pytest.approx(1.0)
    assert limiter.max_rotation_jerk == pytest.approx(5.0)


@pytest.mark.parametrize(
    "field_name",
    [
        "max_translation_acceleration",
        "max_rotation_acceleration",
        "max_translation_jerk",
        "max_rotation_jerk",
    ],
)
def test_none_cannot_disable_derivative_limits(field_name):
    with pytest.raises(ValueError, match=field_name):
        SafetyLimiter(**{field_name: None})


def test_raw_xr_jump_inputs_are_required_by_the_production_interface():
    limiter = SafetyLimiter()

    with pytest.raises(TypeError, match="raw_previous_xr"):
        limiter.limit(np.eye(4), np.eye(4), np.eye(4), dt_s=0.1)


def test_nonzero_velocity_near_target_raises_instead_of_overshooting():
    limiter = SafetyLimiter(
        max_translation_velocity=0.5,
        max_rotation_velocity=0.5,
        activation_envelope_m=0.15,
        jump_translation_m=0.05,
        jump_rotation_rad=np.deg2rad(20),
        max_translation_acceleration=1.0,
        max_rotation_acceleration=1.0,
        max_translation_jerk=10.0,
        max_rotation_jerk=10.0,
    )
    raw = np.eye(4)
    previous = np.eye(4)
    far_target = _pose(xyz=(0.15, 0, 0))
    for _ in range(4):
        previous = limiter.limit(
            np.eye(4),
            previous,
            far_target,
            dt_s=0.1,
            raw_previous_xr=raw,
            raw_current_xr=raw,
        )
    close_target = _pose(xyz=(previous[0, 3] - 0.001, 0, 0))

    with pytest.raises(SafetyViolation, match="no feasible"):
        limiter.limit(
            np.eye(4),
            previous,
            close_target,
            dt_s=0.1,
            raw_previous_xr=raw,
            raw_current_xr=raw,
        )


def test_continuous_outputs_obey_actual_velocity_acceleration_and_jerk_limits():
    dt_s = 0.1
    limiter = SafetyLimiter()
    raw = np.eye(4)
    previous = np.eye(4)
    outputs = [previous.copy()]
    target = _pose(xyz=(0.15, 0, 0))
    for _ in range(12):
        previous = limiter.limit(
            np.eye(4),
            previous,
            target,
            dt_s=dt_s,
            raw_previous_xr=raw,
            raw_current_xr=raw,
        )
        outputs.append(previous)

    positions = np.array([output[:3, 3] for output in outputs])
    velocities = np.diff(positions, axis=0) / dt_s
    accelerations = np.diff(np.vstack(([0.0, 0.0, 0.0], velocities)), axis=0) / dt_s
    jerks = np.diff(
        np.vstack(([0.0, 0.0, 0.0], accelerations)), axis=0
    ) / dt_s
    assert np.all(positions[:, 0] <= 0.15 + 1e-12)
    assert np.max(np.linalg.norm(velocities, axis=1)) <= 0.05 + 1e-12
    assert np.max(np.linalg.norm(accelerations, axis=1)) <= 0.2 + 1e-12
    assert np.max(np.linalg.norm(jerks, axis=1)) <= 1.0 + 1e-12


def test_rotational_outputs_obey_actual_velocity_acceleration_and_jerk_limits():
    dt_s = 0.1
    limiter = SafetyLimiter()
    raw = np.eye(4)
    previous = np.eye(4)
    outputs = [previous.copy()]
    target = _pose(rotvec=(0, 0, 1.0))
    for _ in range(12):
        previous = limiter.limit(
            np.eye(4),
            previous,
            target,
            dt_s=dt_s,
            raw_previous_xr=raw,
            raw_current_xr=raw,
        )
        outputs.append(previous)

    angular_velocities = np.array(
        [
            Rotation.from_matrix(
                current[:3, :3] @ prior[:3, :3].T
            ).as_rotvec()
            / dt_s
            for prior, current in zip(outputs[:-1], outputs[1:], strict=True)
        ]
    )
    angular_accelerations = np.diff(
        np.vstack(([0.0, 0.0, 0.0], angular_velocities)), axis=0
    ) / dt_s
    angular_jerks = np.diff(
        np.vstack(([0.0, 0.0, 0.0], angular_accelerations)), axis=0
    ) / dt_s
    angles = np.array(
        [Rotation.from_matrix(output[:3, :3]).magnitude() for output in outputs]
    )
    assert np.all(angles <= 1.0 + 1e-12)
    assert np.max(np.linalg.norm(angular_velocities, axis=1)) <= 0.3 + 1e-12
    assert np.max(np.linalg.norm(angular_accelerations, axis=1)) <= 1.0 + 1e-12
    assert np.max(np.linalg.norm(angular_jerks, axis=1)) <= 5.0 + 1e-12


def test_internal_derivatives_are_recomputed_from_returned_transform():
    dt_s = 0.1
    limiter = SafetyLimiter()
    reference = _pose(xyz=(0.1, -0.1, 0.05))
    requested = _pose(
        xyz=(0.14, -0.08, 0.02),
        rotvec=(0.3, 0.4, 0.5),
    )

    limited = _limit(limiter, reference, reference, requested, dt_s=dt_s)

    actual_translation_velocity = (
        limited[:3, 3] - reference[:3, 3]
    ) / dt_s
    actual_rotation_velocity = Rotation.from_matrix(
        limited[:3, :3] @ reference[:3, :3].T
    ).as_rotvec() / dt_s
    np.testing.assert_allclose(
        limiter._translation_velocity, actual_translation_velocity
    )
    np.testing.assert_allclose(limiter._rotation_velocity, actual_rotation_velocity)
    np.testing.assert_allclose(
        limiter._translation_acceleration,
        actual_translation_velocity / dt_s,
    )
    np.testing.assert_allclose(
        limiter._rotation_acceleration,
        actual_rotation_velocity / dt_s,
    )


def test_limiter_applies_default_jerk_before_velocity_limit():
    limiter = SafetyLimiter(
        max_translation_velocity=0.05,
        max_rotation_velocity=0.3,
        activation_envelope_m=0.15,
        jump_translation_m=0.05,
        jump_rotation_rad=np.deg2rad(20),
    )
    reference = np.eye(4)
    previous = np.eye(4)
    requested = _pose(xyz=(0.04, 0, 0))
    originals = [value.copy() for value in (reference, previous, requested)]

    limited = _limit(limiter, reference, previous, requested)

    assert limited[0, 3] == pytest.approx(0.001)
    for actual, original in zip(
        (reference, previous, requested), originals, strict=True
    ):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize(
    "raw_current",
    [
        _pose(xyz=(0.051, 0, 0)),
        _pose(rotvec=(0, 0, np.deg2rad(21))),
    ],
)
def test_limiter_rejects_raw_translation_and_rotation_jumps(raw_current):
    limiter = SafetyLimiter(0.05, 0.3, 0.15, 0.05, np.deg2rad(20))

    with pytest.raises(UnsafeTargetError, match="jump"):
        limiter.limit(
            np.eye(4),
            np.eye(4),
            np.eye(4),
            dt_s=0.1,
            raw_previous_xr=np.eye(4),
            raw_current_xr=raw_current,
        )


def test_limiter_clamps_each_translation_axis_to_activation_envelope_first():
    limiter = SafetyLimiter(
        10.0,
        10.0,
        0.15,
        1.0,
        np.pi,
        max_translation_acceleration=1e6,
        max_rotation_acceleration=1e6,
        max_translation_jerk=1e6,
        max_rotation_jerk=1e6,
    )
    reference = _pose(xyz=(1.0, 2.0, 3.0))
    requested = _pose(xyz=(1.4, 1.6, 3.4))

    limited = _limit(limiter, reference, reference, requested, dt_s=1.0)

    np.testing.assert_allclose(limited[:3, 3], [1.15, 1.85, 3.15])


def test_limiter_clamps_rotation_velocity_by_shortest_rotation():
    limiter = SafetyLimiter(
        1.0,
        0.3,
        1.0,
        1.0,
        np.pi,
        max_translation_acceleration=1e6,
        max_rotation_acceleration=1e6,
        max_translation_jerk=1e6,
        max_rotation_jerk=1e6,
    )

    limited = _limit(
        limiter, np.eye(4), np.eye(4), _pose(rotvec=(0, 0, 0.2))
    )

    np.testing.assert_allclose(
        Rotation.from_matrix(limited[:3, :3]).as_rotvec(), [0, 0, 0.03], atol=1e-9
    )


def test_explicit_acceleration_and_jerk_limits_are_applied():
    limiter = SafetyLimiter(
        10.0,
        10.0,
        1.0,
        1.0,
        np.pi,
        max_translation_acceleration=2.0,
        max_rotation_acceleration=4.0,
        max_translation_jerk=10.0,
        max_rotation_jerk=20.0,
    )

    requested = _pose(xyz=(0.5, 0, 0), rotvec=(0, 0, 0.5))
    first = _limit(limiter, np.eye(4), np.eye(4), requested)
    second = _limit(limiter, np.eye(4), first, requested)

    assert first[0, 3] == pytest.approx(0.01)
    assert second[0, 3] == pytest.approx(0.04)
    assert Rotation.from_matrix(first[:3, :3]).magnitude() == pytest.approx(0.02)
    assert Rotation.from_matrix(second[:3, :3]).magnitude() == pytest.approx(0.08)


def test_reset_clears_raw_target_and_derivative_history():
    limiter = SafetyLimiter(
        10.0,
        10.0,
        1.0,
        1.0,
        np.pi,
        max_translation_acceleration=2.0,
        max_translation_jerk=10.0,
    )
    requested = _pose(xyz=(0.5, 0, 0))
    initial = _limit(limiter, np.eye(4), np.eye(4), requested)
    _limit(limiter, np.eye(4), initial, requested)

    limiter.reset()
    after_reset = _limit(limiter, np.eye(4), np.eye(4), requested)

    np.testing.assert_allclose(after_reset, initial)


@pytest.mark.parametrize("bad_reference_index", [0, 1, 2])
def test_limiter_validates_every_transform_and_never_mutates_inputs(
    bad_reference_index,
):
    transforms = [np.eye(4), np.eye(4), np.eye(4)]
    transforms[bad_reference_index][3, 3] = 2.0
    originals = [value.copy() for value in transforms]
    limiter = SafetyLimiter(1.0, 1.0, 1.0, 1.0, np.pi)

    with pytest.raises(UnsafeTargetError, match="homogeneous"):
        _limit(limiter, *transforms)

    for actual, original in zip(transforms, originals, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_limiter_rejects_nonfinite_and_nonorthonormal_transforms():
    limiter = SafetyLimiter(1.0, 1.0, 1.0, 1.0, np.pi)
    nonfinite = np.eye(4)
    nonfinite[0, 3] = np.nan
    skew = np.eye(4)
    skew[0, 0] = 2.0

    with pytest.raises(UnsafeTargetError, match="finite"):
        _limit(limiter, np.eye(4), np.eye(4), nonfinite)
    with pytest.raises(UnsafeTargetError, match="orthonormal"):
        _limit(limiter, np.eye(4), np.eye(4), skew)


@pytest.mark.parametrize("dt_s", [0.0, -0.1, np.nan, np.inf, True])
def test_limiter_rejects_nonpositive_or_nonfinite_dt(dt_s):
    limiter = SafetyLimiter(1.0, 1.0, 1.0, 1.0, np.pi)

    with pytest.raises(UnsafeTargetError, match="dt_s"):
        _limit(limiter, np.eye(4), np.eye(4), np.eye(4), dt_s=dt_s)


def test_default_config_has_mapping_and_all_approved_safety_limits():
    control = load_config(Path("config/default.yaml")).control

    assert control.position_scale == pytest.approx(0.5)
    assert control.rotation_scale == pytest.approx(0.5)
    assert control.max_translation_acceleration == pytest.approx(0.2)
    assert control.max_rotation_acceleration == pytest.approx(1.0)
    assert control.max_translation_jerk == pytest.approx(1.0)
    assert control.max_rotation_jerk == pytest.approx(5.0)
    assert control.activation_envelope_m == pytest.approx(0.15)
    assert control.jump_translation_m == pytest.approx(0.05)
    assert control.jump_rotation_rad == pytest.approx(np.deg2rad(20))
    np.testing.assert_array_equal(
        control.xr_to_robot, ((0, 0, -1), (-1, 0, 0), (0, 1, 0))
    )
