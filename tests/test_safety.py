from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from franka_xr_teleop.config import load_config
from franka_xr_teleop.safety import SafetyLimiter, UnsafeTargetError


def _pose(*, xyz=(0.0, 0.0, 0.0), rotvec=(0.0, 0.0, 0.0)):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    result[:3, 3] = xyz
    return result


def test_limiter_rejects_jump_and_clamps_velocity():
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

    limited = limiter.limit(reference, previous, requested, dt_s=0.1)

    assert limited[0, 3] == pytest.approx(0.005)
    for actual, original in zip(
        (reference, previous, requested), originals, strict=True
    ):
        np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize(
    "requested",
    [
        _pose(xyz=(0.051, 0, 0)),
        _pose(rotvec=(0, 0, np.deg2rad(21))),
    ],
)
def test_limiter_rejects_raw_translation_and_rotation_jumps(requested):
    limiter = SafetyLimiter(0.05, 0.3, 0.15, 0.05, np.deg2rad(20))

    with pytest.raises(UnsafeTargetError, match="jump"):
        limiter.limit(np.eye(4), np.eye(4), requested, dt_s=0.1)


def test_limiter_clamps_each_translation_axis_to_activation_envelope_first():
    limiter = SafetyLimiter(10.0, 10.0, 0.15, 1.0, np.pi)
    reference = _pose(xyz=(1.0, 2.0, 3.0))
    requested = _pose(xyz=(1.4, 1.6, 3.4))

    limited = limiter.limit(reference, reference, requested, dt_s=1.0)

    np.testing.assert_allclose(limited[:3, 3], [1.15, 1.85, 3.15])


def test_limiter_clamps_rotation_velocity_by_shortest_rotation():
    limiter = SafetyLimiter(1.0, 0.3, 1.0, 1.0, np.pi)

    limited = limiter.limit(
        np.eye(4), np.eye(4), _pose(rotvec=(0, 0, 0.2)), dt_s=0.1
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
    first = limiter.limit(np.eye(4), np.eye(4), requested, dt_s=0.1)
    second = limiter.limit(
        np.eye(4), first, requested, dt_s=0.1
    )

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
    initial = limiter.limit(np.eye(4), np.eye(4), requested, dt_s=0.1)
    limiter.limit(np.eye(4), initial, requested, dt_s=0.1)

    limiter.reset()
    after_reset = limiter.limit(np.eye(4), np.eye(4), requested, dt_s=0.1)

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
        limiter.limit(*transforms, dt_s=0.1)

    for actual, original in zip(transforms, originals, strict=True):
        np.testing.assert_array_equal(actual, original)


def test_limiter_rejects_nonfinite_and_nonorthonormal_transforms():
    limiter = SafetyLimiter(1.0, 1.0, 1.0, 1.0, np.pi)
    nonfinite = np.eye(4)
    nonfinite[0, 3] = np.nan
    skew = np.eye(4)
    skew[0, 0] = 2.0

    with pytest.raises(UnsafeTargetError, match="finite"):
        limiter.limit(np.eye(4), np.eye(4), nonfinite, dt_s=0.1)
    with pytest.raises(UnsafeTargetError, match="orthonormal"):
        limiter.limit(np.eye(4), np.eye(4), skew, dt_s=0.1)


@pytest.mark.parametrize("dt_s", [0.0, -0.1, np.nan, np.inf, True])
def test_limiter_rejects_nonpositive_or_nonfinite_dt(dt_s):
    limiter = SafetyLimiter(1.0, 1.0, 1.0, 1.0, np.pi)

    with pytest.raises(UnsafeTargetError, match="dt_s"):
        limiter.limit(np.eye(4), np.eye(4), np.eye(4), dt_s=dt_s)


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
