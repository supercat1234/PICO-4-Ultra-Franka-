import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from franka_xr_teleop.safety import SafetyLimiter, UnsafeTargetError


def _pose(*, xyz=(0.0, 0.0, 0.0), rotvec=(0.0, 0.0, 0.0)):
    pose = np.eye(4)
    pose[:3, 3] = xyz
    pose[:3, :3] = Rotation.from_rotvec(rotvec).as_matrix()
    return pose


def _limit(limiter, reference, requested, raw_previous=None, raw_current=None):
    return limiter.limit(
        reference,
        requested,
        raw_previous_xr=np.eye(4) if raw_previous is None else raw_previous,
        raw_current_xr=np.eye(4) if raw_current is None else raw_current,
    )


def test_limiter_returns_valid_in_envelope_goal_without_rate_generation():
    limiter = SafetyLimiter(0.15, 0.05, np.deg2rad(20.0))
    requested = _pose(xyz=(0.04, -0.03, 0.02), rotvec=(0.1, 0.0, 0.0))

    limited = _limit(limiter, np.eye(4), requested)

    np.testing.assert_allclose(limited, requested)


def test_limiter_projects_translation_into_sphere_around_current_measured_pose():
    limiter = SafetyLimiter(0.2, 1.0, np.pi)
    reference = _pose(xyz=(1.0, 2.0, 3.0))
    requested = _pose(xyz=(1.4, 1.6, 3.4), rotvec=(0.1, 0.2, 0.3))

    limited = _limit(limiter, reference, requested)

    offset = limited[:3, 3] - reference[:3, 3]
    assert np.linalg.norm(offset) == pytest.approx(0.2)
    np.testing.assert_allclose(
        offset / np.linalg.norm(offset),
        np.array([1.0, -1.0, 1.0]) / np.sqrt(3.0),
    )
    np.testing.assert_allclose(limited[:3, :3], requested[:3, :3])


def test_raw_xr_translation_jump_is_rejected_before_mapping_scale():
    limiter = SafetyLimiter(0.15, 0.05, np.deg2rad(20.0))

    with pytest.raises(UnsafeTargetError, match="raw XR translation jump"):
        _limit(
            limiter,
            np.eye(4),
            np.eye(4),
            raw_previous=np.eye(4),
            raw_current=_pose(xyz=(0.051, 0.0, 0.0)),
        )


def test_raw_xr_rotation_jump_is_rejected_before_mapping_scale():
    limiter = SafetyLimiter(0.15, 0.05, np.deg2rad(20.0))

    with pytest.raises(UnsafeTargetError, match="raw XR rotation jump"):
        _limit(
            limiter,
            np.eye(4),
            np.eye(4),
            raw_previous=np.eye(4),
            raw_current=_pose(rotvec=(0.0, 0.0, np.deg2rad(21.0))),
        )


def test_limiter_validates_transforms_and_does_not_mutate_inputs():
    limiter = SafetyLimiter(0.15, 0.05, np.deg2rad(20.0))
    reference = np.eye(4)
    requested = _pose(xyz=(0.2, 0.0, 0.0))
    originals = (reference.copy(), requested.copy())

    _limit(limiter, reference, requested)

    np.testing.assert_array_equal(reference, originals[0])
    np.testing.assert_array_equal(requested, originals[1])
    invalid = np.eye(4)
    invalid[0, 0] = 2.0
    with pytest.raises(UnsafeTargetError, match="orthonormal"):
        _limit(limiter, invalid, requested)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("activation_envelope_m", 0.0),
        ("jump_translation_m", -1.0),
        ("jump_rotation_rad", np.nan),
        ("jump_rotation_rad", True),
    ],
)
def test_limiter_rejects_invalid_limits(field, value):
    values = {
        "activation_envelope_m": 0.15,
        "jump_translation_m": 0.05,
        "jump_rotation_rad": np.deg2rad(20.0),
    }
    values[field] = value

    with pytest.raises(ValueError, match=field):
        SafetyLimiter(**values)


def test_limiter_has_no_python_derivative_timestep_argument():
    limiter = SafetyLimiter(0.15, 0.05, np.deg2rad(20.0))

    with pytest.raises(TypeError, match="dt_s"):
        limiter.limit(
            np.eye(4),
            np.eye(4),
            dt_s=0.1,
            raw_previous_xr=np.eye(4),
            raw_current_xr=np.eye(4),
        )
