import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from franka_xr_teleop.geometry import (
    RelativePoseMapper,
    XrPoseStabilizer,
    front_facing_franka_axis_map,
    matrix_to_action6,
    matrix_to_pose7,
    pose7_to_matrix,
)


def test_front_facing_franka_axis_map_matches_operator_directions():
    xr_sample_world = np.array(
        [[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float
    )

    axis_map = front_facing_franka_axis_map(xr_sample_world)

    np.testing.assert_allclose(
        axis_map,
        np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=float),
    )
    np.testing.assert_allclose(axis_map @ [0, 1, 0], [0, 0, 1])
    np.testing.assert_allclose(axis_map @ [-1, 0, 0], [0, -1, 0])
    np.testing.assert_allclose(axis_map @ [0, 0, -1], [-1, 0, 0])


def test_xr_pose_stabilizer_suppresses_motion_inside_deadbands():
    stabilizer = XrPoseStabilizer(0.002, np.deg2rad(1.0), 0.25)
    reset_pose = stabilizer.reset(np.eye(4))
    reset_pose[0, 3] = 9.0
    sample = np.eye(4)
    sample[0, 3] = 0.001
    sample[:3, :3] = Rotation.from_rotvec(
        [0.0, 0.0, np.deg2rad(0.5)]
    ).as_matrix()

    np.testing.assert_allclose(stabilizer.update(sample), np.eye(4))


def test_xr_pose_stabilizer_filters_translation_and_rotation_outside_deadbands():
    stabilizer = XrPoseStabilizer(0.002, np.deg2rad(1.0), 0.25)
    stabilizer.reset(np.eye(4))
    sample = np.eye(4)
    sample[0, 3] = 0.010
    sample[:3, :3] = Rotation.from_rotvec(
        [0.0, 0.0, np.deg2rad(8.0)]
    ).as_matrix()

    filtered = stabilizer.update(sample)

    assert filtered[0, 3] == pytest.approx(0.0025)
    np.testing.assert_allclose(
        Rotation.from_matrix(filtered[:3, :3]).as_rotvec(),
        [0.0, 0.0, np.deg2rad(2.0)],
        atol=1e-9,
    )
    np.testing.assert_allclose(
        filtered[:3, :3].T @ filtered[:3, :3], np.eye(3), atol=1e-12
    )
    assert np.linalg.det(filtered[:3, :3]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("translation_deadband_m", "rotation_deadband_rad", "alpha"),
    [
        (0.0, 0.1, 0.5),
        (0.1, 0.0, 0.5),
        (0.1, 0.1, 0.0),
        (0.1, 0.1, 1.1),
        (True, 0.1, 0.5),
    ],
)
def test_xr_pose_stabilizer_rejects_invalid_parameters(
    translation_deadband_m, rotation_deadband_rad, alpha
):
    with pytest.raises(ValueError):
        XrPoseStabilizer(translation_deadband_m, rotation_deadband_rad, alpha)


def test_pose7_matrix_round_trip_uses_xyz_xyzw_order():
    pose = np.array([0.1, -0.2, 0.3, 0.0, np.sqrt(0.5), 0.0, np.sqrt(0.5)])

    matrix = pose7_to_matrix(pose)

    np.testing.assert_allclose(matrix[:3, 3], pose[:3])
    np.testing.assert_allclose(matrix_to_pose7(matrix), pose, atol=1e-9)


def test_matrix_to_action6_uses_rotation_vector_radians():
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix()
    matrix[:3, 3] = [0.4, 0.5, 0.6]

    np.testing.assert_allclose(
        matrix_to_action6(matrix), [0.4, 0.5, 0.6, 0.1, -0.2, 0.3]
    )


def test_relative_translation_uses_approved_axis_map():
    mapper = RelativePoseMapper(
        xr_to_robot=np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float),
        position_scale=0.5,
        rotation_scale=0.5,
    )
    robot_ref = np.eye(4)
    xr_ref = pose7_to_matrix([0, 0, 0, 0, 0, 0, 1])
    mapper.capture(xr_ref, robot_ref)
    xr_now = pose7_to_matrix([0.10, 0, 0, 0, 0, 0, 1])

    target = mapper.target(xr_now)

    np.testing.assert_allclose(target[:3, 3], [0, -0.05, 0], atol=1e-9)


def test_relative_rotation_is_axis_mapped_and_scaled_in_rotvec_space():
    axis_map = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float)
    mapper = RelativePoseMapper(axis_map, position_scale=0.5, rotation_scale=0.5)
    robot_ref = np.eye(4)
    robot_ref[:3, :3] = Rotation.from_euler("z", 0.2).as_matrix()
    mapper.capture(np.eye(4), robot_ref)
    xr_now = np.eye(4)
    xr_now[:3, :3] = Rotation.from_rotvec([0.4, 0.0, 0.0]).as_matrix()

    target = mapper.target(xr_now)

    expected_delta = axis_map @ Rotation.from_rotvec([0.4, 0, 0]).as_matrix() @ axis_map.T
    expected_scaled = Rotation.from_rotvec(
        0.5 * Rotation.from_matrix(expected_delta).as_rotvec()
    ).as_matrix()
    np.testing.assert_allclose(
        target[:3, :3], expected_scaled @ robot_ref[:3, :3], atol=1e-9
    )


def test_translation_and_rotation_can_be_clutched_independently():
    mapper = RelativePoseMapper(np.eye(3), position_scale=1.0, rotation_scale=1.0)
    mapper.capture(np.eye(4), np.eye(4))
    xr_now = pose7_to_matrix(
        [0.1, 0.2, 0.3, *Rotation.from_rotvec([0.2, -0.1, 0.3]).as_quat()]
    )

    translation_only = mapper.target(
        xr_now, translation_enabled=True, rotation_enabled=False
    )
    rotation_only = mapper.target(
        xr_now, translation_enabled=False, rotation_enabled=True
    )

    np.testing.assert_allclose(translation_only[:3, 3], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(translation_only[:3, :3], np.eye(3), atol=1e-9)
    np.testing.assert_allclose(rotation_only[:3, 3], np.zeros(3))
    np.testing.assert_allclose(
        rotation_only[:3, :3], xr_now[:3, :3], atol=1e-9
    )


def test_translation_reference_alignment_removes_envelope_windup():
    mapper = RelativePoseMapper(np.eye(3), position_scale=1.0, rotation_scale=1.0)
    mapper.capture(np.eye(4), np.eye(4))
    outside = pose7_to_matrix([0.2, 0, 0, 0, 0, 0, 1])

    mapper.align_translation_reference(outside, [0.1, 0, 0])

    np.testing.assert_allclose(mapper.target(outside)[:3, 3], [0.1, 0, 0])
    reversed_pose = pose7_to_matrix([0.19, 0, 0, 0, 0, 0, 1])
    np.testing.assert_allclose(
        mapper.target(reversed_pose)[:3, 3], [0.09, 0, 0]
    )


def test_mapper_requires_capture_and_does_not_alias_capture_inputs():
    mapper = RelativePoseMapper(np.eye(3), position_scale=1.0, rotation_scale=1.0)
    with pytest.raises(RuntimeError, match="capture"):
        mapper.target(np.eye(4))

    xr_ref = np.eye(4)
    robot_ref = np.eye(4)
    mapper.capture(xr_ref, robot_ref)
    xr_ref[0, 3] = 9.0
    robot_ref[1, 3] = 9.0

    np.testing.assert_allclose(mapper.target(np.eye(4)), np.eye(4))


def test_capture_replaces_previous_reference_state():
    mapper = RelativePoseMapper(np.eye(3), position_scale=1.0, rotation_scale=1.0)
    mapper.capture(np.eye(4), np.eye(4))
    new_xr_reference = pose7_to_matrix([1, 0, 0, 0, 0, 0, 1])
    new_robot_reference = pose7_to_matrix([0, 2, 0, 0, 0, 0, 1])

    mapper.capture(new_xr_reference, new_robot_reference)

    np.testing.assert_allclose(mapper.target(new_xr_reference), new_robot_reference)


def test_failed_capture_does_not_partially_replace_references():
    mapper = RelativePoseMapper(np.eye(3), position_scale=1.0, rotation_scale=1.0)
    mapper.capture(np.eye(4), np.eye(4))
    new_xr_reference = pose7_to_matrix([1, 0, 0, 0, 0, 0, 1])
    invalid_robot_reference = np.eye(4)
    invalid_robot_reference[3, 3] = 2.0

    with pytest.raises(ValueError, match="homogeneous"):
        mapper.capture(new_xr_reference, invalid_robot_reference)

    np.testing.assert_allclose(mapper.target(np.eye(4)), np.eye(4))


@pytest.mark.parametrize(
    "pose",
    [
        [0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 2],
        [0, 0, 0, np.nan, 0, 0, 1],
        [0, 0, 0, 0, 0, 0],
    ],
)
def test_pose7_rejects_invalid_input(pose):
    with pytest.raises(ValueError):
        pose7_to_matrix(pose)
