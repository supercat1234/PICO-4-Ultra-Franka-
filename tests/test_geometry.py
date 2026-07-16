import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from franka_xr_teleop.geometry import (
    RelativePoseMapper,
    matrix_to_action6,
    matrix_to_pose7,
    pose7_to_matrix,
)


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
