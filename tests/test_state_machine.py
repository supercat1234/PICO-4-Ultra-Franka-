from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from franka_xr_teleop.geometry import (
    RelativePoseMapper,
    XrPoseStabilizer,
    pose7_to_matrix,
)
from franka_xr_teleop.input_events import InputEventDetector, InputEvents
from franka_xr_teleop.models import (
    ControlMode,
    RecordCommand,
)
from franka_xr_teleop.safety import SafetyLimiter
from franka_xr_teleop.state_machine import TeleopStateMachine
from franka_xr_teleop.xr_input import XrSnapshot


def snapshot(
    *,
    ts: int,
    x: float = 0.0,
    trigger: float = 0.5,
    grip: float = 0.0,
    a: bool = False,
    b: bool = False,
    axis: bool = False,
    rotvec: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> XrSnapshot:
    quaternion = Rotation.from_rotvec(rotvec).as_quat()
    return XrSnapshot(
        source_timestamp_ns=ts,
        host_received_monotonic_ns=ts,
        right_controller_pose=(x, 0.0, 0.0, *quaternion),
        trigger=trigger,
        grip=grip,
        a=a,
        b=b,
        right_axis_click=axis,
    )


def mapper() -> RelativePoseMapper:
    return RelativePoseMapper(np.eye(3), 1.0, 1.0)


def limiter() -> SafetyLimiter:
    return SafetyLimiter(1.0, 0.05, np.pi)


def stabilizer() -> XrPoseStabilizer:
    return XrPoseStabilizer(1e-6, 1e-6, 1.0)


def machine_with(active_limiter=None, active_stabilizer=None):
    return TeleopStateMachine(
        mapper=mapper(),
        limiter=active_limiter or limiter(),
        stabilizer=active_stabilizer or stabilizer(),
    )


def test_grip_capture_active_release_hold_and_recapture_are_continuous():
    machine = machine_with()
    detector = InputEventDetector()
    robot_pose = np.eye(4)

    first = snapshot(ts=1, grip=0.0)
    decision = machine.step(first, detector.update(first), robot_pose, now_ns=0)
    assert decision.mode is ControlMode.HOLD

    pressed = snapshot(ts=2, grip=0.95)
    decision = machine.step(
        pressed, detector.update(pressed), robot_pose, now_ns=10_000_000
    )
    assert decision.mode is ControlMode.ACTIVE
    np.testing.assert_allclose(decision.arm_target, robot_pose)

    released = snapshot(ts=3, grip=0.0)
    decision = machine.step(
        released, detector.update(released), robot_pose, now_ns=20_000_000
    )
    assert decision.mode is ControlMode.HOLD
    assert decision.bridge_hold

    recaptured_robot_pose = np.eye(4)
    recaptured_robot_pose[1, 3] = 0.2
    pressed_again = snapshot(ts=4, x=0.5, grip=0.95)
    decision = machine.step(
        pressed_again,
        detector.update(pressed_again),
        recaptured_robot_pose,
        now_ns=30_000_000,
    )
    assert decision.mode is ControlMode.ACTIVE
    np.testing.assert_allclose(decision.arm_target, recaptured_robot_pose)


def test_active_sub_deadband_xr_jitter_keeps_identical_arm_target():
    machine = machine_with(
        active_stabilizer=XrPoseStabilizer(0.002, np.deg2rad(1.0), 0.25)
    )
    detector = InputEventDetector()
    robot_pose = np.eye(4)
    released = snapshot(ts=1, grip=0.0)
    machine.step(released, detector.update(released), robot_pose, now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    captured = machine.step(
        pressed, detector.update(pressed), robot_pose, now_ns=10_000_000
    )
    jittered = snapshot(ts=3, x=0.001, grip=0.95)
    decision = machine.step(
        jittered, detector.update(jittered), robot_pose, now_ns=20_000_000
    )

    np.testing.assert_allclose(captured.arm_target, robot_pose)
    np.testing.assert_allclose(decision.arm_target, robot_pose)


def test_stale_requires_release_then_new_grip_rise():
    machine = machine_with()
    detector = InputEventDetector()
    released = snapshot(ts=1, grip=0.0)
    machine.step(released, detector.update(released), np.eye(4), now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    assert (
        machine.step(
            pressed, detector.update(pressed), np.eye(4), now_ns=10_000_000
        ).mode
        is ControlMode.ACTIVE
    )

    machine.on_stale("xr timeout")
    assert machine.mode is ControlMode.HOLD
    held = snapshot(ts=3, grip=0.95)
    decision = machine.step(
        held, detector.update(held), np.eye(4), now_ns=200_000_000
    )
    assert decision.mode is ControlMode.HOLD
    assert decision.reason == "xr timeout"

    released = snapshot(ts=4, grip=0.0)
    machine.step(released, detector.update(released), np.eye(4), now_ns=210_000_000)
    pressed = snapshot(ts=5, grip=0.95)
    assert (
        machine.step(
            pressed, detector.update(pressed), np.eye(4), now_ns=220_000_000
        ).mode
        is ControlMode.ACTIVE
    )


def test_xr_stale_auto_recaptures_while_grip_remains_pressed():
    machine = machine_with()
    detector = InputEventDetector()
    robot_pose = np.eye(4)

    released = snapshot(ts=1, grip=0.0)
    machine.step(released, detector.update(released), robot_pose, now_ns=0)
    pressed = snapshot(ts=2, x=0.1, grip=0.95)
    machine.step(
        pressed, detector.update(pressed), robot_pose, now_ns=10_000_000
    )

    machine.on_stale("xr timeout", auto_recover=True)
    recovered_robot_pose = np.eye(4)
    recovered_robot_pose[0, 3] = 0.25
    recovered = snapshot(ts=3, x=0.8, grip=0.95)
    decision = machine.step(
        recovered,
        detector.update(recovered),
        recovered_robot_pose,
        now_ns=200_000_000,
    )

    assert decision.mode is ControlMode.ACTIVE
    assert decision.mapping_capture_source == "xr_recovery"
    assert decision.reason == "XR recovered; references automatically recaptured"
    np.testing.assert_allclose(decision.arm_target, recovered_robot_pose)


def test_repeated_stale_does_not_discard_new_grip_rise_after_release():
    machine = machine_with()
    detector = InputEventDetector()
    robot_pose = np.eye(4)
    released = snapshot(ts=1, grip=0.0)
    machine.step(released, detector.update(released), robot_pose, now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    assert (
        machine.step(
            pressed, detector.update(pressed), robot_pose, now_ns=10_000_000
        ).mode
        is ControlMode.ACTIVE
    )

    machine.on_stale("xr timeout")
    released_after_stale = snapshot(ts=3, grip=0.0)
    assert (
        machine.step(
            released_after_stale,
            detector.update(released_after_stale),
            robot_pose,
            now_ns=20_000_000,
        ).mode
        is ControlMode.HOLD
    )

    machine.on_stale("xr timeout")
    repressed = snapshot(ts=4, grip=0.95)
    decision = machine.step(
        repressed,
        detector.update(repressed),
        robot_pose,
        now_ns=30_000_000,
    )

    assert decision.mode is ControlMode.ACTIVE
    assert not decision.bridge_hold
    np.testing.assert_allclose(decision.arm_target, robot_pose)


def test_stale_transition_has_priority_over_same_step_abort():
    machine = machine_with()
    machine.on_stale("xr timeout")

    decision = machine.step(
        snapshot(ts=1, axis=True),
        InputEvents(abort=True),
        np.eye(4),
        now_ns=0,
    )

    assert decision.mode is ControlMode.HOLD
    assert decision.bridge_hold
    assert decision.record_command is RecordCommand.NONE
    assert decision.reason == "xr timeout"


class RecordingLimiter:
    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def limit(
        self,
        reference: np.ndarray,
        requested: np.ndarray,
        *,
        raw_previous_xr: np.ndarray,
        raw_current_xr: np.ndarray,
    ) -> np.ndarray:
        self.calls.append(
            {
                "reference": reference.copy(),
                "requested": requested.copy(),
                "raw_previous_xr": raw_previous_xr.copy(),
                "raw_current_xr": raw_current_xr.copy(),
            }
        )
        return requested.copy()


def test_b_only_toggles_recording_and_keeps_active_pose_updates_continuous():
    recording_limiter = RecordingLimiter()
    machine = machine_with(recording_limiter)
    detector = InputEventDetector()
    initial = snapshot(ts=1, grip=0.0)
    machine.step(initial, detector.update(initial), np.eye(4), now_ns=0)
    captured = snapshot(ts=2, grip=0.95)
    machine.step(captured, detector.update(captured), np.eye(4), now_ns=10_000_000)

    moved_and_toggled = snapshot(ts=3, x=0.02, grip=0.95, b=True)
    decision = machine.step(
        moved_and_toggled,
        detector.update(moved_and_toggled),
        np.eye(4),
        now_ns=20_000_000,
    )

    assert decision.mode is ControlMode.ACTIVE
    assert decision.record_command is RecordCommand.START
    assert len(recording_limiter.calls) == 2
    np.testing.assert_allclose(
        recording_limiter.calls[1]["raw_previous_xr"],
        pose7_to_matrix(captured.right_controller_pose),
    )
    np.testing.assert_allclose(
        recording_limiter.calls[1]["raw_current_xr"],
        pose7_to_matrix(moved_and_toggled.right_controller_pose),
    )


def test_limiter_receives_capture_twice_then_consecutive_raw_xr_transforms():
    recording_limiter = RecordingLimiter()
    machine = machine_with(recording_limiter)
    detector = InputEventDetector()
    initial = snapshot(ts=1, grip=0.0)
    machine.step(initial, detector.update(initial), np.eye(4), now_ns=0)

    captured = snapshot(ts=2, x=0.1, grip=0.95)
    machine.step(captured, detector.update(captured), np.eye(4), now_ns=10_000_000)
    moved = snapshot(ts=3, x=0.12, grip=0.95)
    machine.step(moved, detector.update(moved), np.eye(4), now_ns=20_000_000)

    assert len(recording_limiter.calls) == 2
    captured_transform = pose7_to_matrix(captured.right_controller_pose)
    moved_transform = pose7_to_matrix(moved.right_controller_pose)
    np.testing.assert_allclose(
        recording_limiter.calls[0]["raw_previous_xr"], captured_transform
    )
    np.testing.assert_allclose(
        recording_limiter.calls[0]["raw_current_xr"], captured_transform
    )
    np.testing.assert_allclose(
        recording_limiter.calls[1]["raw_previous_xr"], captured_transform
    )
    np.testing.assert_allclose(
        recording_limiter.calls[1]["raw_current_xr"], moved_transform
    )


def test_a_has_no_control_effect_while_active():
    machine = machine_with()
    detector = InputEventDetector()
    first = snapshot(ts=1, grip=0.0)
    machine.step(first, detector.update(first), np.eye(4), now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    machine.step(pressed, detector.update(pressed), np.eye(4), now_ns=10_000_000)

    measured = np.eye(4)
    measured[1, 3] = 0.03
    a_pressed = snapshot(ts=3, x=0.02, grip=0.95, a=True)
    decision = machine.step(
        a_pressed, detector.update(a_pressed), measured, now_ns=20_000_000
    )

    assert decision.mode is ControlMode.ACTIVE
    assert not decision.bridge_hold
    assert decision.mapping_capture_source is None
    np.testing.assert_allclose(decision.arm_target[:3, 3], [0.02, 0.0, 0.0])


def test_grip_maps_full_relative_pose_and_a_does_not_change_reference():
    machine = machine_with()
    detector = InputEventDetector()
    robot_pose = np.eye(4)
    released = snapshot(ts=1, grip=0.0)
    machine.step(released, detector.update(released), robot_pose, now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    machine.step(pressed, detector.update(pressed), robot_pose, now_ns=10_000_000)

    moved = snapshot(ts=3, x=0.02, grip=0.95, rotvec=(0.2, 0.0, 0.0))
    pose_decision = machine.step(
        moved,
        detector.update(moved),
        robot_pose,
        now_ns=20_000_000,
    )
    assert pose_decision.control_axis == "pose"
    np.testing.assert_allclose(pose_decision.arm_target[:3, 3], [0.02, 0, 0])
    np.testing.assert_allclose(
        Rotation.from_matrix(pose_decision.arm_target[:3, :3]).as_rotvec(),
        [0.2, 0.0, 0.0],
        atol=1e-9,
    )

    a_pressed = snapshot(
        ts=4, x=0.03, grip=0.95, a=True, rotvec=(0.3, 0.0, 0.0)
    )
    continued_with_a = machine.step(
        a_pressed,
        detector.update(a_pressed),
        pose_decision.arm_target,
        now_ns=30_000_000,
    )
    np.testing.assert_allclose(continued_with_a.arm_target[:3, 3], [0.03, 0, 0])
    np.testing.assert_allclose(
        Rotation.from_matrix(continued_with_a.arm_target[:3, :3]).as_rotvec(),
        [0.3, 0.0, 0.0],
        atol=1e-9,
    )

    moved_after_a = snapshot(
        ts=5, x=0.04, grip=0.95, a=False, rotvec=(0.4, 0.0, 0.0)
    )
    continued = machine.step(
        moved_after_a,
        detector.update(moved_after_a),
        continued_with_a.arm_target,
        now_ns=40_000_000,
    )
    np.testing.assert_allclose(continued.arm_target[:3, 3], [0.04, 0, 0])
    np.testing.assert_allclose(
        Rotation.from_matrix(continued.arm_target[:3, :3]).as_rotvec(),
        [0.4, 0.0, 0.0],
        atol=1e-9,
    )


def test_in_place_rotation_is_part_of_grip_full_pose_without_a_button():
    machine = machine_with()
    detector = InputEventDetector()
    robot_pose = np.eye(4)
    released = snapshot(ts=1, grip=0.0)
    machine.step(released, detector.update(released), robot_pose, now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    machine.step(pressed, detector.update(pressed), robot_pose, now_ns=1)

    rotated = snapshot(ts=3, grip=0.95, rotvec=(0.04, 0.0, 0.0))
    decision = machine.step(
        rotated, detector.update(rotated), robot_pose, now_ns=2
    )

    assert decision.control_axis == "pose"
    np.testing.assert_allclose(decision.arm_target[:3, 3], np.zeros(3))
    np.testing.assert_allclose(
        Rotation.from_matrix(decision.arm_target[:3, :3]).as_rotvec(),
        [0.04, 0.0, 0.0],
        atol=1e-9,
    )


def test_translation_envelope_slides_with_measured_pose_until_request_is_reached():
    bounded_limiter = SafetyLimiter(0.2, 1.0, np.pi)
    machine = machine_with(active_limiter=bounded_limiter)
    detector = InputEventDetector()
    robot_pose = np.eye(4)
    released = snapshot(ts=1, grip=0.0)
    machine.step(released, detector.update(released), robot_pose, now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    machine.step(pressed, detector.update(pressed), robot_pose, now_ns=1)

    measured_positions = (0.0, 0.1, 0.2, 0.3)
    expected_targets = (0.2, 0.3, 0.4, 0.5)
    decisions = []
    for index, measured_x in enumerate(measured_positions):
        current = snapshot(ts=3 + index, x=0.5, grip=0.95)
        measured = np.eye(4)
        measured[0, 3] = measured_x
        decisions.append(
            machine.step(current, detector.update(current), measured, now_ns=2 + index)
        )

    np.testing.assert_allclose(
        [decision.arm_target[0, 3] for decision in decisions],
        expected_targets,
    )


def test_b_toggles_recording_without_changing_arm_mode():
    machine = machine_with()
    detector = InputEventDetector()
    first = snapshot(ts=1)
    machine.step(first, detector.update(first), np.eye(4), now_ns=0)

    start = snapshot(ts=2, b=True)
    decision = machine.step(start, detector.update(start), np.eye(4), now_ns=10)
    assert decision.mode is ControlMode.HOLD
    assert decision.bridge_hold
    assert decision.record_command is RecordCommand.START

    released = snapshot(ts=3, b=False)
    machine.step(released, detector.update(released), np.eye(4), now_ns=20)
    save = snapshot(ts=4, b=True)
    decision = machine.step(save, detector.update(save), np.eye(4), now_ns=30)
    assert decision.mode is ControlMode.HOLD
    assert decision.bridge_hold
    assert decision.record_command is RecordCommand.SAVE


def test_axis_abort_has_priority_and_discards_recording():
    machine = machine_with()
    decision = machine.step(
        snapshot(ts=1, grip=0.95, a=True, b=True, axis=True),
        InputEvents(
            abort=True,
            grip_falling=True,
            grip_rising=True,
            recapture=True,
            toggle_recording=True,
        ),
        np.eye(4),
        now_ns=10,
    )

    assert decision.mode is ControlMode.HOLD
    assert decision.bridge_hold
    assert decision.record_command is RecordCommand.ABORT
    assert decision.reason == "operator abort"


def test_trigger_is_mapped_to_binary_gripper_target():
    machine = machine_with()

    targets = []
    for ts, trigger in enumerate((0.0, 0.49, 0.5, 0.75, 1.0), start=1):
        decision = machine.step(
            snapshot(ts=ts, trigger=trigger),
            InputEvents(),
            np.eye(4),
            now_ns=ts,
        )
        targets.append(decision.gripper_target)

    assert targets == [0.0, 0.0, 1.0, 1.0, 1.0]


def test_raw_xr_jump_recaptures_references_and_continues_active():
    machine = machine_with()
    detector = InputEventDetector()
    initial = snapshot(ts=1, grip=0.0)
    machine.step(initial, detector.update(initial), np.eye(4), now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    machine.step(pressed, detector.update(pressed), np.eye(4), now_ns=10_000_000)

    measured_at_jump = np.eye(4)
    measured_at_jump[0, 3] = 0.02
    jumped = snapshot(ts=3, x=0.1, grip=0.95)
    decision = machine.step(
        jumped,
        detector.update(jumped),
        measured_at_jump,
        now_ns=20_000_000,
    )
    assert decision.mode is ControlMode.ACTIVE
    assert not decision.bridge_hold
    assert "recaptured" in decision.reason
    np.testing.assert_allclose(decision.arm_target, measured_at_jump)

    moved_after_recapture = snapshot(ts=4, x=0.11, grip=0.95)
    continued = machine.step(
        moved_after_recapture,
        detector.update(moved_after_recapture),
        measured_at_jump,
        now_ns=30_000_000,
    )
    assert continued.mode is ControlMode.ACTIVE
    np.testing.assert_allclose(continued.arm_target[:3, 3], [0.03, 0.0, 0.0])
