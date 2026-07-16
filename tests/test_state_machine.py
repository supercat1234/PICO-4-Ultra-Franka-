from __future__ import annotations

import numpy as np

from franka_xr_teleop.geometry import RelativePoseMapper, pose7_to_matrix
from franka_xr_teleop.input_events import InputEventDetector, InputEvents
from franka_xr_teleop.models import (
    ControlMode,
    GripperCommand,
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
) -> XrSnapshot:
    return XrSnapshot(
        source_timestamp_ns=ts,
        host_received_monotonic_ns=ts,
        right_controller_pose=(x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        trigger=trigger,
        grip=grip,
        a=a,
        b=b,
        right_axis_click=axis,
    )


def mapper() -> RelativePoseMapper:
    return RelativePoseMapper(np.eye(3), 1.0, 1.0)


def limiter() -> SafetyLimiter:
    return SafetyLimiter(
        max_translation_velocity=1.0,
        max_rotation_velocity=1.0,
        activation_envelope_m=1.0,
        jump_translation_m=0.05,
        jump_rotation_rad=np.pi,
        max_translation_acceleration=10.0,
        max_rotation_acceleration=10.0,
        max_translation_jerk=1000.0,
        max_rotation_jerk=1000.0,
    )


def test_grip_capture_active_release_hold_and_recapture_are_continuous():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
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


def test_stale_requires_release_then_new_grip_rise():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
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


def test_stale_transition_has_priority_over_same_step_abort():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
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
        self.calls: list[dict[str, np.ndarray | float]] = []
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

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
        self.calls.append(
            {
                "reference": reference.copy(),
                "previous": previous.copy(),
                "requested": requested.copy(),
                "dt_s": dt_s,
                "raw_previous_xr": raw_previous_xr.copy(),
                "raw_current_xr": raw_current_xr.copy(),
            }
        )
        return requested.copy()


def test_b_only_toggles_recording_and_keeps_active_pose_updates_continuous():
    recording_limiter = RecordingLimiter()
    machine = TeleopStateMachine(mapper=mapper(), limiter=recording_limiter)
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
    machine = TeleopStateMachine(mapper=mapper(), limiter=recording_limiter)
    detector = InputEventDetector()
    initial = snapshot(ts=1, grip=0.0)
    machine.step(initial, detector.update(initial), np.eye(4), now_ns=0)

    captured = snapshot(ts=2, x=0.1, grip=0.95)
    machine.step(captured, detector.update(captured), np.eye(4), now_ns=10_000_000)
    moved = snapshot(ts=3, x=0.12, grip=0.95)
    machine.step(moved, detector.update(moved), np.eye(4), now_ns=20_000_000)

    assert recording_limiter.reset_calls == 1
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


def test_a_recaptures_measured_pose_without_target_jump():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
    detector = InputEventDetector()
    first = snapshot(ts=1, grip=0.0)
    machine.step(first, detector.update(first), np.eye(4), now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    machine.step(pressed, detector.update(pressed), np.eye(4), now_ns=10_000_000)

    measured = np.eye(4)
    measured[1, 3] = 0.03
    recapture = snapshot(ts=3, x=0.02, grip=0.95, a=True)
    decision = machine.step(
        recapture, detector.update(recapture), measured, now_ns=20_000_000
    )

    assert decision.mode is ControlMode.ACTIVE
    assert not decision.bridge_hold
    np.testing.assert_allclose(decision.arm_target, measured)


def test_b_toggles_recording_without_changing_arm_mode():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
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
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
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


def test_trigger_open_grasp_hysteresis_emits_only_state_changes():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())

    commands = []
    for ts, trigger in enumerate((0.2, 0.2, 0.5, 0.7, 0.7, 0.5, 0.3), start=1):
        decision = machine.step(
            snapshot(ts=ts, trigger=trigger),
            InputEvents(),
            np.eye(4),
            now_ns=ts,
        )
        commands.append(decision.gripper_command)

    assert commands == [
        GripperCommand.OPEN,
        GripperCommand.NONE,
        GripperCommand.NONE,
        GripperCommand.GRASP,
        GripperCommand.NONE,
        GripperCommand.NONE,
        GripperCommand.OPEN,
    ]


def test_raw_xr_jump_holds_and_requires_reactivation():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
    detector = InputEventDetector()
    initial = snapshot(ts=1, grip=0.0)
    machine.step(initial, detector.update(initial), np.eye(4), now_ns=0)
    pressed = snapshot(ts=2, grip=0.95)
    machine.step(pressed, detector.update(pressed), np.eye(4), now_ns=10_000_000)

    jumped = snapshot(ts=3, x=0.1, grip=0.95)
    decision = machine.step(
        jumped, detector.update(jumped), np.eye(4), now_ns=20_000_000
    )
    assert decision.mode is ControlMode.HOLD
    assert decision.bridge_hold
    assert "jump" in decision.reason

    held = snapshot(ts=4, x=0.1, grip=0.95)
    assert (
        machine.step(held, detector.update(held), np.eye(4), now_ns=30_000_000).mode
        is ControlMode.HOLD
    )
