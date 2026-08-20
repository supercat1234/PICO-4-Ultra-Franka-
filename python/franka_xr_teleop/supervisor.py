"""Fixed-rate coordination of XR input, safe robot targets, and recording."""

from __future__ import annotations

import json
import logging
import sys
import time
from numbers import Integral
from typing import Any, Callable, Protocol

import numpy as np

from franka_xr_teleop.franka_bridge import FrankaBridgeProtocol, StateSnapshot
from franka_xr_teleop.geometry import (
    matrix_to_action6,
    matrix_to_pose7,
    pose7_to_matrix,
)
from franka_xr_teleop.input_events import InputEventDetector
from franka_xr_teleop.models import ControlDecision, ControlMode, RecordCommand
from franka_xr_teleop.state_machine import TeleopStateMachine
from franka_xr_teleop.terminal import colorize_status_line
from franka_xr_teleop.xr_input import XrReader, XrSnapshot


_LOGGER = logging.getLogger(__name__)


class Clock(Protocol):
    def monotonic_ns(self) -> int: ...

    def sleep_until(self, deadline_ns: int) -> None: ...


class SystemClock:
    """Monotonic wall clock with absolute-deadline sleeping."""

    def monotonic_ns(self) -> int:
        return time.monotonic_ns()

    def sleep_until(self, deadline_ns: int) -> None:
        remaining_ns = deadline_ns - self.monotonic_ns()
        if remaining_ns > 0:
            time.sleep(remaining_ns / 1_000_000_000)


class GripperProtocol(Protocol):
    @property
    def accepted_target_width(self) -> float: ...

    @property
    def measured_width(self) -> float: ...

    @property
    def last_error(self) -> Exception | None: ...

    @property
    def is_grasped(self) -> bool: ...

    def submit(self, command: object) -> bool: ...

    def take_warning(self) -> str | None: ...


class RecorderProtocol(Protocol):
    def start_episode(self, task: str) -> None: ...

    def save_episode(self) -> None: ...

    def abort_episode(self) -> None: ...

    def add_frame(self, frame: dict[str, Any]) -> None: ...


def build_frame(
    robot: StateSnapshot,
    xr: XrSnapshot,
    decision: ControlDecision,
    capture_ns: int,
    task: str,
    *,
    applied_target: np.ndarray,
    measured_gripper_width: float,
    target_gripper_width: float,
    gripper_is_grasped: bool,
) -> dict[str, Any]:
    """Build one schema-complete frame from the exact applied safe target."""
    measured_action = matrix_to_action6(robot.pose)
    safe_action = matrix_to_action6(applied_target)
    observation = np.concatenate((measured_action, [measured_gripper_width])).astype(
        np.float32
    )
    action = np.concatenate((safe_action, [target_gripper_width])).astype(np.float32)
    return {
        "observation.state": observation,
        "action": action,
        "diagnostic.robot.joint_position": np.asarray(robot.q, dtype=np.float32),
        "diagnostic.robot.joint_velocity": np.asarray(robot.dq, dtype=np.float32),
        "diagnostic.robot.ee_pose_quaternion": matrix_to_pose7(robot.pose).astype(
            np.float32
        ),
        "diagnostic.robot.gripper_width": np.array(
            [measured_gripper_width], dtype=np.float32
        ),
        "diagnostic.robot.gripper_is_grasped": np.array(
            [gripper_is_grasped], dtype=np.bool_
        ),
        "diagnostic.robot.timestamp_ns": np.array(
            [robot.timestamp_ns], dtype=np.int64
        ),
        "teleop.right_controller_pose": np.asarray(
            xr.right_controller_pose, dtype=np.float32
        ),
        "teleop.trigger": np.array([xr.trigger], dtype=np.float32),
        "teleop.grip": np.array([xr.grip > 0.0], dtype=np.bool_),
        "teleop.xr_timestamp_ns": np.array(
            [xr.source_timestamp_ns], dtype=np.int64
        ),
        "control.applied_target": action.copy(),
        "control.mode": np.array([int(decision.mode)], dtype=np.int64),
        "control.capture_monotonic_ns": np.array([capture_ns], dtype=np.int64),
        "task": task,
    }


class TeleopSupervisor:
    """Run the deterministic 30 Hz supervisor without owning hardware lifecycle."""

    def __init__(
        self,
        *,
        xr_reader: XrReader,
        event_detector: InputEventDetector,
        state_machine: TeleopStateMachine,
        bridge: FrankaBridgeProtocol,
        gripper: GripperProtocol,
        recorder: RecorderProtocol,
        clock: Clock,
        task: str,
        rate_hz: int = 30,
        diagnostic_output: Callable[[str], object] | None = None,
        diagnostic_period_ticks: int = 30,
        xr_rebase_timeout_ns: int = 1_000_000_000,
    ) -> None:
        if type(rate_hz) is not int or rate_hz <= 0:
            raise ValueError("rate_hz must be a positive integer")
        if not isinstance(task, str) or not task:
            raise ValueError("task must be a non-empty string")
        if type(diagnostic_period_ticks) is not int or diagnostic_period_ticks <= 0:
            raise ValueError("diagnostic_period_ticks must be a positive integer")
        if type(xr_rebase_timeout_ns) is not int or xr_rebase_timeout_ns <= 0:
            raise ValueError("xr_rebase_timeout_ns must be a positive integer")
        self.xr_reader = xr_reader
        self.event_detector = event_detector
        self.state_machine = state_machine
        self.bridge = bridge
        self.gripper = gripper
        self.recorder = recorder
        self.clock = clock
        self.task = task
        self.period_ns = 1_000_000_000 // rate_hz
        self.diagnostic_output = diagnostic_output
        self.diagnostic_period_ticks = diagnostic_period_ticks
        self.xr_rebase_timeout_ns = xr_rebase_timeout_ns
        self._diagnostic_tick = 0
        self.reasons: list[dict[str, str]] = []
        self._recording = bool(getattr(recorder, "is_recording", False))
        self._applied_target: np.ndarray | None = None
        self._last_control_signature: tuple[ControlMode, str] | None = None
        self._last_hold_source: str | None = None
        self._xr_stale_active = False
        self._xr_rebase_required = False

    def run(self, *, max_ticks: int | None = None) -> None:
        if max_ticks is not None and (
            type(max_ticks) is not int or max_ticks < 0
        ):
            raise ValueError("max_ticks must be a non-negative integer or None")

        next_tick_ns = self.clock.monotonic_ns()
        tick = 0
        while max_ticks is None or tick < max_ticks:
            next_tick_ns += self.period_ns
            self._tick()
            if self.state_machine.mode is ControlMode.FAULT:
                break
            self.clock.sleep_until(next_tick_ns)
            tick += 1

    def _tick(self) -> None:
        try:
            robot = self.bridge.get_state()
        except Exception as exc:
            self._fault("libfranka_worker", str(exc))
            return

        state_error = self._robot_state_error(robot)
        if state_error is not None:
            self._hold("robot_state", state_error)
            return
        if robot.worker_error:
            self._fault("libfranka_worker", robot.worker_error)
            return
        if robot.watchdog_expired:
            self._hold("bridge_watchdog", "target heartbeat expired")
            return

        if self.gripper.last_error is not None:
            self._hold("gripper", str(self.gripper.last_error))
            return

        warning_reader = getattr(self.gripper, "take_warning", None)
        if callable(warning_reader):
            gripper_warning = warning_reader()
            if gripper_warning is not None:
                self._emit_reason(
                    "gripper_warning", self.state_machine.mode, gripper_warning
                )

        if bool(getattr(self.recorder, "poisoned", False)):
            self._hold("recorder", "recorder is poisoned")
            self._recording = False
            return

        xr_recovered = False
        try:
            xr = self.xr_reader.read()
            if self.xr_reader.is_stale():
                self._xr_stale_active = True
                self._hold_xr_stale(self._xr_stale_message(xr))
                return
            xr_recovered = self._xr_stale_active
            self._xr_stale_active = False
            self._xr_rebase_required = False
            self._last_hold_source = None
        except Exception as exc:
            self._xr_stale_active = True
            self._hold("xr_read", str(exc))
            return

        events = self.event_detector.update(xr)
        now_ns = self.clock.monotonic_ns()
        decision = self.state_machine.step(xr, events, robot.pose, now_ns)
        if xr_recovered:
            recovery_message = (
                "XR stream recovered; current controller and robot references "
                "automatically recaptured"
                if decision.mapping_capture_source == "xr_recovery"
                else (
                    "XR stream recovered; active mapping preserved"
                    if decision.mode is ControlMode.ACTIVE
                    else "XR stream recovered; press Grip to resume"
                )
            )
            self._emit_reason("xr_recovered", decision.mode, recovery_message)
        if not self._apply_arm_and_gripper(decision, robot.pose, now_ns):
            return
        self._emit_mapping_capture(xr, decision)
        self._emit_control_diagnostic(robot, xr, decision)
        self._emit_control_transition(xr, decision)
        if not self._apply_record_command(decision.record_command):
            return
        if self._recorder_is_recording():
            assert self._applied_target is not None
            try:
                self.recorder.add_frame(
                    build_frame(
                        robot,
                        xr,
                        decision,
                        self.clock.monotonic_ns(),
                        self.task,
                        applied_target=self._applied_target,
                        measured_gripper_width=self._gripper_width("measured_width"),
                        target_gripper_width=self._gripper_width(
                            "accepted_target_width"
                        ),
                        gripper_is_grasped=bool(
                            getattr(self.gripper, "is_grasped", False)
                        ),
                    )
                )
            except Exception as exc:
                self._recording = False
                self._hold("recorder", str(exc))

    def _apply_arm_and_gripper(
        self,
        decision: ControlDecision,
        measured_pose: np.ndarray,
        heartbeat_ns: int,
    ) -> bool:
        try:
            if decision.mode is ControlMode.FAULT:
                self.bridge.hold()
                self.bridge.request_stop()
            elif decision.bridge_hold:
                self.bridge.hold()
            elif decision.arm_target is not None:
                target = np.asarray(decision.arm_target, dtype=float)
                matrix_to_pose7(target)
                self.bridge.set_target(target, heartbeat_ns)
                self._applied_target = target.copy()
        except Exception as exc:
            self._fault("libfranka_worker", str(exc))
            return False

        if self._applied_target is None:
            self._applied_target = np.asarray(measured_pose, dtype=float).copy()
        try:
            if decision.gripper_target is not None:
                self.gripper.submit(decision.gripper_target)
        except Exception as exc:
            self._hold("gripper", str(exc))
            return False
        return True

    def _apply_record_command(self, command: RecordCommand) -> bool:
        try:
            if command is RecordCommand.START:
                self.recorder.start_episode(self.task)
                self._recording = True
            elif command is RecordCommand.SAVE:
                if self._recorder_is_recording():
                    self.recorder.save_episode()
                self._recording = False
            elif command is RecordCommand.ABORT:
                if self._recorder_is_recording():
                    self.recorder.abort_episode()
                self._recording = False
        except Exception as exc:
            self._recording = False
            self._hold("recorder", str(exc))
            return False
        return True

    def _emit_control_diagnostic(
        self,
        robot: StateSnapshot,
        xr: XrSnapshot,
        decision: ControlDecision,
    ) -> None:
        if self.diagnostic_output is None:
            return
        self._diagnostic_tick += 1
        if self._diagnostic_tick % self.diagnostic_period_ticks != 0:
            return
        assert self._applied_target is not None
        target_action = matrix_to_action6(self._applied_target)
        measured_action = matrix_to_action6(robot.pose)
        commanded_action = matrix_to_action6(robot.commanded_pose)
        xr_action = matrix_to_action6(pose7_to_matrix(xr.right_controller_pose))
        self.diagnostic_output(
            json.dumps(
                {
                    "control_mode": decision.mode.name,
                    "control_axis": self._control_axis(xr, decision),
                    "reason": decision.reason,
                    "controller_active": robot.controller_active,
                    "grip": xr.grip,
                    "trigger": xr.trigger,
                    "a": xr.a,
                    "xr_source_timestamp_ns": xr.source_timestamp_ns,
                    "xr_raw_xyz": xr_action[:3].tolist(),
                    "xr_raw_rotvec": xr_action[3:].tolist(),
                    "target_xyz": self._applied_target[:3, 3].tolist(),
                    "target_rotvec": target_action[3:].tolist(),
                    "measured_xyz": robot.pose[:3, 3].tolist(),
                    "measured_rotvec": measured_action[3:].tolist(),
                    "desired_xyz": robot.desired_pose[:3, 3].tolist(),
                    "generator_xyz": robot.generator_pose[:3, 3].tolist(),
                    "commanded_xyz": robot.commanded_pose[:3, 3].tolist(),
                    "commanded_rotvec": commanded_action[3:].tolist(),
                    "desired_twist": robot.desired_velocity.tolist(),
                    "commanded_twist": robot.commanded_velocity.tolist(),
                    "commanded_acceleration": (
                        robot.commanded_acceleration.tolist()
                    ),
                    "control_command_success_rate": (
                        robot.control_command_success_rate
                    ),
                    "dt_sec": robot.dt_sec,
                },
                sort_keys=True,
            )
        )

    def _emit_mapping_capture(
        self,
        xr: XrSnapshot,
        decision: ControlDecision,
    ) -> None:
        if self.diagnostic_output is None or decision.mapping_capture_source is None:
            return
        xr_action = matrix_to_action6(pose7_to_matrix(xr.right_controller_pose))
        self.diagnostic_output(
            json.dumps(
                {
                    "event": "mapping_recaptured",
                    "source": decision.mapping_capture_source,
                    "control_mode": decision.mode.name,
                    "reason": decision.reason,
                    "xr_source_timestamp_ns": xr.source_timestamp_ns,
                    "xr_raw_xyz": xr_action[:3].tolist(),
                    "xr_raw_rotvec": xr_action[3:].tolist(),
                },
                sort_keys=True,
            )
        )

    def _emit_control_transition(
        self,
        xr: XrSnapshot,
        decision: ControlDecision,
    ) -> None:
        axis = self._control_axis(xr, decision)
        signature = (decision.mode, axis)
        if signature == self._last_control_signature:
            return
        self._last_control_signature = signature
        if self.diagnostic_output is None:
            return
        self.diagnostic_output(
            json.dumps(
                {
                    "event": "control_transition",
                    "control_mode": decision.mode.name,
                    "control_axis": axis,
                    "grip": xr.grip,
                    "a": xr.a,
                    "reason": decision.reason,
                },
                sort_keys=True,
            )
        )

    @staticmethod
    def _control_axis(xr: XrSnapshot, decision: ControlDecision) -> str:
        del xr
        return decision.control_axis

    def _recorder_is_recording(self) -> bool:
        external = getattr(self.recorder, "is_recording", None)
        if external is None:
            return self._recording
        return bool(external)

    def _gripper_width(self, attribute: str) -> float:
        width = float(getattr(self.gripper, attribute))
        if not np.isfinite(width):
            raise ValueError("gripper target width must be finite")
        return width

    @staticmethod
    def _robot_state_error(robot: StateSnapshot) -> str | None:
        arrays = (
            ("pose", robot.pose, (4, 4)),
            ("q", robot.q, (7,)),
            ("dq", robot.dq, (7,)),
            ("wrench", robot.wrench, (6,)),
        )
        for name, value, shape in arrays:
            array = np.asarray(value)
            if array.shape != shape or not np.all(np.isfinite(array)):
                return f"{name} must be finite with shape {shape}"
        try:
            matrix_to_pose7(robot.pose)
        except ValueError as exc:
            return str(exc)
        if (
            isinstance(robot.timestamp_ns, bool)
            or not isinstance(robot.timestamp_ns, Integral)
            or robot.timestamp_ns < 0
        ):
            return "timestamp_ns must be a non-negative integer"
        return None

    def _hold(self, source: str, message: str) -> None:
        self.state_machine.on_stale(
            message,
            auto_recover=source in {"xr_read", "xr_stale"},
        )
        self.bridge.hold()
        if source != self._last_hold_source:
            self._emit_reason(source, ControlMode.HOLD, message)
        self._last_hold_source = source

    def _hold_xr_stale(self, message: str) -> None:
        age_reader = getattr(self.xr_reader, "freshness_age_ns", None)
        age_ns = age_reader() if callable(age_reader) else None
        if (
            not self._xr_rebase_required
            and (age_ns is None or int(age_ns) >= self.xr_rebase_timeout_ns)
        ):
            self.state_machine.on_stale(message, auto_recover=True)
            self._xr_rebase_required = True
        self.bridge.hold()
        if self._last_hold_source != "xr_stale":
            self._emit_reason("xr_stale", ControlMode.HOLD, message)
        self._last_hold_source = "xr_stale"

    def _xr_stale_message(self, xr: XrSnapshot) -> str:
        message = "XR snapshot exceeded freshness timeout"
        age_reader = getattr(self.xr_reader, "freshness_age_ns", None)
        if callable(age_reader):
            age_ns = age_reader()
            if age_ns is not None:
                message += f"; frame_age_ms={int(age_ns) // 1_000_000}"
        timeout_ns = getattr(self.xr_reader, "stale_timeout_ns", None)
        if isinstance(timeout_ns, Integral) and not isinstance(timeout_ns, bool):
            message += f"; timeout_ms={int(timeout_ns) // 1_000_000}"
        return message + f"; source_timestamp_ns={xr.source_timestamp_ns}"

    def _fault(self, source: str, message: str) -> None:
        self.state_machine.on_fault(message)
        try:
            self.bridge.hold()
        finally:
            self.bridge.request_stop()
        self._emit_reason(source, ControlMode.FAULT, message)

    def _emit_reason(
        self, source: str, mode: ControlMode, message: str
    ) -> None:
        reason = {"source": source, "mode": mode.name, "message": message}
        self.reasons.append(reason)
        log = _LOGGER.error if mode is ControlMode.FAULT else _LOGGER.warning
        line = json.dumps(reason, sort_keys=True)
        log(colorize_status_line(line, color=sys.stderr.isatty()))


__all__ = ["SystemClock", "TeleopSupervisor", "build_frame"]
