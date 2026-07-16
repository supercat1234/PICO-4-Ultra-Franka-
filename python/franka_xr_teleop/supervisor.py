"""Fixed-rate coordination of XR input, safe robot targets, and recording."""

from __future__ import annotations

import json
import logging
import time
from numbers import Integral
from typing import Any, Protocol

import numpy as np

from franka_xr_teleop.franka_bridge import FrankaBridgeProtocol, StateSnapshot
from franka_xr_teleop.geometry import matrix_to_action6, matrix_to_pose7
from franka_xr_teleop.input_events import InputEventDetector
from franka_xr_teleop.models import ControlDecision, ControlMode, RecordCommand
from franka_xr_teleop.state_machine import TeleopStateMachine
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

    def submit(self, command: object) -> bool: ...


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
    ) -> None:
        if type(rate_hz) is not int or rate_hz <= 0:
            raise ValueError("rate_hz must be a positive integer")
        if not isinstance(task, str) or not task:
            raise ValueError("task must be a non-empty string")
        self.xr_reader = xr_reader
        self.event_detector = event_detector
        self.state_machine = state_machine
        self.bridge = bridge
        self.gripper = gripper
        self.recorder = recorder
        self.clock = clock
        self.task = task
        self.period_ns = 1_000_000_000 // rate_hz
        self.reasons: list[dict[str, str]] = []
        self._recording = bool(getattr(recorder, "is_recording", False))
        self._applied_target: np.ndarray | None = None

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

        if bool(getattr(self.recorder, "poisoned", False)):
            self._hold("recorder", "recorder is poisoned")
            self._recording = False
            return

        try:
            xr = self.xr_reader.read()
            if self.xr_reader.is_stale():
                self._hold("xr_stale", "XR snapshot exceeded freshness timeout")
                return
        except Exception as exc:
            self._hold("xr_read", str(exc))
            return

        events = self.event_detector.update(xr)
        now_ns = self.clock.monotonic_ns()
        decision = self.state_machine.step(xr, events, robot.pose, now_ns)
        if not self._apply_arm_and_gripper(decision, robot.pose, now_ns):
            return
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
            self.gripper.submit(decision.gripper_command)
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
        self.state_machine.on_stale(message)
        self.bridge.hold()
        self._emit_reason(source, ControlMode.HOLD, message)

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
        log(json.dumps(reason, sort_keys=True))


__all__ = ["SystemClock", "TeleopSupervisor", "build_frame"]
