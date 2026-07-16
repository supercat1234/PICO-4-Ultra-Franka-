"""Deterministic teleoperation and recording state transitions."""

from __future__ import annotations

import numpy as np

from franka_xr_teleop.geometry import RelativePoseMapper, pose7_to_matrix
from franka_xr_teleop.input_events import InputEvents
from franka_xr_teleop.models import (
    ControlDecision,
    ControlMode,
    GripperCommand,
    RecordCommand,
)
from franka_xr_teleop.safety import SafetyLimiter, UnsafeTargetError
from franka_xr_teleop.xr_input import XrSnapshot


_TRIGGER_GRASP = 0.65
_TRIGGER_OPEN = 0.35
_GRIP_RELEASED = 0.80


class TeleopStateMachine:
    """Coordinate arm activation, recording, and gripper commands."""

    def __init__(
        self,
        *,
        mapper: RelativePoseMapper,
        limiter: SafetyLimiter,
    ) -> None:
        self._mapper = mapper
        self._limiter = limiter
        self.mode = ControlMode.HOLD
        self._robot_reference: np.ndarray | None = None
        self._previous_safe_target: np.ndarray | None = None
        self._previous_raw_xr: np.ndarray | None = None
        self._last_step_ns: int | None = None
        self._recording = False
        self._gripper_state: GripperCommand | None = None
        self._rearm_required = False
        self._stale_pending = False
        self._reason: str | None = None

    def on_stale(self, reason: str) -> None:
        """Enter HOLD and require a release before the next Grip activation."""
        if self.mode is ControlMode.FAULT:
            return
        self.mode = ControlMode.HOLD
        self._rearm_required = True
        self._stale_pending = True
        self._reason = reason

    def on_fault(self, reason: str) -> None:
        """Enter the sticky FAULT state."""
        self.mode = ControlMode.FAULT
        self._reason = reason

    def step(
        self,
        snapshot: XrSnapshot,
        events: InputEvents,
        measured_robot_pose: np.ndarray,
        now_ns: int,
    ) -> ControlDecision:
        dt_s = self._dt_s(now_ns)
        self._last_step_ns = now_ns

        if self.mode is ControlMode.FAULT:
            return self._decision(bridge_hold=True)

        if snapshot.grip <= _GRIP_RELEASED:
            self._rearm_required = False

        if self._stale_pending:
            self._stale_pending = False
            return self._decision(bridge_hold=True)

        gripper_command = self._gripper_command(snapshot.trigger)

        if events.abort:
            self.mode = ControlMode.HOLD
            self._recording = False
            self._reason = "operator abort"
            return self._decision(
                bridge_hold=True,
                gripper_command=gripper_command,
                record_command=RecordCommand.ABORT,
            )

        if events.grip_falling:
            self.mode = ControlMode.HOLD
            self._reason = "grip released"
            return self._decision(
                bridge_hold=True,
                gripper_command=gripper_command,
            )

        if events.grip_rising:
            if self._rearm_required:
                return self._decision(
                    bridge_hold=True,
                    gripper_command=gripper_command,
                )
            return self._capture(
                snapshot,
                measured_robot_pose,
                dt_s,
                gripper_command,
            )

        if events.recapture and self.mode is ControlMode.ACTIVE:
            return self._capture(
                snapshot,
                measured_robot_pose,
                dt_s,
                gripper_command,
            )

        if events.toggle_recording:
            self._recording = not self._recording
            command = RecordCommand.START if self._recording else RecordCommand.SAVE
            if self.mode is ControlMode.ACTIVE:
                return self._update_pose(
                    snapshot,
                    dt_s,
                    gripper_command,
                    record_command=command,
                )
            return self._decision(
                bridge_hold=True,
                gripper_command=gripper_command,
                record_command=command,
            )

        if self.mode is ControlMode.ACTIVE:
            return self._update_pose(snapshot, dt_s, gripper_command)

        return self._decision(
            bridge_hold=True,
            gripper_command=gripper_command,
        )

    def _capture(
        self,
        snapshot: XrSnapshot,
        measured_robot_pose: np.ndarray,
        dt_s: float,
        gripper_command: GripperCommand,
    ) -> ControlDecision:
        raw_xr = pose7_to_matrix(snapshot.right_controller_pose)
        robot_reference = np.asarray(measured_robot_pose, dtype=float).copy()
        self._mapper.capture(raw_xr, robot_reference)
        self._limiter.reset()

        requested = self._mapper.target(raw_xr)
        try:
            safe_target = self._limiter.limit(
                robot_reference,
                robot_reference,
                requested,
                dt_s,
                raw_previous_xr=raw_xr,
                raw_current_xr=raw_xr,
            )
        except UnsafeTargetError as exc:
            return self._hold_for_reactivation(str(exc), gripper_command)

        self._robot_reference = robot_reference
        self._previous_safe_target = safe_target.copy()
        self._previous_raw_xr = raw_xr.copy()
        self.mode = ControlMode.ACTIVE
        self._reason = None
        return self._decision(
            arm_target=safe_target,
            gripper_command=gripper_command,
        )

    def _update_pose(
        self,
        snapshot: XrSnapshot,
        dt_s: float,
        gripper_command: GripperCommand,
        *,
        record_command: RecordCommand = RecordCommand.NONE,
    ) -> ControlDecision:
        raw_xr = pose7_to_matrix(snapshot.right_controller_pose)
        requested = self._mapper.target(raw_xr)
        assert self._robot_reference is not None
        assert self._previous_safe_target is not None
        assert self._previous_raw_xr is not None
        try:
            safe_target = self._limiter.limit(
                self._robot_reference,
                self._previous_safe_target,
                requested,
                dt_s,
                raw_previous_xr=self._previous_raw_xr,
                raw_current_xr=raw_xr,
            )
        except UnsafeTargetError as exc:
            return self._hold_for_reactivation(
                str(exc),
                gripper_command,
                record_command=record_command,
            )

        self._previous_safe_target = safe_target.copy()
        self._previous_raw_xr = raw_xr.copy()
        return self._decision(
            arm_target=safe_target,
            gripper_command=gripper_command,
            record_command=record_command,
        )

    def _hold_for_reactivation(
        self,
        reason: str,
        gripper_command: GripperCommand,
        *,
        record_command: RecordCommand = RecordCommand.NONE,
    ) -> ControlDecision:
        self.mode = ControlMode.HOLD
        self._rearm_required = True
        self._reason = reason
        return self._decision(
            bridge_hold=True,
            gripper_command=gripper_command,
            record_command=record_command,
        )

    def _gripper_command(self, trigger: float) -> GripperCommand:
        next_state = self._gripper_state
        if trigger > _TRIGGER_GRASP:
            next_state = GripperCommand.GRASP
        elif trigger < _TRIGGER_OPEN:
            next_state = GripperCommand.OPEN

        if next_state is None or next_state is self._gripper_state:
            return GripperCommand.NONE
        self._gripper_state = next_state
        return next_state

    def _decision(
        self,
        *,
        arm_target: np.ndarray | None = None,
        bridge_hold: bool = False,
        gripper_command: GripperCommand = GripperCommand.NONE,
        record_command: RecordCommand = RecordCommand.NONE,
    ) -> ControlDecision:
        return ControlDecision(
            mode=self.mode,
            arm_target=arm_target,
            bridge_hold=bridge_hold,
            gripper_command=gripper_command,
            record_command=record_command,
            reason=self._reason,
        )

    def _dt_s(self, now_ns: int) -> float:
        if self._last_step_ns is None:
            return 1.0 / 30.0
        return (now_ns - self._last_step_ns) / 1_000_000_000.0
