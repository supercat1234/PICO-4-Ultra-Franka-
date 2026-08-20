"""Deterministic teleoperation and recording state transitions."""

from __future__ import annotations

import numpy as np

from franka_xr_teleop.geometry import (
    RelativePoseMapper,
    XrPoseStabilizer,
    pose7_to_matrix,
)
from franka_xr_teleop.input_events import InputEvents
from franka_xr_teleop.models import (
    ControlDecision,
    ControlMode,
    RecordCommand,
)
from franka_xr_teleop.safety import (
    SafetyLimiter,
    UnsafeTargetError,
    XrTrackingJumpError,
)
from franka_xr_teleop.xr_input import XrSnapshot


class TeleopStateMachine:
    """Coordinate arm activation, recording, and gripper commands."""

    def __init__(
        self,
        *,
        mapper: RelativePoseMapper,
        limiter: SafetyLimiter,
        stabilizer: XrPoseStabilizer,
        grip_release_threshold: float = 0.80,
    ) -> None:
        if (
            isinstance(grip_release_threshold, bool)
            or not np.isfinite(grip_release_threshold)
            or not 0.0 <= grip_release_threshold <= 1.0
        ):
            raise ValueError("grip_release_threshold must be within [0, 1]")
        self._mapper = mapper
        self._limiter = limiter
        self._stabilizer = stabilizer
        self._grip_release_threshold = float(grip_release_threshold)
        self.mode = ControlMode.HOLD
        self._robot_reference: np.ndarray | None = None
        self._previous_raw_xr: np.ndarray | None = None
        self._recording = False
        self._rearm_required = False
        self._auto_recover_pending = False
        self._stale_pending = False
        self._reason: str | None = None

    def on_stale(self, reason: str, *, auto_recover: bool = False) -> None:
        """Enter HOLD, optionally resuming from fresh XR while Grip stays held."""
        if self.mode is ControlMode.FAULT:
            return
        was_active = self.mode is ControlMode.ACTIVE
        if auto_recover:
            self._auto_recover_pending = self._auto_recover_pending or was_active
        else:
            self._auto_recover_pending = False
        if self.mode is ControlMode.ACTIVE:
            self._rearm_required = True
        self.mode = ControlMode.HOLD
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
        del now_ns

        if self.mode is ControlMode.FAULT:
            return self._decision(bridge_hold=True)

        if snapshot.grip <= self._grip_release_threshold:
            self._rearm_required = False
            self._auto_recover_pending = False

        gripper_target = 1.0 if snapshot.trigger >= 0.5 else 0.0

        if self._stale_pending:
            self._stale_pending = False
            if (
                self._auto_recover_pending
                and snapshot.grip > self._grip_release_threshold
            ):
                return self._capture(
                    snapshot,
                    measured_robot_pose,
                    gripper_target,
                    reason="XR recovered; references automatically recaptured",
                    capture_source="xr_recovery",
                )
            if events.grip_rising and not self._rearm_required:
                return self._capture(
                    snapshot,
                    measured_robot_pose,
                    gripper_target,
                    reason="XR recovered; references recaptured on Grip press",
                    capture_source="xr_recovery",
                )
            return self._decision(
                bridge_hold=True,
                gripper_target=gripper_target,
            )

        if events.abort:
            self.mode = ControlMode.HOLD
            self._recording = False
            self._reason = "operator abort"
            return self._decision(
                bridge_hold=True,
                gripper_target=gripper_target,
                record_command=RecordCommand.ABORT,
            )

        if events.grip_falling:
            self.mode = ControlMode.HOLD
            self._reason = "grip released"
            return self._decision(
                bridge_hold=True,
                gripper_target=gripper_target,
            )

        if events.grip_rising:
            if self._rearm_required:
                return self._decision(
                    bridge_hold=True,
                    gripper_target=gripper_target,
                )
            return self._capture(
                snapshot,
                measured_robot_pose,
                gripper_target,
                capture_source="grip_press",
            )

        if events.toggle_recording:
            self._recording = not self._recording
            command = RecordCommand.START if self._recording else RecordCommand.SAVE
            if self.mode is ControlMode.ACTIVE:
                return self._update_pose(
                    snapshot,
                    measured_robot_pose,
                    gripper_target,
                    record_command=command,
                )
            return self._decision(
                bridge_hold=True,
                gripper_target=gripper_target,
                record_command=command,
            )

        if self.mode is ControlMode.ACTIVE:
            return self._update_pose(snapshot, measured_robot_pose, gripper_target)

        return self._decision(
            bridge_hold=True,
            gripper_target=gripper_target,
        )

    def _capture(
        self,
        snapshot: XrSnapshot,
        measured_robot_pose: np.ndarray,
        gripper_target: float,
        *,
        record_command: RecordCommand = RecordCommand.NONE,
        reason: str | None = None,
        capture_source: str,
    ) -> ControlDecision:
        raw_xr = pose7_to_matrix(snapshot.right_controller_pose)
        filtered_xr = self._stabilizer.reset(raw_xr)
        robot_reference = np.asarray(measured_robot_pose, dtype=float).copy()
        self._mapper.capture(filtered_xr, robot_reference)
        requested = self._mapper.target(
            filtered_xr,
            translation_enabled=True,
            rotation_enabled=True,
        )
        try:
            safe_target = self._limiter.limit(
                robot_reference,
                requested,
                raw_previous_xr=raw_xr,
                raw_current_xr=raw_xr,
            )
        except UnsafeTargetError as exc:
            return self._hold_for_reactivation(str(exc), gripper_target)

        self._robot_reference = robot_reference
        self._previous_raw_xr = raw_xr.copy()
        self._rearm_required = False
        self._auto_recover_pending = False
        self.mode = ControlMode.ACTIVE
        self._reason = reason
        return self._decision(
            arm_target=safe_target,
            gripper_target=gripper_target,
            record_command=record_command,
            mapping_capture_source=capture_source,
        )

    def _update_pose(
        self,
        snapshot: XrSnapshot,
        measured_robot_pose: np.ndarray,
        gripper_target: float,
        *,
        record_command: RecordCommand = RecordCommand.NONE,
    ) -> ControlDecision:
        raw_xr = pose7_to_matrix(snapshot.right_controller_pose)
        assert self._robot_reference is not None
        assert self._previous_raw_xr is not None

        filtered_xr = self._stabilizer.update(raw_xr)
        requested = self._mapper.target(
            filtered_xr,
            translation_enabled=True,
            rotation_enabled=True,
        )
        try:
            safe_target = self._limiter.limit(
                measured_robot_pose,
                requested,
                raw_previous_xr=self._previous_raw_xr,
                raw_current_xr=raw_xr,
            )
        except XrTrackingJumpError as exc:
            # XRoboToolkit captures a new controller/EE reference whenever its
            # active reference is unavailable. Treat a discontinuous XR frame
            # the same way: recapture at the measured EE pose and remain ACTIVE
            # instead of latching HOLD until Grip is released and pressed again.
            return self._capture(
                snapshot,
                measured_robot_pose,
                gripper_target,
                record_command=record_command,
                reason=f"{exc}; controller and robot references recaptured",
                capture_source="xr_tracking_jump",
            )
        except UnsafeTargetError as exc:
            return self._hold_for_reactivation(
                str(exc),
                gripper_target,
                record_command=record_command,
            )
        self._previous_raw_xr = raw_xr.copy()
        self._reason = None
        return self._decision(
            arm_target=safe_target,
            gripper_target=gripper_target,
            record_command=record_command,
        )

    def _hold_for_reactivation(
        self,
        reason: str,
        gripper_target: float,
        *,
        record_command: RecordCommand = RecordCommand.NONE,
    ) -> ControlDecision:
        self.mode = ControlMode.HOLD
        self._rearm_required = True
        self._reason = reason
        return self._decision(
            bridge_hold=True,
            gripper_target=gripper_target,
            record_command=record_command,
        )

    def _decision(
        self,
        *,
        arm_target: np.ndarray | None = None,
        bridge_hold: bool = False,
        gripper_target: float | None = None,
        record_command: RecordCommand = RecordCommand.NONE,
        mapping_capture_source: str | None = None,
    ) -> ControlDecision:
        return ControlDecision(
            mode=self.mode,
            arm_target=arm_target,
            bridge_hold=bridge_hold,
            gripper_target=gripper_target,
            record_command=record_command,
            reason=self._reason,
            control_axis=(
                "pose" if self.mode is ControlMode.ACTIVE else "hold"
            ),
            mapping_capture_source=mapping_capture_source,
        )
