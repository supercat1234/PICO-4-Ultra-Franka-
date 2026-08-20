"""Command-line assembly for safe diagnostics, dry-run, and teleoperation."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from franka_xr_teleop.config import AppConfig, load_config
from franka_xr_teleop.franka_bridge import FakeFrankaBridge, FrankaBridgeProtocol
from franka_xr_teleop.geometry import (
    RelativePoseMapper,
    XrPoseStabilizer,
    matrix_to_pose7,
)
from franka_xr_teleop.gripper import GripperWorker
from franka_xr_teleop.input_events import InputEventDetector
from franka_xr_teleop.recorder import AsyncEpisodeRecorder, LeRobotBackend
from franka_xr_teleop.safety import SafetyLimiter
from franka_xr_teleop.state_machine import TeleopStateMachine
from franka_xr_teleop.supervisor import SystemClock, TeleopSupervisor
from franka_xr_teleop.terminal import print_status_line
from franka_xr_teleop.xr_input import (
    XrReader,
    XrSnapshot,
    XrStartupError,
    wait_for_xr_ready,
)


class _DryRunXrReader:
    def __init__(self, clock: SystemClock) -> None:
        self._clock = clock
        self._timestamp_ns = 0

    def read(self) -> XrSnapshot:
        self._timestamp_ns += 1
        return XrSnapshot(
            source_timestamp_ns=self._timestamp_ns,
            host_received_monotonic_ns=self._clock.monotonic_ns(),
            right_controller_pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
            trigger=0.5,
            grip=0.0,
            a=False,
            b=False,
            right_axis_click=False,
        )

    def is_stale(self) -> bool:
        return False


class _DryRunGripper:
    accepted_target_width = 0.08
    measured_width = 0.08
    last_error = None

    def submit(self, command: object) -> bool:
        return False


class _DryRunRecorder:
    is_recording = False
    poisoned = False

    def start_episode(self, task: str) -> None:
        self.is_recording = True

    def save_episode(self) -> None:
        self.is_recording = False

    def abort_episode(self) -> None:
        self.is_recording = False

    def add_frame(self, frame: dict[str, Any]) -> None:
        return None


def _machine(config: AppConfig) -> TeleopStateMachine:
    control = config.control
    return TeleopStateMachine(
        mapper=RelativePoseMapper(
            np.asarray(control.xr_to_robot),
            control.position_scale,
            control.rotation_scale,
        ),
        limiter=SafetyLimiter(
            activation_envelope_m=control.activation_envelope_m,
            jump_translation_m=control.jump_translation_m,
            jump_rotation_rad=control.jump_rotation_rad,
        ),
        stabilizer=XrPoseStabilizer(
            control.xr_translation_deadband_m,
            control.xr_rotation_deadband_rad,
            control.xr_filter_alpha,
        ),
        grip_release_threshold=config.xr.grip_off,
    )


def require_move_acknowledgement(
    bridge: FrankaBridgeProtocol,
    *,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], object] = print,
) -> bool:
    """Start the bridge only after the operator types the literal ``y``."""
    output_fn(
        "WARNING: --teleop can cause physical robot motion. "
        "Keep the Franka physical stop within reach."
    )
    acknowledgement = input_fn("Type y to enable robot motion: ")
    if acknowledgement != "y":
        output_fn("Motion not enabled; acknowledgement did not match y.")
        return False
    bridge.start()
    return True


def enable_motion_after_xr_ready(
    reader: XrReader,
    bridge: FrankaBridgeProtocol,
    *,
    grip_off: float,
    timeout_s: float = 5.0,
    poll_interval_s: float = 0.01,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], object] = print,
) -> bool:
    """Start the Franka bridge only after XR is safe and ready."""
    try:
        wait_for_xr_ready(
            reader,
            grip_off=grip_off,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            monotonic=monotonic,
            sleep=sleep,
        )
    except XrStartupError as exc:
        output_fn(f"XR not ready; motion not enabled: {exc}")
        return False
    if not require_move_acknowledgement(
        bridge, input_fn=input_fn, output_fn=output_fn
    ):
        return False

    deadline = monotonic() + timeout_s
    while True:
        try:
            state = bridge.get_state()
        except Exception as exc:
            bridge.request_stop()
            output_fn(f"Franka not ready; motion not enabled: {exc}")
            return False
        if state.worker_error:
            bridge.request_stop()
            output_fn(
                "Franka not ready; motion not enabled: " + state.worker_error
            )
            return False
        if state.timestamp_ns > 0:
            return True
        if monotonic() >= deadline:
            bridge.request_stop()
            output_fn(
                "Franka not ready; motion not enabled: "
                f"no valid RobotState within {timeout_s:.1f} seconds"
            )
            return False
        sleep(poll_interval_s)


def _run_dry_run(config: AppConfig, ticks: int) -> int:
    clock = SystemClock()
    supervisor = TeleopSupervisor(
        xr_reader=_DryRunXrReader(clock),
        event_detector=InputEventDetector(
            config.xr.grip_on, config.xr.grip_off
        ),
        state_machine=_machine(config),
        bridge=FakeFrankaBridge(initial_pose=np.eye(4)),
        gripper=_DryRunGripper(),
        recorder=_DryRunRecorder(),
        clock=clock,
        task="dry run",
        rate_hz=config.control.rate_hz,
    )
    supervisor.run(max_ticks=ticks)
    return 0


def _run_xr_only(config: AppConfig, ticks: int) -> int:
    from franka_xr_teleop.xr_input import XrReader, XrSdkAdapter

    sdk = XrSdkAdapter()
    sdk.init()
    try:
        reader = XrReader(sdk, config=config.xr)
        for _ in range(ticks):
            value = reader.read()
            print(
                json.dumps(
                    {
                        "timestamp_ns": value.source_timestamp_ns,
                        "pose": value.right_controller_pose,
                        "trigger": value.trigger,
                        "grip": value.grip,
                        "a": value.a,
                        "b": value.b,
                        "axis_click": value.right_axis_click,
                    }
                )
            )
    finally:
        sdk.close()
    return 0


def _run_franka_state_only(robot_ip: str, ticks: int) -> int:
    from franka_xr_teleop.franka_bridge import read_robot_state_once

    for _ in range(ticks):
        state = read_robot_state_once(robot_ip, realtime=False)
        print(
            json.dumps(
                {
                    "timestamp_ns": state.timestamp_ns,
                    "pose": matrix_to_pose7(state.pose).tolist(),
                    "q": state.q.tolist(),
                    "dq": state.dq.tolist(),
                }
            )
        )
    return 0


def _run_teleop(args: argparse.Namespace, config: AppConfig) -> int:
    from franka_xr_teleop import _franka_bridge
    from franka_xr_teleop.franka_bridge import ControllerOptions, NativeFrankaBridge
    from franka_xr_teleop.xr_input import XrSdkAdapter

    control = config.control
    sdk = XrSdkAdapter()
    sdk_initialized = False
    bridge: NativeFrankaBridge | None = None
    gripper: GripperWorker | None = None
    recorder: AsyncEpisodeRecorder | None = None
    try:
        sdk.init()
        sdk_initialized = True
        reader = XrReader(sdk, config=config.xr)
        bridge = NativeFrankaBridge(
            args.robot_ip,
            ControllerOptions(
                max_translation_velocity=control.max_translation_velocity,
                max_translation_acceleration=control.max_translation_acceleration,
                max_translation_jerk=control.max_translation_jerk,
                max_rotation_velocity=control.max_rotation_velocity,
                max_rotation_acceleration=control.max_rotation_acceleration,
                max_rotation_jerk=control.max_rotation_jerk,
                cartesian_filter_cutoff_hz=control.cartesian_filter_cutoff_hz,
            ),
        )
        if not enable_motion_after_xr_ready(
            reader, bridge, grip_off=config.xr.grip_off
        ):
            return 2

        native_gripper = _franka_bridge.FrankaGripper(args.robot_ip)
        gripper_state = native_gripper.read_once()
        gripper = GripperWorker(
            native_gripper,
            max_width=float(gripper_state.max_width),
            speed=config.gripper.speed_m_s,
            initial_width=float(gripper_state.width),
            min_width_delta=0.001,
            force=config.gripper.force_n,
            epsilon_inner=config.gripper.epsilon_inner_m,
            epsilon_outer=config.gripper.epsilon_outer_m,
            nonfatal_command_errors=(
                _franka_bridge.GripperCommandException,
            ),
        )
        gripper.start()
        recorder = AsyncEpisodeRecorder(
            LeRobotBackend(repo_id=args.repo_id, root=args.dataset_root)
        )
        supervisor = TeleopSupervisor(
            xr_reader=reader,
            event_detector=InputEventDetector(
                config.xr.grip_on, config.xr.grip_off
            ),
            state_machine=_machine(config),
            bridge=bridge,
            gripper=gripper,
            recorder=recorder,
            clock=SystemClock(),
            task=args.task,
            rate_hz=config.control.rate_hz,
            diagnostic_output=print_status_line if args.control_diagnostics else None,
            diagnostic_period_ticks=config.control.rate_hz,
        )
        supervisor.run(max_ticks=args.ticks)
    finally:
        if recorder is not None:
            recorder.close()
        if gripper is not None:
            gripper.close()
        if sdk_initialized:
            sdk.close()
        if bridge is not None:
            bridge.request_stop()
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="franka-xr-teleop")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--xr-only", action="store_true")
    modes.add_argument("--franka-state-only", action="store_true")
    modes.add_argument("--teleop", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("config/default.yaml"))
    parser.add_argument("--ticks", type=int)
    parser.add_argument("--robot-ip", default="172.16.0.2")
    parser.add_argument("--task", default="Franka XR teleoperation")
    parser.add_argument("--repo-id", default="local/franka-xr-teleop")
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets"))
    parser.add_argument("--control-diagnostics", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.ticks is not None and args.ticks < 0:
        _parser().error("--ticks must be non-negative")
    config = load_config(args.config)
    diagnostic_ticks = 10 if args.ticks is None else args.ticks
    if args.dry_run:
        return _run_dry_run(config, diagnostic_ticks)
    if args.xr_only:
        return _run_xr_only(config, diagnostic_ticks)
    if args.franka_state_only:
        return _run_franka_state_only(args.robot_ip, diagnostic_ticks)
    return _run_teleop(args, config)


__all__ = [
    "enable_motion_after_xr_ready",
    "main",
    "require_move_acknowledgement",
]
