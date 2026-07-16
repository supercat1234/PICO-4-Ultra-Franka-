from __future__ import annotations

import builtins
from dataclasses import replace

import numpy as np
import pytest

from franka_xr_teleop.cli import (
    enable_motion_after_xr_ready,
    main,
    require_move_acknowledgement,
)
from franka_xr_teleop.franka_bridge import FakeFrankaBridge, StateSnapshot
from franka_xr_teleop.geometry import RelativePoseMapper
from franka_xr_teleop.input_events import InputEventDetector, InputEvents
from franka_xr_teleop.models import (
    ControlDecision,
    ControlMode,
    GripperCommand,
    RecordCommand,
)
from franka_xr_teleop.safety import SafetyLimiter
from franka_xr_teleop.state_machine import TeleopStateMachine
from franka_xr_teleop.supervisor import TeleopSupervisor
from franka_xr_teleop.xr_input import XrSnapshot, XrSnapshotUnavailable


class FakeClock:
    def __init__(self, *, start_ns: int = 0) -> None:
        self.now_ns = start_ns
        self.deadlines: list[int] = []

    def monotonic_ns(self) -> int:
        return self.now_ns

    def sleep_until(self, deadline_ns: int) -> None:
        self.deadlines.append(deadline_ns)
        self.now_ns = max(self.now_ns, deadline_ns)


class ReplayXrReader:
    def __init__(self, snapshots: list[XrSnapshot]) -> None:
        self._snapshots = iter(snapshots)

    def read(self) -> XrSnapshot:
        return next(self._snapshots)

    def is_stale(self) -> bool:
        return False


class FakeRecorder:
    def __init__(self, *, recording: bool = True) -> None:
        self.is_recording = recording
        self.frames: list[dict[str, object]] = []
        self.start_calls: list[str] = []
        self.save_calls = 0
        self.abort_calls = 0

    def start_episode(self, task: str) -> None:
        self.start_calls.append(task)
        self.is_recording = True

    def save_episode(self) -> None:
        self.save_calls += 1
        self.is_recording = False

    def abort_episode(self) -> None:
        self.abort_calls += 1
        self.is_recording = False

    def add_frame(self, frame: dict[str, object]) -> None:
        self.frames.append(frame)


class FakeGripper:
    accepted_target_width = 0.08
    measured_width = 0.08
    last_error: Exception | None = None

    def submit(self, command: object) -> bool:
        return True


def snapshot(
    ts: int,
    *,
    x: float = 0.0,
    grip: float = 0.0,
    axis: bool = False,
) -> XrSnapshot:
    return XrSnapshot(
        source_timestamp_ns=ts,
        host_received_monotonic_ns=ts,
        right_controller_pose=(x, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        trigger=0.5,
        grip=grip,
        a=False,
        b=False,
        right_axis_click=axis,
    )


def make_machine() -> TeleopStateMachine:
    mapper = RelativePoseMapper(
        np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float),
        position_scale=0.5,
        rotation_scale=0.5,
    )
    limiter = SafetyLimiter(
        max_translation_velocity=10.0,
        max_rotation_velocity=10.0,
        activation_envelope_m=1.0,
        jump_translation_m=0.2,
        jump_rotation_rad=np.pi,
        max_translation_acceleration=1000.0,
        max_rotation_acceleration=1000.0,
        max_translation_jerk=100_000.0,
        max_rotation_jerk=100_000.0,
    )
    return TeleopStateMachine(mapper=mapper, limiter=limiter)


def make_supervisor(
    clock: FakeClock,
    xr: ReplayXrReader,
    bridge: FakeFrankaBridge,
    recorder: FakeRecorder,
) -> TeleopSupervisor:
    return TeleopSupervisor(
        xr_reader=xr,
        event_detector=InputEventDetector(),
        state_machine=make_machine(),
        bridge=bridge,
        gripper=FakeGripper(),
        recorder=recorder,
        clock=clock,
        task="move safely",
        rate_hz=30,
    )


def test_supervisor_records_exact_safe_action_and_aborts_on_axis_click():
    clock = FakeClock()
    xr = ReplayXrReader(
        [
            snapshot(1),
            snapshot(2, grip=0.95),
            snapshot(3, x=0.10, grip=0.95),
            snapshot(4, x=0.10, grip=0.95, axis=True),
        ]
    )
    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    recorder = FakeRecorder()

    make_supervisor(clock, xr, bridge, recorder).run(max_ticks=4)

    assert bridge.targets[-1][1, 3] == pytest.approx(-0.05)
    recorded_actions = [frame["action"] for frame in recorder.frames]
    assert any(action[1] == pytest.approx(-0.05) for action in recorded_actions)
    assert recorder.abort_calls == 1
    assert bridge.hold_calls >= 1
    assert clock.deadlines == [33_333_333, 66_666_666, 99_999_999, 133_333_332]


def test_each_tick_reads_robot_once_and_preserves_core_operation_order():
    calls: list[str] = []

    class OrderedBridge(FakeFrankaBridge):
        def get_state(self) -> StateSnapshot:
            calls.append("robot")
            return super().get_state()

        def hold(self) -> None:
            calls.append("arm")
            super().hold()

    class OrderedReader(ReplayXrReader):
        def read(self) -> XrSnapshot:
            calls.append("xr")
            return super().read()

    class OrderedDetector:
        def update(self, value: XrSnapshot) -> InputEvents:
            calls.append("events")
            return InputEvents()

    class OrderedMachine:
        mode = ControlMode.HOLD

        def step(
            self,
            value: XrSnapshot,
            events: InputEvents,
            robot_pose: np.ndarray,
            now_ns: int,
        ) -> ControlDecision:
            calls.append("decision")
            return ControlDecision(
                mode=ControlMode.HOLD,
                arm_target=None,
                bridge_hold=True,
                gripper_command=GripperCommand.NONE,
                record_command=RecordCommand.NONE,
            )

    class OrderedClock(FakeClock):
        def sleep_until(self, deadline_ns: int) -> None:
            calls.append("sleep")
            super().sleep_until(deadline_ns)

    supervisor = TeleopSupervisor(
        xr_reader=OrderedReader([snapshot(1)]),
        event_detector=OrderedDetector(),
        state_machine=OrderedMachine(),
        bridge=OrderedBridge(initial_pose=np.eye(4)),
        gripper=FakeGripper(),
        recorder=FakeRecorder(recording=False),
        clock=OrderedClock(),
        task="order",
    )

    supervisor.run(max_ticks=1)

    assert calls == ["robot", "xr", "events", "decision", "arm", "sleep"]


@pytest.mark.parametrize(
    ("state_change", "expected_mode", "expected_source"),
    [
        ({"watchdog_expired": True}, ControlMode.HOLD, "bridge_watchdog"),
        ({"worker_error": "joint reflex"}, ControlMode.FAULT, "libfranka_worker"),
        ({"pose": np.full((4, 4), np.nan)}, ControlMode.HOLD, "robot_state"),
    ],
)
def test_bridge_failures_have_required_level_and_structured_reason(
    state_change: dict[str, object],
    expected_mode: ControlMode,
    expected_source: str,
):
    class StateBridge(FakeFrankaBridge):
        def get_state(self) -> StateSnapshot:
            return replace(super().get_state(), **state_change)

    bridge = StateBridge(initial_pose=np.eye(4))
    supervisor = make_supervisor(
        FakeClock(), ReplayXrReader([snapshot(1)]), bridge, FakeRecorder()
    )

    supervisor.run(max_ticks=1)

    assert supervisor.state_machine.mode is expected_mode
    assert supervisor.reasons[-1]["source"] == expected_source
    assert supervisor.reasons[-1]["mode"] == expected_mode.name
    assert bridge.hold_calls >= 1


def test_supervisor_exits_after_first_worker_fault():
    class WorkerErrorBridge(FakeFrankaBridge):
        def get_state(self) -> StateSnapshot:
            return replace(super().get_state(), worker_error="motion aborted")

    clock = FakeClock()
    bridge = WorkerErrorBridge(initial_pose=np.eye(4))
    supervisor = make_supervisor(
        clock, ReplayXrReader([snapshot(1)]), bridge, FakeRecorder()
    )

    supervisor.run(max_ticks=5)

    assert len(supervisor.reasons) == 1
    assert bridge.stop_calls == 1
    assert clock.deadlines == []


def test_gripper_sticky_error_holds_without_becoming_fault():
    gripper = FakeGripper()
    gripper.last_error = RuntimeError("hand unavailable")
    supervisor = TeleopSupervisor(
        xr_reader=ReplayXrReader([snapshot(1)]),
        event_detector=InputEventDetector(),
        state_machine=make_machine(),
        bridge=FakeFrankaBridge(initial_pose=np.eye(4)),
        gripper=gripper,
        recorder=FakeRecorder(),
        clock=FakeClock(),
        task="move safely",
    )

    supervisor.run(max_ticks=1)

    assert supervisor.state_machine.mode is ControlMode.HOLD
    assert supervisor.reasons[-1]["source"] == "gripper"


def test_gripper_submit_failure_holds_without_becoming_fault():
    class RejectingGripper(FakeGripper):
        def submit(self, command: object) -> bool:
            raise RuntimeError("hand queue unavailable")

    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    supervisor = TeleopSupervisor(
        xr_reader=ReplayXrReader([snapshot(1)]),
        event_detector=InputEventDetector(),
        state_machine=make_machine(),
        bridge=bridge,
        gripper=RejectingGripper(),
        recorder=FakeRecorder(recording=False),
        clock=FakeClock(),
        task="move safely",
    )

    supervisor.run(max_ticks=1)

    assert supervisor.state_machine.mode is ControlMode.HOLD
    assert supervisor.reasons[-1]["source"] == "gripper"
    assert bridge.stop_calls == 0


@pytest.mark.parametrize("stale", [False, True])
def test_xr_read_and_stale_failures_hold_with_structured_reason(stale: bool):
    class UnavailableReader(ReplayXrReader):
        def read(self) -> XrSnapshot:
            if not stale:
                raise RuntimeError("XR unavailable")
            return super().read()

        def is_stale(self) -> bool:
            return stale

    supervisor = make_supervisor(
        FakeClock(),
        UnavailableReader([snapshot(1)]),
        FakeFrankaBridge(initial_pose=np.eye(4)),
        FakeRecorder(recording=False),
    )

    supervisor.run(max_ticks=1)

    assert supervisor.state_machine.mode is ControlMode.HOLD
    assert supervisor.reasons[-1]["source"] == (
        "xr_stale" if stale else "xr_read"
    )


def test_recorder_failure_holds_and_invalidates_supervisor_recording():
    class FailingRecorder(FakeRecorder):
        def add_frame(self, frame: dict[str, object]) -> None:
            raise RuntimeError("frame queue full")

    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    supervisor = make_supervisor(
        FakeClock(), ReplayXrReader([snapshot(1)]), bridge, FailingRecorder()
    )

    supervisor.run(max_ticks=1)

    assert supervisor.state_machine.mode is ControlMode.HOLD
    assert supervisor.reasons[-1]["source"] == "recorder"
    assert bridge.hold_calls >= 1


def test_teleop_requires_literal_move_before_starting_bridge():
    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    output: list[str] = []

    assert not require_move_acknowledgement(
        bridge, input_fn=lambda _: "move", output_fn=output.append
    )
    assert not bridge.started
    assert any("motion" in line.lower() for line in output)

    assert require_move_acknowledgement(
        bridge, input_fn=lambda _: "MOVE", output_fn=output.append
    )
    assert bridge.started


def test_xr_readiness_failure_does_not_start_bridge():
    class UnavailableReader:
        def read(self) -> XrSnapshot:
            raise XrSnapshotUnavailable("starting")

    class StartupClock:
        def __init__(self) -> None:
            self.now = 0.0

        def monotonic(self) -> float:
            return self.now

        def sleep(self, seconds: float) -> None:
            self.now += seconds

    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    output: list[str] = []
    clock = StartupClock()

    enabled = enable_motion_after_xr_ready(
        UnavailableReader(),
        bridge,
        grip_off=0.8,
        timeout_s=0.02,
        poll_interval_s=0.01,
        monotonic=clock.monotonic,
        sleep=clock.sleep,
        input_fn=lambda _: "MOVE",
        output_fn=output.append,
    )

    assert not enabled
    assert not bridge.started
    assert any("XR not ready" in line for line in output)


def test_released_xr_then_move_starts_bridge():
    bridge = FakeFrankaBridge(initial_pose=np.eye(4))

    enabled = enable_motion_after_xr_ready(
        ReplayXrReader([snapshot(1, grip=0.0)]),
        bridge,
        grip_off=0.8,
        input_fn=lambda _: "MOVE",
        output_fn=lambda _: None,
    )

    assert enabled
    assert bridge.started


def test_dry_run_needs_no_xr_sdk_franka_or_lerobot(monkeypatch, tmp_path):
    real_import = builtins.__import__

    def guarded_import(name: str, *args: object, **kwargs: object):
        if name.startswith(("xrobotoolkit_sdk", "lerobot")):
            raise AssertionError(f"optional dependency imported: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    assert main(
        [
            "--dry-run",
            "--ticks",
            "3",
            "--config",
            "config/default.yaml",
        ]
    ) == 0
