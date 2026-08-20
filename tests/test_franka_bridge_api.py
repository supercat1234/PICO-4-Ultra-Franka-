from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from franka_xr_teleop.franka_bridge import (
    ControllerOptions,
    FakeFrankaBridge,
    NativeFrankaBridge,
    read_robot_state_once,
)


@pytest.fixture
def fake_native():
    instances = []

    class FakeController:
        def __init__(self, hostname, options):
            self.hostname = hostname
            self.options = options
            self.targets = []
            self.started = False
            self.hold_calls = 0
            self.stop_calls = 0
            instances.append(self)

        def start(self):
            self.started = True

        def set_target(self, pose, heartbeat_ns):
            self.targets.append((np.array(pose, copy=True), heartbeat_ns))

        def hold(self):
            self.hold_calls += 1

        def request_stop(self):
            self.stop_calls += 1

        def get_state(self):
            commanded_pose = np.eye(4)
            commanded_pose[0, 3] = 0.25
            desired_pose = np.eye(4)
            desired_pose[1, 3] = 0.20
            return SimpleNamespace(
                pose=np.eye(4),
                desired_pose=desired_pose,
                commanded_pose=commanded_pose,
                generator_pose=np.eye(4),
                desired_velocity=np.arange(6, dtype=float) + 10.0,
                commanded_velocity=np.arange(6, dtype=float),
                commanded_acceleration=np.arange(6, dtype=float) + 20.0,
                control_command_success_rate=0.99,
                dt_sec=0.002,
                controller_active=True,
                q=np.zeros(7),
                dq=np.zeros(7),
                wrench=np.zeros(6),
                timestamp_ns=123,
                watchdog_expired=False,
                worker_error="",
            )

    return SimpleNamespace(
        CartesianPoseJointImpedance=FakeController,
        ControllerOptions=lambda **kwargs: SimpleNamespace(**kwargs),
        instances=instances,
    )


def test_bridge_accepts_only_finite_homogeneous_4x4(fake_native):
    bridge = NativeFrankaBridge("172.16.0.2", native_module=fake_native)
    bridge.set_target(np.eye(4))
    with pytest.raises(ValueError, match=r"shape \(4, 4\)"):
        bridge.set_target(np.eye(3))
    bad = np.eye(4)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bridge.set_target(bad)
    bad = np.eye(4)
    bad[3, 0] = 0.1
    with pytest.raises(ValueError, match="homogeneous"):
        bridge.set_target(bad)

    target, heartbeat_ns = fake_native.instances[0].targets[0]
    assert target.flags.c_contiguous
    assert heartbeat_ns > 0


def test_native_bridge_lifecycle_and_state_forwarding(fake_native):
    options = ControllerOptions(watchdog_ms=80, realtime=False)
    bridge = NativeFrankaBridge(
        "172.16.0.2", options=options, native_module=fake_native
    )
    bridge.start()
    bridge.hold()
    state = bridge.get_state()
    bridge.request_stop()

    native = fake_native.instances[0]
    assert native.hostname == "172.16.0.2"
    assert native.options.watchdog_ms == 80
    assert native.options.realtime is False
    assert native.options.trajectory_natural_frequency == pytest.approx(2.0)
    assert native.options.cartesian_filter_cutoff_hz == pytest.approx(10.0)
    assert native.started
    assert native.hold_calls == 1
    assert native.stop_calls == 1
    assert state.pose.shape == (4, 4)
    assert state.desired_pose[1, 3] == pytest.approx(0.20)
    assert state.commanded_pose[0, 3] == pytest.approx(0.25)
    assert state.generator_pose.shape == (4, 4)
    np.testing.assert_allclose(state.commanded_velocity, np.arange(6))
    np.testing.assert_allclose(state.desired_velocity, np.arange(6) + 10.0)
    np.testing.assert_allclose(state.commanded_acceleration, np.arange(6) + 20.0)
    assert state.control_command_success_rate == pytest.approx(0.99)
    assert state.dt_sec == pytest.approx(0.002)
    assert state.controller_active
    assert state.q.shape == (7,)


def test_fake_bridge_is_hardware_free_and_copies_values():
    initial = np.eye(4)
    bridge = FakeFrankaBridge(initial_pose=initial)
    initial[0, 3] = 99.0
    bridge.start()

    target = np.eye(4)
    target[1, 3] = -0.05
    bridge.set_target(target, heartbeat_ns=10)
    target[1, 3] = 9.0
    bridge.hold()
    bridge.request_stop()

    assert bridge.get_state().pose[0, 3] == 0.0
    assert bridge.get_state().commanded_pose[0, 3] == 0.0
    assert bridge.get_state().generator_pose[0, 3] == 0.0
    assert bridge.get_state().commanded_velocity.shape == (6,)
    assert not bridge.get_state().controller_active
    assert bridge.targets[0][1, 3] == pytest.approx(-0.05)
    assert bridge.hold_calls == 1
    assert bridge.stop_calls == 1


def test_compiled_native_object_is_constructible_without_connecting():
    native = pytest.importorskip("franka_xr_teleop._franka_bridge")
    assert issubclass(native.GripperCommandException, RuntimeError)
    bridge = NativeFrankaBridge("unused.invalid", options=ControllerOptions(realtime=False))
    bridge.set_target(np.eye(4), heartbeat_ns=1)
    bridge.hold()
    assert bridge.get_state().pose.shape == (4, 4)
    assert bridge.get_state().commanded_pose.shape == (4, 4)
    bridge.request_stop()


def test_read_once_wrapper_uses_read_only_native_entrypoint():
    calls = []
    native = SimpleNamespace(
        read_robot_state_once=lambda hostname, realtime: (
            calls.append((hostname, realtime))
            or SimpleNamespace(
                pose=np.eye(4),
                desired_pose=np.eye(4),
                commanded_pose=np.eye(4),
                generator_pose=np.eye(4),
                desired_velocity=np.zeros(6),
                commanded_velocity=np.zeros(6),
                commanded_acceleration=np.zeros(6),
                control_command_success_rate=1.0,
                dt_sec=0.0,
                controller_active=False,
                q=np.arange(7),
                dq=np.zeros(7),
                wrench=np.zeros(6),
                timestamp_ns=456,
                watchdog_expired=False,
                worker_error="",
            )
        )
    )
    state = read_robot_state_once("172.16.0.2", realtime=False, native_module=native)
    assert calls == [("172.16.0.2", False)]
    assert state.timestamp_ns == 456
    assert state.commanded_pose.shape == (4, 4)
    assert state.generator_pose.shape == (4, 4)
    assert state.commanded_velocity.shape == (6,)
    assert state.desired_velocity.shape == (6,)
    assert state.commanded_acceleration.shape == (6,)
