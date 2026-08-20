from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray


FloatArray = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class ControllerOptions:
    watchdog_ms: int = 100
    realtime: bool = True
    max_translation_velocity: float = 0.05
    max_translation_acceleration: float = 0.2
    max_translation_jerk: float = 1.0
    max_rotation_velocity: float = 0.3
    max_rotation_acceleration: float = 1.0
    max_rotation_jerk: float = 5.0
    trajectory_natural_frequency: float = 2.0
    cartesian_filter_cutoff_hz: float = 10.0

    def __post_init__(self) -> None:
        if type(self.watchdog_ms) is not int or self.watchdog_ms <= 0:
            raise ValueError("watchdog_ms must be a positive integer")
        if type(self.realtime) is not bool:
            raise ValueError("realtime must be a bool")
        for name in (
            "max_translation_velocity",
            "max_translation_acceleration",
            "max_translation_jerk",
            "max_rotation_velocity",
            "max_rotation_acceleration",
            "max_rotation_jerk",
            "trajectory_natural_frequency",
            "cartesian_filter_cutoff_hz",
        ):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.cartesian_filter_cutoff_hz > 1000.0:
            raise ValueError("cartesian_filter_cutoff_hz must not exceed 1000 Hz")


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    pose: FloatArray
    desired_pose: FloatArray
    commanded_pose: FloatArray
    generator_pose: FloatArray
    desired_velocity: FloatArray
    commanded_velocity: FloatArray
    commanded_acceleration: FloatArray
    q: FloatArray
    dq: FloatArray
    wrench: FloatArray
    timestamp_ns: int
    control_command_success_rate: float
    dt_sec: float
    watchdog_expired: bool = False
    controller_active: bool = False
    worker_error: str = ""


@runtime_checkable
class FrankaBridgeProtocol(Protocol):
    def start(self) -> None: ...

    def set_target(
        self, pose: NDArray[Any], heartbeat_ns: int | None = None
    ) -> None: ...

    def hold(self) -> None: ...

    def get_state(self) -> StateSnapshot: ...

    def request_stop(self) -> None: ...


def _validated_pose(pose: NDArray[Any]) -> FloatArray:
    try:
        matrix = np.asarray(pose, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("pose must contain numeric values") from exc
    if matrix.shape != (4, 4):
        raise ValueError(f"pose must have shape (4, 4), got {matrix.shape}")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("pose must contain only finite values")
    if not np.allclose(
        matrix[3], (0.0, 0.0, 0.0, 1.0), atol=1e-9, rtol=0.0
    ):
        raise ValueError("pose must be a homogeneous 4x4 transform")
    return np.array(matrix, dtype=np.float64, order="C", copy=True)


def _copy_state(state: Any) -> StateSnapshot:
    return StateSnapshot(
        pose=np.array(state.pose, dtype=np.float64, copy=True).reshape(4, 4),
        desired_pose=np.array(
            state.desired_pose, dtype=np.float64, copy=True
        ).reshape(4, 4),
        commanded_pose=np.array(
            state.commanded_pose, dtype=np.float64, copy=True
        ).reshape(4, 4),
        generator_pose=np.array(
            state.generator_pose, dtype=np.float64, copy=True
        ).reshape(4, 4),
        desired_velocity=np.array(
            state.desired_velocity, dtype=np.float64, copy=True
        ),
        commanded_velocity=np.array(
            state.commanded_velocity, dtype=np.float64, copy=True
        ),
        commanded_acceleration=np.array(
            state.commanded_acceleration, dtype=np.float64, copy=True
        ),
        q=np.array(state.q, dtype=np.float64, copy=True),
        dq=np.array(state.dq, dtype=np.float64, copy=True),
        wrench=np.array(state.wrench, dtype=np.float64, copy=True),
        timestamp_ns=int(state.timestamp_ns),
        control_command_success_rate=float(state.control_command_success_rate),
        dt_sec=float(state.dt_sec),
        watchdog_expired=bool(state.watchdog_expired),
        controller_active=bool(state.controller_active),
        worker_error=str(state.worker_error),
    )


class NativeFrankaBridge:
    def __init__(
        self,
        hostname: str,
        options: ControllerOptions | None = None,
        *,
        native_module: Any | None = None,
    ) -> None:
        if native_module is None:
            from . import _franka_bridge as native_module

        self._options = options or ControllerOptions()
        native_options = native_module.ControllerOptions(
            **{
                name: getattr(self._options, name)
                for name in self._options.__dataclass_fields__
            }
        )
        self._native = native_module.CartesianPoseJointImpedance(
            hostname, native_options
        )

    def start(self) -> None:
        self._native.start()

    def set_target(
        self, pose: NDArray[Any], heartbeat_ns: int | None = None
    ) -> None:
        timestamp = time.monotonic_ns() if heartbeat_ns is None else heartbeat_ns
        if type(timestamp) is not int or timestamp < 0:
            raise ValueError("heartbeat_ns must be a non-negative integer")
        self._native.set_target(_validated_pose(pose), timestamp)

    def hold(self) -> None:
        self._native.hold()

    def get_state(self) -> StateSnapshot:
        return _copy_state(self._native.get_state())

    def request_stop(self) -> None:
        self._native.request_stop()


class FakeFrankaBridge:
    def __init__(self, initial_pose: NDArray[Any]) -> None:
        pose = _validated_pose(initial_pose)
        self._state = StateSnapshot(
            pose=pose,
            desired_pose=pose.copy(),
            commanded_pose=pose.copy(),
            generator_pose=pose.copy(),
            desired_velocity=np.zeros(6),
            commanded_velocity=np.zeros(6),
            commanded_acceleration=np.zeros(6),
            q=np.zeros(7),
            dq=np.zeros(7),
            wrench=np.zeros(6),
            timestamp_ns=0,
            control_command_success_rate=1.0,
            dt_sec=0.0,
        )
        self.targets: list[FloatArray] = []
        self.heartbeats_ns: list[int] = []
        self.started = False
        self.hold_calls = 0
        self.stop_calls = 0

    def start(self) -> None:
        self.started = True
        self._state = replace(self._state, timestamp_ns=1)

    def set_target(
        self, pose: NDArray[Any], heartbeat_ns: int | None = None
    ) -> None:
        timestamp = time.monotonic_ns() if heartbeat_ns is None else heartbeat_ns
        if type(timestamp) is not int or timestamp < 0:
            raise ValueError("heartbeat_ns must be a non-negative integer")
        self.targets.append(_validated_pose(pose))
        self.heartbeats_ns.append(timestamp)

    def hold(self) -> None:
        self.hold_calls += 1

    def get_state(self) -> StateSnapshot:
        return StateSnapshot(
            pose=self._state.pose.copy(),
            desired_pose=self._state.desired_pose.copy(),
            commanded_pose=self._state.commanded_pose.copy(),
            generator_pose=self._state.generator_pose.copy(),
            desired_velocity=self._state.desired_velocity.copy(),
            commanded_velocity=self._state.commanded_velocity.copy(),
            commanded_acceleration=self._state.commanded_acceleration.copy(),
            q=self._state.q.copy(),
            dq=self._state.dq.copy(),
            wrench=self._state.wrench.copy(),
            timestamp_ns=self._state.timestamp_ns,
            control_command_success_rate=self._state.control_command_success_rate,
            dt_sec=self._state.dt_sec,
            watchdog_expired=self._state.watchdog_expired,
            controller_active=self._state.controller_active,
            worker_error=self._state.worker_error,
        )

    def request_stop(self) -> None:
        self.stop_calls += 1


def read_robot_state_once(
    hostname: str, *, realtime: bool = False, native_module: Any | None = None
) -> StateSnapshot:
    """Read one arm state without starting control or issuing a gripper command."""
    if native_module is None:
        from . import _franka_bridge as native_module

    return _copy_state(native_module.read_robot_state_once(hostname, realtime))


__all__ = [
    "ControllerOptions",
    "FakeFrankaBridge",
    "FrankaBridgeProtocol",
    "NativeFrankaBridge",
    "StateSnapshot",
    "read_robot_state_once",
]
