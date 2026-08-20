"""Consistent, hardware-independent snapshots from XRoboToolkit."""

from __future__ import annotations

import importlib
import math
import sys
import time
from ctypes import CDLL
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path
from types import ModuleType
from typing import Protocol

from franka_xr_teleop.config import XrConfig


class XrSdkProtocol(Protocol):
    def init(self) -> None: ...

    def close(self) -> None: ...

    def get_time_stamp_ns(self) -> int: ...

    def get_right_controller_pose(self) -> Sequence[float]: ...

    def get_right_trigger(self) -> float: ...

    def get_right_grip(self) -> float: ...

    def get_A_button(self) -> bool: ...

    def get_B_button(self) -> bool: ...

    def get_right_axis_click(self) -> bool: ...


class XrSdkAdapter:
    """Lazily import and delegate to the optional ``xrobotoolkit_sdk`` module."""

    def __init__(self) -> None:
        self._module: ModuleType | None = None

    def _sdk(self) -> ModuleType:
        if self._module is None:
            runtime = Path(sys.prefix) / "lib" / "libPXREARobotSDK.so"
            if runtime.is_file():
                CDLL(str(runtime))
            self._module = importlib.import_module("xrobotoolkit_sdk")
        return self._module

    def init(self) -> None:
        self._sdk().init()

    def close(self) -> None:
        self._sdk().close()

    def get_time_stamp_ns(self) -> int:
        return self._sdk().get_time_stamp_ns()

    def get_right_controller_pose(self) -> Sequence[float]:
        return self._sdk().get_right_controller_pose()

    def get_right_trigger(self) -> float:
        return self._sdk().get_right_trigger()

    def get_right_grip(self) -> float:
        return self._sdk().get_right_grip()

    def get_A_button(self) -> bool:
        return self._sdk().get_A_button()

    def get_B_button(self) -> bool:
        return self._sdk().get_B_button()

    def get_right_axis_click(self) -> bool:
        return self._sdk().get_right_axis_click()


@dataclass(frozen=True, slots=True)
class XrSnapshot:
    source_timestamp_ns: int
    host_received_monotonic_ns: int
    right_controller_pose: tuple[float, float, float, float, float, float, float]
    trigger: float
    grip: float
    a: bool
    b: bool
    right_axis_click: bool


class XrSnapshotUnavailable(RuntimeError):
    """Raised when no complete, consistent XR snapshot can be read."""


class XrStartupError(RuntimeError):
    """Raised when XR is not safe and ready before motion enablement."""


def _timestamp(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError("XR source timestamp must be an integer")
    timestamp = int(value)
    if timestamp <= 0:
        raise ValueError("XR source timestamp must be positive")
    return timestamp


def _pose7(value: object) -> tuple[float, float, float, float, float, float, float]:
    if isinstance(value, (str, bytes)):
        raise ValueError("right controller pose must be a sequence")
    try:
        values = tuple(value)  # type: ignore[call-overload]
    except TypeError as exc:
        raise ValueError("right controller pose must be a sequence") from exc
    if len(values) != 7:
        raise ValueError("right controller pose must contain seven values")
    if any(isinstance(item, bool) or not isinstance(item, Real) for item in values):
        raise ValueError("right controller pose must contain numeric values")
    pose = tuple(float(item) for item in values)
    if not all(math.isfinite(item) for item in pose):
        raise ValueError("right controller pose must contain only finite values")
    quaternion_norm = math.sqrt(sum(item * item for item in pose[3:]))
    if not math.isclose(quaternion_norm, 1.0, rel_tol=1e-6, abs_tol=1e-6):
        raise ValueError("right controller quaternion must have unit norm")
    return pose  # type: ignore[return-value]


def _analog(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be numeric")
    analog = float(value)
    if not math.isfinite(analog) or not 0.0 <= analog <= 1.0:
        raise ValueError(f"{name} must be finite and within [0, 1]")
    return analog


def _button(name: str, value: object) -> bool:
    if type(value) is not bool:
        raise ValueError(f"{name} must be a bool")
    return value


class XrReader:
    """Read timestamp-bracketed groups without publishing torn XR state."""

    def __init__(
        self,
        sdk: XrSdkProtocol,
        *,
        retries: int | None = None,
        monotonic_ns: Callable[[], int] = time.monotonic_ns,
        config: XrConfig | None = None,
    ) -> None:
        xr_config = config or XrConfig()
        selected_retries = xr_config.snapshot_retries if retries is None else retries
        if isinstance(selected_retries, bool) or not isinstance(
            selected_retries, Integral
        ):
            raise ValueError("retries must be an integer")
        if selected_retries <= 0:
            raise ValueError("retries must be positive")
        if isinstance(xr_config.stale_timeout_ms, bool) or not isinstance(
            xr_config.stale_timeout_ms, Integral
        ):
            raise ValueError("stale_timeout_ms must be an integer")
        if xr_config.stale_timeout_ms <= 0:
            raise ValueError("stale_timeout_ms must be positive")

        self._sdk = sdk
        self._retries = int(selected_retries)
        self._monotonic_ns = monotonic_ns
        self._stale_timeout_ns = int(xr_config.stale_timeout_ms) * 1_000_000
        self.last_good: XrSnapshot | None = None

    @property
    def stale_timeout_ns(self) -> int:
        return self._stale_timeout_ns

    def read(self) -> XrSnapshot:
        last_error: Exception | None = None
        for _ in range(self._retries):
            try:
                first_timestamp = self._sdk.get_time_stamp_ns()
                pose = self._sdk.get_right_controller_pose()
                trigger = self._sdk.get_right_trigger()
                grip = self._sdk.get_right_grip()
                a = self._sdk.get_A_button()
                b = self._sdk.get_B_button()
                axis_click = self._sdk.get_right_axis_click()
                second_timestamp = self._sdk.get_time_stamp_ns()

                source_timestamp = _timestamp(first_timestamp)
                if source_timestamp != _timestamp(second_timestamp):
                    raise ValueError("XR source timestamp changed during snapshot read")
                if self.last_good is not None:
                    if source_timestamp == self.last_good.source_timestamp_ns:
                        return self.last_good
                    if source_timestamp < self.last_good.source_timestamp_ns:
                        raise ValueError("XR source timestamp moved backwards")

                received_at = self._host_time()
                snapshot = XrSnapshot(
                    source_timestamp_ns=source_timestamp,
                    host_received_monotonic_ns=received_at,
                    right_controller_pose=_pose7(pose),
                    trigger=_analog("right trigger", trigger),
                    grip=_analog("right grip", grip),
                    a=_button("A button", a),
                    b=_button("B button", b),
                    right_axis_click=_button("right axis click", axis_click),
                )
            except Exception as exc:
                last_error = exc
                continue

            self.last_good = snapshot
            return snapshot

        message = f"no consistent XR snapshot after {self._retries} attempts"
        raise XrSnapshotUnavailable(message) from last_error

    def _host_time(self) -> int:
        value = self._monotonic_ns()
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("monotonic_ns must return an integer")
        return int(value)

    def freshness_age_ns(self) -> int | None:
        if self.last_good is None:
            return None
        age_ns = self._host_time() - self.last_good.host_received_monotonic_ns
        return max(0, age_ns)

    def is_stale(self) -> bool:
        age_ns = self.freshness_age_ns()
        return age_ns is None or age_ns >= self._stale_timeout_ns


def wait_for_xr_ready(
    reader: XrReader,
    *,
    grip_off: float,
    timeout_s: float = 5.0,
    poll_interval_s: float = 0.01,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> XrSnapshot:
    """Wait for one valid XR snapshot with the right Grip released."""
    if not math.isfinite(timeout_s) or timeout_s <= 0.0:
        raise ValueError("timeout_s must be finite and positive")
    if not math.isfinite(poll_interval_s) or poll_interval_s <= 0.0:
        raise ValueError("poll_interval_s must be finite and positive")

    deadline = monotonic() + timeout_s
    saw_valid_snapshot = False
    while True:
        try:
            snapshot = reader.read()
        except XrSnapshotUnavailable:
            pass
        else:
            saw_valid_snapshot = True
            if snapshot.grip <= grip_off:
                return snapshot

        now = monotonic()
        if now >= deadline:
            if saw_valid_snapshot:
                raise XrStartupError(
                    "Release the right Grip before enabling motion"
                )
            raise XrStartupError(
                f"No valid XR snapshot received within {timeout_s:.1f} seconds"
            )
        sleep(min(poll_interval_s, deadline - now))
