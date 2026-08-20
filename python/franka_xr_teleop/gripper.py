"""Serialized, latest-target Franka Hand control."""

from __future__ import annotations

import math
import threading
from numbers import Real
from typing import Callable, Protocol


class GripperBackend(Protocol):
    def move(self, width: float, speed: float) -> object: ...

    def grasp(
        self,
        width: float,
        speed: float,
        force: float,
        epsilon_inner: float,
        epsilon_outer: float,
    ) -> object: ...

    def stop(self) -> object: ...

    def read_once(self) -> object: ...


class GripperWorker:
    """Execute continuous width targets without queuing obsolete commands."""

    def __init__(
        self,
        backend: GripperBackend,
        *,
        max_width: float,
        speed: float,
        initial_width: float | None = None,
        min_width_delta: float = 0.001,
        force: float = 10.0,
        epsilon_inner: float = 0.005,
        epsilon_outer: float = 0.005,
        state_poll_interval_s: float = 0.1,
        nonfatal_command_errors: tuple[type[BaseException], ...] = (),
    ) -> None:
        self._backend = backend
        self._max_width = float(max_width)
        self._speed = float(speed)
        self._min_width_delta = float(min_width_delta)
        self._force = float(force)
        self._epsilon_inner = float(epsilon_inner)
        self._epsilon_outer = float(epsilon_outer)
        self._state_poll_interval_s = float(state_poll_interval_s)
        self._nonfatal_command_errors = tuple(nonfatal_command_errors)
        if (
            not math.isfinite(self._state_poll_interval_s)
            or self._state_poll_interval_s <= 0.0
        ):
            raise ValueError("state_poll_interval_s must be finite and positive")
        starting_width = self._max_width if initial_width is None else float(initial_width)
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._close_lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(target=self._run, name="franka-gripper")
        self._started = False
        self._closed = False
        self._executing = False
        self._latest_target_width: float | None = None
        self._accepted_target_width = starting_width
        self._measured_width = starting_width
        self._is_grasped = False
        self._last_error: Exception | None = None
        self._last_warning: str | None = None

    @property
    def accepted_target_width(self) -> float:
        with self._lock:
            return self._accepted_target_width

    @property
    def last_error(self) -> Exception | None:
        with self._lock:
            return self._last_error

    @property
    def measured_width(self) -> float:
        with self._lock:
            return self._measured_width

    @property
    def is_grasped(self) -> bool:
        with self._lock:
            return self._is_grasped

    def take_warning(self) -> str | None:
        with self._lock:
            warning = self._last_warning
            self._last_warning = None
            return warning

    @property
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("gripper worker is closed")
            if self._started:
                return
            self._thread.start()
            self._started = True

    def submit(self, closure: float) -> bool:
        """Publish a normalized closure target; overwrite any waiting target."""
        if (
            isinstance(closure, bool)
            or not isinstance(closure, Real)
            or not math.isfinite(closure)
            or not 0.0 <= closure <= 1.0
        ):
            raise ValueError("gripper closure must be within [0, 1]")
        target_width = self._max_width * (1.0 - float(closure))

        with self._condition:
            if not self._started:
                raise RuntimeError("gripper worker is not started")
            if self._closed:
                raise RuntimeError("gripper worker is closed")
            if (
                abs(target_width - self._accepted_target_width)
                < self._min_width_delta
            ):
                return False
            self._accepted_target_width = target_width
            self._latest_target_width = target_width
            self._idle.clear()
            self._condition.notify()
            return True

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def close(self) -> None:
        with self._close_lock:
            with self._condition:
                if self._closed:
                    return
                if not self._started:
                    self._thread.start()
                    self._started = True
                self._closed = True
                self._latest_target_width = None
                self._condition.notify()
            self._thread.join()

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    self._condition.wait_for(
                        lambda: self._closed or self._latest_target_width is not None,
                        timeout=(
                            self._state_poll_interval_s
                            if self._is_grasped
                            else None
                        ),
                    )
                    if self._closed:
                        return
                    if self._latest_target_width is None:
                        poll_grasp_state = True
                        target_width = None
                    else:
                        poll_grasp_state = False
                        target_width = self._latest_target_width
                        self._latest_target_width = None
                        self._executing = True

                if poll_grasp_state:
                    self._poll_grasp_state()
                    continue

                assert target_width is not None
                try:
                    if target_width > 0.0:
                        self._backend.stop()
                    result = self._call_command(
                        self._backend.move, target_width, self._speed
                    )
                    state = self._backend.read_once()
                    self._update_state(state)
                    if result is False and target_width == 0.0:
                        contact_width = float(state.width)
                        grasped = self._call_command(
                            self._backend.grasp,
                            contact_width,
                            self._speed,
                            self._force,
                            self._epsilon_inner,
                            self._epsilon_outer,
                        )
                        state = self._backend.read_once()
                        self._update_state(state)
                        if grasped is False or not bool(state.is_grasped):
                            self._remember_warning(
                                "gripper grasp command did not secure an object"
                            )
                    elif result is False:
                        self._remember_warning(
                            "gripper move command did not reach the requested width"
                        )
                except Exception as exc:
                    self._remember_error(exc)
                finally:
                    with self._condition:
                        self._executing = False
                        if self._latest_target_width is None:
                            self._idle.set()
        finally:
            try:
                self._backend.stop()
            except Exception as exc:
                self._remember_error(exc)

    def _remember_error(self, error: Exception) -> None:
        with self._lock:
            if self._last_error is None:
                self._last_error = error

    def _remember_warning(self, warning: str) -> None:
        with self._lock:
            self._last_warning = warning

    def _call_command(
        self, command: Callable[..., object], *args: object
    ) -> object:
        try:
            return command(*args)
        except self._nonfatal_command_errors:
            return False

    def _poll_grasp_state(self) -> None:
        try:
            state = self._backend.read_once()
            was_grasped = self.is_grasped
            self._update_state(state)
            if was_grasped and not self.is_grasped:
                self._remember_warning("gripper lost the grasped object")
        except Exception as exc:
            self._remember_error(exc)

    def _update_state(self, state: object) -> None:
        with self._lock:
            self._measured_width = float(getattr(state, "width"))
            self._is_grasped = bool(getattr(state, "is_grasped", False))
