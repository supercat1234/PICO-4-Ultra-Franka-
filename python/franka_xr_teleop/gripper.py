"""Serialized, non-real-time Franka Hand commands."""

from __future__ import annotations

import threading
from queue import Full, Queue
from typing import Protocol

from franka_xr_teleop.models import GripperCommand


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


_STOP = object()


class GripperWorker:
    """Own a gripper backend and execute accepted state changes in order."""

    def __init__(
        self,
        backend: GripperBackend,
        *,
        max_width: float,
        speed: float,
        force: float,
        epsilon_inner: float,
        epsilon_outer: float,
        initial_width: float | None = None,
    ) -> None:
        self._backend = backend
        self._max_width = max_width
        self._speed = speed
        self._force = force
        self._epsilon_inner = epsilon_inner
        self._epsilon_outer = epsilon_outer
        self._commands: Queue[GripperCommand | object] = Queue(maxsize=2)
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(
            target=self._run,
            name="franka-gripper",
        )
        self._started = False
        self._closed = False
        self._pending = 0
        self._accepted_command: GripperCommand | None = None
        self._accepted_target_width = max_width
        self._measured_width = max_width if initial_width is None else initial_width
        self._last_error: Exception | None = None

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
    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def start(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("gripper worker is closed")
            if self._started:
                return
            self._thread.start()
            self._started = True

    def submit(self, command: GripperCommand) -> bool:
        """Accept a new state without blocking; return whether it was queued."""
        if command is GripperCommand.NONE:
            return False
        if command not in (GripperCommand.OPEN, GripperCommand.GRASP):
            raise ValueError(f"unsupported gripper command: {command!r}")

        with self._lock:
            if not self._started:
                raise RuntimeError("gripper worker is not started")
            if self._closed:
                raise RuntimeError("gripper worker is closed")
            if command is self._accepted_command:
                return False
            try:
                self._commands.put_nowait(command)
            except Full:
                return False
            self._accepted_command = command
            self._accepted_target_width = (
                self._max_width if command is GripperCommand.OPEN else 0.0
            )
            self._pending += 1
            self._idle.clear()
            return True

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    def close(self) -> None:
        with self._close_lock:
            with self._lock:
                if self._closed:
                    return
                if not self._started:
                    self._thread.start()
                    self._started = True
                self._closed = True
            self._commands.put(_STOP)
            self._thread.join()

    def _run(self) -> None:
        while True:
            command = self._commands.get()
            try:
                if command is _STOP:
                    try:
                        self._backend.stop()
                    except Exception as exc:
                        self._remember_error(exc)
                    return

                assert isinstance(command, GripperCommand)
                try:
                    if command is GripperCommand.GRASP:
                        result = self._backend.grasp(
                            0.0,
                            self._speed,
                            self._force,
                            self._epsilon_inner,
                            self._epsilon_outer,
                        )
                    else:
                        result = self._backend.move(self._max_width, self._speed)
                    if result is False:
                        raise RuntimeError(f"gripper {command.value} command failed")
                    state = self._backend.read_once()
                    with self._lock:
                        self._measured_width = float(state.width)
                except Exception as exc:
                    self._remember_error(exc)
                finally:
                    with self._lock:
                        self._pending -= 1
                        if self._pending == 0:
                            self._idle.set()
            finally:
                self._commands.task_done()

    def _remember_error(self, error: Exception) -> None:
        with self._lock:
            if self._last_error is None:
                self._last_error = error
