"""Single-writer, bounded LeRobot episode recording."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from queue import Full, Queue
from threading import BoundedSemaphore, Event, Lock, Thread
from typing import Any, Protocol

import numpy as np

from .dataset_schema import FEATURES


class RecorderError(RuntimeError):
    """Base class for recorder lifecycle failures."""


class RecorderOverflow(RecorderError):
    """Raised when the bounded frame capacity is exhausted."""


class RecorderPoisoned(RecorderError):
    """Raised once an episode can no longer be recorded safely."""


class _DatasetBackend(Protocol):
    def add_frame(self, frame: dict[str, Any]) -> None: ...

    def save_episode(self) -> None: ...

    def abort_episode(self) -> None: ...

    def finalize(self) -> None: ...


class LeRobotBackend:
    """Lazy, exact adapter for ``lerobot[dataset]==0.6.0``."""

    def __init__(self, *, repo_id: str, root: str | Path) -> None:
        self.repo_id = repo_id
        self.root = Path(root)
        self._dataset: Any | None = None
        self._finalized = False

    def _get_dataset(self) -> Any:
        if self._finalized:
            raise RecorderError("LeRobot backend is finalized")
        if self._dataset is None:
            from lerobot.datasets.lerobot_dataset import LeRobotDataset

            self._dataset = LeRobotDataset.create(
                repo_id=self.repo_id,
                fps=30,
                features=FEATURES,
                root=self.root,
                robot_type="franka_cartesian_xr",
                use_videos=False,
            )
        return self._dataset

    def add_frame(self, frame: dict[str, Any]) -> None:
        converted: dict[str, Any] = {}
        for name, feature in FEATURES.items():
            if name not in frame:
                raise ValueError(f"frame is missing required feature: {name}")
            value = np.array(frame[name], dtype=feature["dtype"], copy=True)
            if value.shape != feature["shape"]:
                raise ValueError(
                    f"{name} must have shape {feature['shape']}, got {value.shape}"
                )
            converted[name] = value
        task = frame.get("task")
        if not isinstance(task, str) or not task:
            raise ValueError("frame task must be a non-empty string")
        converted["task"] = task
        self._get_dataset().add_frame(converted)

    def save_episode(self) -> None:
        self._get_dataset().save_episode(parallel_encoding=True)

    def abort_episode(self) -> None:
        if self._dataset is not None:
            self._dataset.clear_episode_buffer(delete_images=True)

    def finalize(self) -> None:
        if self._finalized:
            return
        self._finalized = True
        if self._dataset is not None:
            self._dataset.finalize()


@dataclass(slots=True)
class _Acknowledgement:
    done: Event = field(default_factory=Event)
    error: BaseException | None = None


@dataclass(slots=True)
class Frame:
    value: dict[str, Any]


@dataclass(slots=True)
class Save:
    acknowledgement: _Acknowledgement


@dataclass(slots=True)
class Abort:
    acknowledgement: _Acknowledgement | None = None


@dataclass(slots=True)
class Shutdown:
    acknowledgement: _Acknowledgement


_Command = Frame | Save | Abort | Shutdown


class AsyncEpisodeRecorder:
    """Serialize all backend calls on one writer thread.

    The command queue has one slot beyond the permitted number of outstanding
    frames. Frame slots are released only after backend processing, so a slow
    writer cannot hide pressure by merely dequeuing a frame.
    """

    def __init__(
        self,
        backend: _DatasetBackend,
        *,
        frame_capacity: int = 64,
    ) -> None:
        if isinstance(frame_capacity, bool) or frame_capacity <= 0:
            raise ValueError("frame_capacity must be a positive integer")
        self._backend = backend
        self._commands: Queue[_Command] = Queue(maxsize=frame_capacity + 1)
        self._frame_slots = BoundedSemaphore(frame_capacity)
        self._lock = Lock()
        self._active = False
        self._closed = False
        self._poisoned = False
        self._failure: BaseException | None = None
        self._task: str | None = None
        self._writer = Thread(
            target=self._run,
            name="lerobot-episode-writer",
            daemon=True,
        )
        self._writer.start()

    @property
    def poisoned(self) -> bool:
        with self._lock:
            return self._poisoned

    def _poison_message(self) -> str:
        if self._failure is None:
            return "recorder is poisoned"
        return f"recorder is poisoned: {self._failure}"

    def _ensure_usable(self) -> None:
        if self._closed:
            raise RecorderError("recorder is closed")
        if self._poisoned:
            raise RecorderPoisoned(self._poison_message()) from self._failure

    def start_episode(self, task: str) -> None:
        if not isinstance(task, str) or not task:
            raise ValueError("task must be a non-empty string")
        with self._lock:
            self._ensure_usable()
            if self._active:
                raise RecorderError("an episode is already active")
            self._task = task
            self._active = True

    def add_frame(self, frame: dict[str, Any]) -> None:
        with self._lock:
            self._ensure_usable()
            if not self._active or self._task is None:
                raise RecorderError("no episode is active")
            if not self._frame_slots.acquire(blocking=False):
                self._poisoned = True
                self._active = False
                self._task = None
                try:
                    self._commands.put_nowait(Abort())
                except Full as exc:  # The extra control slot makes this unreachable.
                    raise RecorderError("reserved abort slot is unavailable") from exc
                raise RecorderOverflow("frame queue capacity exceeded")
            queued = dict(frame)
            queued["task"] = self._task
            try:
                self._commands.put_nowait(Frame(queued))
            except Full:
                self._frame_slots.release()
                raise

    def _wait_acknowledgement(self, acknowledgement: _Acknowledgement) -> None:
        acknowledgement.done.wait()
        if acknowledgement.error is not None:
            raise RecorderPoisoned(self._poison_message()) from acknowledgement.error

    def save_episode(self) -> None:
        with self._lock:
            self._ensure_usable()
            if not self._active:
                raise RecorderError("no episode is active")
            self._active = False
            self._task = None
            acknowledgement = _Acknowledgement()
            self._commands.put(Save(acknowledgement))
        self._wait_acknowledgement(acknowledgement)

    def abort_episode(self) -> None:
        with self._lock:
            self._ensure_usable()
            if not self._active:
                raise RecorderError("no episode is active")
            self._active = False
            self._task = None
            acknowledgement = _Acknowledgement()
            self._commands.put(Abort(acknowledgement))
        self._wait_acknowledgement(acknowledgement)

    def wait_idle(self) -> None:
        self._commands.join()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            active = self._active
            self._active = False
            self._task = None

        if active:
            abort_ack = _Acknowledgement()
            self._commands.put(Abort(abort_ack))
            abort_ack.done.wait()

        shutdown_ack = _Acknowledgement()
        self._commands.put(Shutdown(shutdown_ack))
        shutdown_ack.done.wait()
        self._writer.join()
        if shutdown_ack.error is not None:
            raise RecorderPoisoned(self._poison_message()) from shutdown_ack.error

    def _mark_failed(self, error: BaseException) -> None:
        with self._lock:
            self._poisoned = True
            if self._failure is None:
                self._failure = error
            self._active = False
            self._task = None

    def _acknowledge(
        self,
        acknowledgement: _Acknowledgement | None,
        error: BaseException | None = None,
    ) -> None:
        if acknowledgement is not None:
            acknowledgement.error = error
            acknowledgement.done.set()

    def _run(self) -> None:
        while True:
            command = self._commands.get()
            stop = False
            try:
                if isinstance(command, Frame):
                    if not self.poisoned:
                        try:
                            self._backend.add_frame(command.value)
                        except BaseException as exc:
                            self._mark_failed(exc)
                            try:
                                self._backend.abort_episode()
                            except BaseException:
                                pass
                elif isinstance(command, Save):
                    try:
                        self._backend.save_episode()
                    except BaseException as exc:
                        self._mark_failed(exc)
                        self._acknowledge(command.acknowledgement, exc)
                    else:
                        self._acknowledge(command.acknowledgement)
                elif isinstance(command, Abort):
                    try:
                        self._backend.abort_episode()
                    except BaseException as exc:
                        self._mark_failed(exc)
                        self._acknowledge(command.acknowledgement, exc)
                    else:
                        self._acknowledge(command.acknowledgement)
                else:
                    try:
                        self._backend.finalize()
                    except BaseException as exc:
                        self._mark_failed(exc)
                        self._acknowledge(command.acknowledgement, exc)
                    else:
                        self._acknowledge(command.acknowledgement)
                    stop = True
            finally:
                if isinstance(command, Frame):
                    self._frame_slots.release()
                self._commands.task_done()
            if stop:
                return
