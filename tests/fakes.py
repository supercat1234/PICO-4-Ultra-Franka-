from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class XrFrame:
    timestamp: int = 1
    pose: Sequence[float] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    trigger: float = 0.0
    grip: float = 0.0
    a: bool = False
    b: bool = False
    right_axis_click: bool = False


def frame(**changes: object) -> XrFrame:
    return replace(XrFrame(), **changes)


class FakeXrSdk:
    def __init__(self, frames: Sequence[XrFrame], *, rollover_always: bool = False):
        if not frames:
            raise ValueError("frames must not be empty")
        self._frames = list(frames)
        self._frame_index = 0
        self._rollover_always = rollover_always
        self._rollover_count = 0
        self._timestamp_reads = 0
        self.roll_after_getter: str | None = None
        self.call_log: list[str] = []
        self.init_calls = 0
        self.close_calls = 0

    @classmethod
    def with_frames(cls, frames: Sequence[XrFrame]) -> FakeXrSdk:
        return cls(frames)

    @classmethod
    def always_rollover(cls) -> FakeXrSdk:
        return cls([frame(timestamp=1)], rollover_always=True)

    @property
    def _current(self) -> XrFrame:
        return self._frames[self._frame_index]

    def _advance(self) -> None:
        if self._frame_index < len(self._frames) - 1:
            self._frame_index += 1

    def _record_getter(self, name: str) -> None:
        self.call_log.append(name)
        if self.roll_after_getter == name:
            self._advance()
            self.roll_after_getter = None

    def init(self) -> None:
        self.call_log.append("init")
        self.init_calls += 1

    def close(self) -> None:
        self.call_log.append("close")
        self.close_calls += 1

    def get_time_stamp_ns(self) -> int:
        self.call_log.append("get_time_stamp_ns")
        self._timestamp_reads += 1
        timestamp = self._current.timestamp
        if self._rollover_always and self._timestamp_reads % 2 == 0:
            self._rollover_count += 1
            return timestamp + self._rollover_count
        return timestamp + self._rollover_count

    def get_right_controller_pose(self) -> Sequence[float]:
        value = self._current.pose
        self._record_getter("get_right_controller_pose")
        return value

    def get_right_trigger(self) -> float:
        value = self._current.trigger
        self._record_getter("get_right_trigger")
        return value

    def get_right_grip(self) -> float:
        value = self._current.grip
        self._record_getter("get_right_grip")
        return value

    def get_A_button(self) -> bool:
        value = self._current.a
        self._record_getter("get_A_button")
        return value

    def get_B_button(self) -> bool:
        value = self._current.b
        self._record_getter("get_B_button")
        return value

    def get_right_axis_click(self) -> bool:
        value = self._current.right_axis_click
        self._record_getter("get_right_axis_click")
        return value
