"""Timestamp-aware XR input edge detection with explicit safety priority."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real

from franka_xr_teleop.xr_input import XrSnapshot


@dataclass(frozen=True, slots=True)
class InputEvents:
    grip_rising: bool = False
    grip_falling: bool = False
    recapture: bool = False
    toggle_recording: bool = False
    abort: bool = False


class InputEventDetector:
    """Detect input edges once per source timestamp using Grip hysteresis."""

    def __init__(
        self,
        grip_on: float = 0.90,
        grip_off: float = 0.80,
        release_debounce_ms: int = 100,
    ) -> None:
        for name, value in (("grip_on", grip_on), ("grip_off", grip_off)):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(f"{name} must be a finite number")
        if not 0.0 <= grip_off < grip_on <= 1.0:
            raise ValueError("grip_off must be less than grip_on within [0, 1]")
        if type(release_debounce_ms) is not int or release_debounce_ms < 0:
            raise ValueError("release_debounce_ms must be a non-negative integer")

        self._grip_on = float(grip_on)
        self._grip_off = float(grip_off)
        self._release_debounce_ns = release_debounce_ms * 1_000_000
        self._immediate_release_threshold = min(self._grip_off, 0.05)
        self._below_off_since_ns: int | None = None
        self._last_timestamp_ns: int | None = None
        self._grip_active = False
        self._a = False
        self._b = False
        self._axis_click = False

    def reset(self, snapshot: XrSnapshot) -> None:
        self._last_timestamp_ns = snapshot.source_timestamp_ns
        self._grip_active = snapshot.grip >= self._grip_on
        self._below_off_since_ns = None
        self._a = snapshot.a
        self._b = snapshot.b
        self._axis_click = snapshot.right_axis_click

    def update(self, snapshot: XrSnapshot) -> InputEvents:
        if self._last_timestamp_ns is None:
            self.reset(snapshot)
            return InputEvents()
        if snapshot.source_timestamp_ns <= self._last_timestamp_ns:
            return InputEvents()

        grip_rising = not self._grip_active and snapshot.grip >= self._grip_on
        grip_falling = False
        if self._grip_active and snapshot.grip <= self._grip_off:
            if (
                snapshot.grip <= self._immediate_release_threshold
                or self._release_debounce_ns == 0
            ):
                grip_falling = True
            elif self._below_off_since_ns is None:
                self._below_off_since_ns = snapshot.host_received_monotonic_ns
            elif (
                snapshot.host_received_monotonic_ns - self._below_off_since_ns
                >= self._release_debounce_ns
            ):
                grip_falling = True
        else:
            self._below_off_since_ns = None
        abort = snapshot.right_axis_click and not self._axis_click
        recapture = snapshot.a and not self._a
        toggle_recording = snapshot.b and not self._b

        if grip_rising:
            self._grip_active = True
            self._below_off_since_ns = None
        elif grip_falling:
            self._grip_active = False
            self._below_off_since_ns = None
        self._last_timestamp_ns = snapshot.source_timestamp_ns
        self._a = snapshot.a
        self._b = snapshot.b
        self._axis_click = snapshot.right_axis_click

        if abort:
            return InputEvents(abort=True)
        if grip_falling:
            return InputEvents(grip_falling=True)
        if grip_rising:
            return InputEvents(grip_rising=True)
        if recapture:
            return InputEvents(recapture=True)
        if toggle_recording:
            return InputEvents(toggle_recording=True)
        return InputEvents()
