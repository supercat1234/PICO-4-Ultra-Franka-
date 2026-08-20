from __future__ import annotations

import pytest

from franka_xr_teleop.input_events import InputEventDetector
from franka_xr_teleop.xr_input import XrSnapshot


def snapshot(
    ts: int = 1,
    *,
    grip: float = 0.0,
    trigger: float = 0.0,
    a: bool = False,
    b: bool = False,
    right_axis_click: bool = False,
) -> XrSnapshot:
    return XrSnapshot(
        source_timestamp_ns=ts,
        host_received_monotonic_ns=ts * 100,
        right_controller_pose=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        trigger=trigger,
        grip=grip,
        a=a,
        b=b,
        right_axis_click=right_axis_click,
    )


def test_grip_hysteresis_and_abort_priority():
    detector = InputEventDetector(
        grip_on=0.90, grip_off=0.80, release_debounce_ms=0
    )
    detector.reset(snapshot(grip=0.0))
    assert detector.update(snapshot(ts=2, grip=0.90)).grip_rising
    assert not detector.update(snapshot(ts=3, grip=0.85)).grip_falling
    assert detector.update(snapshot(ts=4, grip=0.80)).grip_falling
    events = detector.update(snapshot(ts=5, b=True, right_axis_click=True))
    assert events.abort
    assert not events.toggle_recording


def test_button_actions_are_rising_edges_and_require_release_before_retrigger():
    detector = InputEventDetector()
    detector.reset(snapshot())

    assert detector.update(snapshot(ts=2, a=True)).recapture
    assert not detector.update(snapshot(ts=3, a=True)).recapture
    assert not detector.update(snapshot(ts=4, a=False)).recapture
    assert detector.update(snapshot(ts=5, a=True)).recapture


@pytest.mark.parametrize(
    ("previous_grip", "current", "expected"),
    [
        (0.95, snapshot(ts=2, grip=0.0, b=True), "grip_falling"),
        (0.0, snapshot(ts=2, grip=0.95, a=True), "grip_rising"),
        (0.0, snapshot(ts=2, a=True, b=True), "recapture"),
    ],
)
def test_only_highest_priority_simultaneous_event_is_emitted(
    previous_grip, current, expected
):
    detector = InputEventDetector()
    detector.reset(snapshot(grip=previous_grip))

    events = detector.update(current)

    assert getattr(events, expected)
    assert sum(
        (
            events.abort,
            events.grip_falling,
            events.grip_rising,
            events.recapture,
            events.toggle_recording,
        )
    ) == 1


def test_duplicate_source_timestamp_does_not_create_edges_or_advance_state():
    detector = InputEventDetector()
    detector.reset(snapshot(ts=1, b=False))

    duplicate = detector.update(snapshot(ts=1, b=True))
    next_events = detector.update(snapshot(ts=2, b=True))

    assert not any(
        (
            duplicate.abort,
            duplicate.grip_falling,
            duplicate.grip_rising,
            duplicate.recapture,
            duplicate.toggle_recording,
        )
    )
    assert next_events.toggle_recording


def test_first_update_establishes_baseline_without_synthetic_edges():
    detector = InputEventDetector()

    events = detector.update(snapshot(ts=5, grip=1.0, a=True, b=True))

    assert not any(
        (
            events.abort,
            events.grip_falling,
            events.grip_rising,
            events.recapture,
            events.toggle_recording,
        )
    )


def test_reset_uses_hysteresis_to_establish_grip_latch():
    detector = InputEventDetector(
        grip_on=0.9, grip_off=0.8, release_debounce_ms=0
    )
    detector.reset(snapshot(grip=0.85))

    assert not detector.update(snapshot(ts=2, grip=0.81)).grip_falling
    assert detector.update(snapshot(ts=3, grip=0.90)).grip_rising


@pytest.mark.parametrize(
    ("grip_on", "grip_off"),
    [(0.8, 0.8), (0.7, 0.8), (1.01, 0.8), (0.9, -0.01)],
)
def test_invalid_hysteresis_thresholds_are_rejected(grip_on, grip_off):
    with pytest.raises(ValueError):
        InputEventDetector(grip_on=grip_on, grip_off=grip_off)


def test_short_partial_grip_dropout_does_not_interrupt_active_clutch():
    detector = InputEventDetector(
        grip_on=0.9, grip_off=0.8, release_debounce_ms=100
    )
    detector.reset(snapshot(ts=1, grip=1.0))

    first_low = snapshot(ts=2, grip=0.5)
    first_low = XrSnapshot(
        source_timestamp_ns=first_low.source_timestamp_ns,
        host_received_monotonic_ns=100_000_000,
        right_controller_pose=first_low.right_controller_pose,
        trigger=first_low.trigger,
        grip=first_low.grip,
        a=first_low.a,
        b=first_low.b,
        right_axis_click=first_low.right_axis_click,
    )
    recovered = snapshot(ts=3, grip=1.0)
    recovered = XrSnapshot(
        source_timestamp_ns=recovered.source_timestamp_ns,
        host_received_monotonic_ns=150_000_000,
        right_controller_pose=recovered.right_controller_pose,
        trigger=recovered.trigger,
        grip=recovered.grip,
        a=recovered.a,
        b=recovered.b,
        right_axis_click=recovered.right_axis_click,
    )

    assert not detector.update(first_low).grip_falling
    assert not detector.update(recovered).grip_falling


def test_sustained_partial_release_and_zero_release_are_detected():
    detector = InputEventDetector(
        grip_on=0.9, grip_off=0.8, release_debounce_ms=100
    )
    detector.reset(snapshot(ts=1, grip=1.0))

    def at(ts: int, grip: float, host_ns: int) -> XrSnapshot:
        value = snapshot(ts=ts, grip=grip)
        return XrSnapshot(
            source_timestamp_ns=value.source_timestamp_ns,
            host_received_monotonic_ns=host_ns,
            right_controller_pose=value.right_controller_pose,
            trigger=value.trigger,
            grip=value.grip,
            a=value.a,
            b=value.b,
            right_axis_click=value.right_axis_click,
        )

    assert not detector.update(at(2, 0.5, 100_000_000)).grip_falling
    assert not detector.update(at(3, 0.5, 150_000_000)).grip_falling
    assert detector.update(at(4, 0.5, 200_000_000)).grip_falling

    detector.reset(at(5, 1.0, 250_000_000))
    assert detector.update(at(6, 0.0, 251_000_000)).grip_falling


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_invalid_release_debounce_is_rejected(value):
    with pytest.raises(ValueError, match="release_debounce_ms"):
        InputEventDetector(release_debounce_ms=value)
