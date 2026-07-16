from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from franka_xr_teleop.config import XrConfig
from franka_xr_teleop.xr_input import (
    XrReader,
    XrSdkAdapter,
    XrSnapshotUnavailable,
)
from tests.fakes import FakeXrSdk, frame


EXPECTED_GETTER_ORDER = [
    "get_time_stamp_ns",
    "get_right_controller_pose",
    "get_right_trigger",
    "get_right_grip",
    "get_A_button",
    "get_B_button",
    "get_right_axis_click",
    "get_time_stamp_ns",
]


def test_reader_retries_entire_group_when_timestamp_changes():
    sdk = FakeXrSdk.with_frames([frame(timestamp=10), frame(timestamp=11)])
    sdk.roll_after_getter = "get_right_grip"
    reader = XrReader(sdk=sdk, retries=3, monotonic_ns=lambda: 1_000)

    snapshot = reader.read()

    assert snapshot.source_timestamp_ns == 11
    assert sdk.call_log == EXPECTED_GETTER_ORDER * 2


def test_three_inconsistent_reads_raise_without_overwriting_last_good():
    sdk = FakeXrSdk.always_rollover()
    reader = XrReader(sdk=sdk, retries=3, monotonic_ns=lambda: 1_000)

    with pytest.raises(XrSnapshotUnavailable):
        reader.read()

    assert reader.last_good is None
    assert sdk.call_log == EXPECTED_GETTER_ORDER * 3


def test_reader_publishes_validated_immutable_tuple_snapshot():
    sdk = FakeXrSdk.with_frames(
        [
            frame(
                timestamp=42,
                pose=[0.1, -0.2, 0.3, 0.0, 0.0, 0.0, 1.0],
                trigger=0.25,
                grip=0.75,
                a=True,
                b=False,
                right_axis_click=True,
            )
        ]
    )
    reader = XrReader(sdk=sdk, retries=1, monotonic_ns=lambda: 9_000)

    snapshot = reader.read()

    assert snapshot.source_timestamp_ns == 42
    assert snapshot.host_received_monotonic_ns == 9_000
    assert snapshot.right_controller_pose == (
        0.1,
        -0.2,
        0.3,
        0.0,
        0.0,
        0.0,
        1.0,
    )
    assert isinstance(snapshot.right_controller_pose, tuple)
    assert (snapshot.trigger, snapshot.grip) == (0.25, 0.75)
    assert (snapshot.a, snapshot.b, snapshot.right_axis_click) == (True, False, True)
    with pytest.raises(FrozenInstanceError):
        snapshot.grip = 0.0  # type: ignore[misc]


def test_reader_accepts_numpy_pose_returned_by_real_sdk():
    sdk = FakeXrSdk.with_frames(
        [frame(pose=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]))]
    )
    reader = XrReader(sdk=sdk, retries=1, monotonic_ns=lambda: 1_000)

    assert reader.read().right_controller_pose == (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)


@pytest.mark.parametrize(
    "bad_frame",
    [
        frame(timestamp=0),
        frame(pose=[0, 0, 0, 0, 0, 0]),
        frame(pose=[0, 0, 0, 0, 0, 0, 2]),
        frame(pose=[0, 0, 0, 0, 0, float("nan"), 1]),
        frame(trigger=-0.01),
        frame(trigger=1.01),
        frame(grip=float("inf")),
        frame(a=1),
        frame(b=None),
        frame(right_axis_click="pressed"),
    ],
)
def test_reader_rejects_invalid_sdk_values(bad_frame):
    reader = XrReader(
        sdk=FakeXrSdk.with_frames([bad_frame]),
        retries=1,
        monotonic_ns=lambda: 1_000,
    )

    with pytest.raises(XrSnapshotUnavailable):
        reader.read()

    assert reader.last_good is None


def test_failed_read_preserves_last_good_snapshot():
    sdk = FakeXrSdk.with_frames([frame(timestamp=10)])
    reader = XrReader(sdk=sdk, retries=1, monotonic_ns=lambda: 1_000)
    first = reader.read()
    sdk._frames[0] = frame(timestamp=0)

    with pytest.raises(XrSnapshotUnavailable):
        reader.read()

    assert reader.last_good is first


def test_duplicate_source_timestamp_returns_cached_object_without_refreshing_host_time():
    host_times = iter([1_000, 999_999])
    reader = XrReader(
        sdk=FakeXrSdk.with_frames([frame(timestamp=10)]),
        retries=1,
        monotonic_ns=lambda: next(host_times),
    )

    first = reader.read()
    duplicate = reader.read()

    assert duplicate is first
    assert duplicate.host_received_monotonic_ns == 1_000


def test_older_source_timestamp_is_not_published():
    sdk = FakeXrSdk.with_frames([frame(timestamp=10)])
    reader = XrReader(sdk=sdk, retries=1, monotonic_ns=lambda: 1_000)
    first = reader.read()
    sdk._frames[0] = frame(timestamp=9)

    with pytest.raises(XrSnapshotUnavailable):
        reader.read()

    assert reader.last_good is first


def test_stale_detection_uses_configured_host_monotonic_deadline():
    now = 1_000_000_000
    reader = XrReader(
        sdk=FakeXrSdk.with_frames([frame(timestamp=99_000_000_000)]),
        config=XrConfig(snapshot_retries=1, stale_timeout_ms=100),
        monotonic_ns=lambda: now,
    )
    assert reader.is_stale()
    reader.read()
    now += 99_999_999
    assert not reader.is_stale()
    now += 1
    assert reader.is_stale()


def test_lazy_sdk_adapter_imports_only_on_first_use(monkeypatch):
    imported: list[str] = []
    fake_module = FakeXrSdk.with_frames([frame()])

    def fake_import(name: str):
        imported.append(name)
        return fake_module

    monkeypatch.setattr("importlib.import_module", fake_import)
    adapter = XrSdkAdapter()
    assert imported == []

    adapter.init()
    adapter.get_right_trigger()
    adapter.close()

    assert imported == ["xrobotoolkit_sdk"]
    assert fake_module.init_calls == 1
    assert fake_module.close_calls == 1
