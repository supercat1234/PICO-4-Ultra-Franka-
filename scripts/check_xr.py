#!/usr/bin/env python3
"""Read and print 100 advancing XR snapshots without issuing commands."""

from __future__ import annotations

import json
import time
from collections.abc import Callable

from franka_xr_teleop.xr_input import (
    XrReader,
    XrSdkAdapter,
    XrSdkProtocol,
    XrSnapshotUnavailable,
)


def run_check(
    *,
    sdk: XrSdkProtocol | None = None,
    frame_count: int = 100,
    output: Callable[[str], object] = print,
    timeout_s: float = 5.0,
    poll_interval_s: float = 0.01,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    owner = XrSdkAdapter() if sdk is None else sdk
    previous_timestamp: int | None = None
    try:
        owner.init()
        reader = XrReader(owner)
        deadline = monotonic() + timeout_s
        frame_index = 0
        while frame_index < frame_count:
            try:
                snapshot = reader.read()
            except XrSnapshotUnavailable as exc:
                cause = exc.__cause__
                if cause is not None and str(cause) == (
                    "XR source timestamp moved backwards"
                ):
                    raise RuntimeError(str(cause)) from exc
                snapshot = None

            now = monotonic()
            if snapshot is not None and previous_timestamp is not None:
                if snapshot.source_timestamp_ns < previous_timestamp:
                    raise RuntimeError("XR source timestamp moved backwards")
                if snapshot.source_timestamp_ns == previous_timestamp:
                    snapshot = None

            if snapshot is None:
                if now >= deadline:
                    raise RuntimeError(
                        f"no new valid XR frame received within {timeout_s:.1f} seconds"
                    )
                sleep(min(poll_interval_s, deadline - now))
                continue

            previous_timestamp = snapshot.source_timestamp_ns
            frame_index += 1
            output(
                json.dumps(
                    {
                        "frame": frame_index,
                        "source_timestamp_ns": snapshot.source_timestamp_ns,
                        "pose": list(snapshot.right_controller_pose),
                        "grip": snapshot.grip,
                        "trigger": snapshot.trigger,
                        "A": snapshot.a,
                        "B": snapshot.b,
                        "right_axis_click": snapshot.right_axis_click,
                    },
                    sort_keys=True,
                )
            )
            deadline = monotonic() + timeout_s
    finally:
        owner.close()


if __name__ == "__main__":
    run_check()
