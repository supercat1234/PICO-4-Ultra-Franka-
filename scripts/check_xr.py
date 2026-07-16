#!/usr/bin/env python3
"""Read and print 100 advancing XR snapshots without issuing commands."""

from __future__ import annotations

import json
from collections.abc import Callable

from franka_xr_teleop.xr_input import XrReader, XrSdkAdapter, XrSdkProtocol


def run_check(
    *,
    sdk: XrSdkProtocol | None = None,
    frame_count: int = 100,
    output: Callable[[str], object] = print,
) -> None:
    owner = XrSdkAdapter() if sdk is None else sdk
    previous_timestamp = 0
    try:
        owner.init()
        reader = XrReader(owner)
        for frame_index in range(1, frame_count + 1):
            snapshot = reader.read()
            if snapshot.source_timestamp_ns <= previous_timestamp:
                raise RuntimeError(
                    "XR source timestamp did not advance: "
                    f"{snapshot.source_timestamp_ns} <= {previous_timestamp}"
                )
            previous_timestamp = snapshot.source_timestamp_ns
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
    finally:
        owner.close()


if __name__ == "__main__":
    run_check()
