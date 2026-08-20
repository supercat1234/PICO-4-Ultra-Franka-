#!/usr/bin/env python3
"""Read and print advancing XR snapshots without issuing commands."""

from __future__ import annotations

import argparse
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
    output_interval_s: float = 0.0,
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
            if frame_index < frame_count and output_interval_s > 0.0:
                sleep(output_interval_s)
    finally:
        owner.close()


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=_positive_float, default=30.0)
    parser.add_argument("--print-rate-hz", type=_positive_float, default=5.0)
    args = parser.parse_args(argv)
    run_check(
        frame_count=max(1, round(args.duration_s * args.print_rate_hz)),
        output_interval_s=1.0 / args.print_rate_hz,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
