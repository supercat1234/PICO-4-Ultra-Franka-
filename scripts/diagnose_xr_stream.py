#!/usr/bin/env python3
"""Measure XR source updates independently from controller pose updates."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from typing import Sequence

from franka_xr_teleop.xr_input import XrSdkAdapter


@dataclass(slots=True)
class StreamStats:
    samples: int = 0
    source_updates: int = 0
    pose_updates: int = 0
    pose_updates_same_timestamp: int = 0
    last_source_timestamp_ns: int | None = None
    last_source_update_host_ns: int | None = None
    last_pose: tuple[float, ...] | None = None
    max_source_gap_ns: int = 0

    def observe(
        self,
        *,
        host_ns: int,
        source_timestamp_ns: int,
        pose: Sequence[float],
    ) -> None:
        current_pose = tuple(float(value) for value in pose)
        source_changed = source_timestamp_ns != self.last_source_timestamp_ns
        pose_changed = current_pose != self.last_pose

        self.samples += 1
        if source_changed:
            self.source_updates += 1
            if self.last_source_update_host_ns is not None:
                gap_ns = host_ns - self.last_source_update_host_ns
                self.max_source_gap_ns = max(self.max_source_gap_ns, gap_ns)
            self.last_source_update_host_ns = host_ns
            self.last_source_timestamp_ns = source_timestamp_ns
        if pose_changed:
            self.pose_updates += 1
            if not source_changed and self.last_pose is not None:
                self.pose_updates_same_timestamp += 1
            self.last_pose = current_pose

    def report(self, *, host_ns: int) -> dict[str, int | float | None]:
        source_age_ms = None
        if self.last_source_update_host_ns is not None:
            source_age_ms = (host_ns - self.last_source_update_host_ns) / 1_000_000.0
        return {
            "samples": self.samples,
            "source_updates": self.source_updates,
            "pose_updates": self.pose_updates,
            "pose_updates_same_timestamp": self.pose_updates_same_timestamp,
            "source_age_ms": source_age_ms,
            "max_source_gap_ms": self.max_source_gap_ns / 1_000_000.0,
        }


def run_diagnosis(
    *,
    duration_s: float = 60.0,
    poll_rate_hz: float = 100.0,
    report_interval_s: float = 1.0,
) -> None:
    sdk = XrSdkAdapter()
    stats = StreamStats()
    poll_period_s = 1.0 / poll_rate_hz
    sdk.init()
    try:
        start = time.monotonic()
        deadline = start + duration_s
        next_report = start + report_interval_s
        while True:
            loop_start = time.monotonic()
            if loop_start >= deadline:
                break

            first_timestamp = int(sdk.get_time_stamp_ns())
            pose = sdk.get_right_controller_pose()
            second_timestamp = int(sdk.get_time_stamp_ns())
            if first_timestamp > 0 and first_timestamp == second_timestamp:
                stats.observe(
                    host_ns=time.monotonic_ns(),
                    source_timestamp_ns=first_timestamp,
                    pose=pose,
                )

            now = time.monotonic()
            if now >= next_report:
                report = stats.report(host_ns=time.monotonic_ns())
                report["elapsed_s"] = now - start
                print(json.dumps(report, sort_keys=True), flush=True)
                next_report = now + report_interval_s

            sleep_s = poll_period_s - (time.monotonic() - loop_start)
            if sleep_s > 0.0:
                time.sleep(sleep_s)

        report = stats.report(host_ns=time.monotonic_ns())
        report["elapsed_s"] = time.monotonic() - start
        report["event"] = "summary"
        print(json.dumps(report, sort_keys=True), flush=True)
    finally:
        sdk.close()


def _positive_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duration-s", type=_positive_float, default=60.0)
    parser.add_argument("--poll-rate-hz", type=_positive_float, default=100.0)
    parser.add_argument("--report-interval-s", type=_positive_float, default=1.0)
    args = parser.parse_args(argv)
    run_diagnosis(
        duration_s=args.duration_s,
        poll_rate_hz=args.poll_rate_hz,
        report_interval_s=args.report_interval_s,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
