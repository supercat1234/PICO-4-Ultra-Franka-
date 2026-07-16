#!/usr/bin/env python3
"""Read and print one Franka state without starting control or gripper commands."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from typing import Any

from franka_xr_teleop.franka_bridge import read_robot_state_once


def run_check(
    robot_ip: str,
    *,
    read_state: Callable[..., Any] = read_robot_state_once,
    output: Callable[[str], object] = print,
) -> None:
    state = read_state(robot_ip, realtime=False)
    output(
        json.dumps(
            {
                "pose": state.pose.tolist(),
                "q": state.q.tolist(),
                "dq": state.dq.tolist(),
                "wrench": state.wrench.tolist(),
                "timestamp_ns": state.timestamp_ns,
                "watchdog_expired": state.watchdog_expired,
                "worker_error": state.worker_error,
            },
            sort_keys=True,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-ip", required=True, help="Franka controller hostname")
    args = parser.parse_args()
    run_check(args.robot_ip)


if __name__ == "__main__":
    main()
