from __future__ import annotations

import json

from franka_xr_teleop.terminal import colorize_status_line


def test_hold_status_is_yellow_when_color_is_enabled():
    line = json.dumps({"mode": "HOLD", "message": "XR stale"})

    colored = colorize_status_line(line, color=True)

    assert colored == f"\x1b[33m{line}\x1b[0m"


def test_fault_status_is_red_when_color_is_enabled():
    line = json.dumps({"control_mode": "FAULT", "message": "robot error"})

    colored = colorize_status_line(line, color=True)

    assert colored == f"\x1b[31m{line}\x1b[0m"


def test_gripper_warning_is_yellow_without_forcing_hold():
    line = json.dumps(
        {
            "source": "gripper_warning",
            "mode": "ACTIVE",
            "message": "gripper lost the grasped object",
        }
    )

    colored = colorize_status_line(line, color=True)

    assert colored == f"\x1b[33m{line}\x1b[0m"


def test_status_color_does_not_change_json_when_disabled():
    line = json.dumps({"mode": "HOLD", "message": "XR stale"})

    assert colorize_status_line(line, color=False) == line
