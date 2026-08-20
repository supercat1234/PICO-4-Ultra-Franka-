"""Shared state-machine decisions and commands."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class ControlMode(IntEnum):
    HOLD = 0
    ACTIVE = 1
    FAULT = 2


@dataclass(frozen=True, slots=True)
class ControlDecision:
    mode: ControlMode
    arm_target: np.ndarray | None
    bridge_hold: bool
    gripper_target: float | None
    reason: str | None = None
    control_axis: str = "hold"
    mapping_capture_source: str | None = None
