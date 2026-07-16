#!/usr/bin/env python3
"""Print the isolated teleoperation environment status as JSON."""

from __future__ import annotations

import importlib.util
import json
import sys
from collections.abc import Callable
from importlib.machinery import ModuleSpec
from pathlib import Path
from typing import Any

TELEOP_PREFIX = Path("/home/k324/miniconda3/envs/teleop")
LIBFRANKA_CONFIG = Path(
    "/home/k324/franka_my_code/libfranka-0.21.2/build/FrankaConfig.cmake"
)


def known_paths() -> dict[str, Path]:
    return {
        "teleop_prefix": TELEOP_PREFIX,
        "libfranka_config": LIBFRANKA_CONFIG,
    }


def build_report(
    *,
    find_spec: Callable[[str], ModuleSpec | None] = importlib.util.find_spec,
    paths: dict[str, Path] | None = None,
) -> dict[str, Any]:
    selected_paths = known_paths() if paths is None else paths
    teleop_prefix = selected_paths["teleop_prefix"]
    libfranka_config = selected_paths["libfranka_config"]
    sdk_spec = find_spec("xrobotoolkit_sdk")
    inside_teleop = Path(sys.prefix) == teleop_prefix
    config_exists = libfranka_config.is_file()

    return {
        "python": {
            "executable": sys.executable,
            "prefix": sys.prefix,
            "required_prefix": str(teleop_prefix),
            "inside_teleop": inside_teleop,
        },
        "libfranka": {
            "config": str(libfranka_config),
            "config_exists": config_exists,
        },
        "xrobotoolkit_sdk": {
            "available": sdk_spec is not None,
            "origin": None if sdk_spec is None else sdk_spec.origin,
        },
        "ready_for_dry_run": inside_teleop and config_exists,
        "ready_for_xr": inside_teleop and config_exists and sdk_spec is not None,
    }


def main() -> None:
    print(json.dumps(build_report(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
