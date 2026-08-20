"""TTY-only status colors without contaminating piped JSON logs."""

from __future__ import annotations

import json
import sys
from typing import TextIO


_RESET = "\x1b[0m"
_YELLOW = "\x1b[33m"
_RED = "\x1b[31m"


def colorize_status_line(line: str, *, color: bool) -> str:
    if not color:
        return line
    try:
        payload = json.loads(line)
    except (TypeError, json.JSONDecodeError):
        return line
    if not isinstance(payload, dict):
        return line
    mode = payload.get("control_mode", payload.get("mode"))
    if mode == "HOLD" or payload.get("source") == "gripper_warning":
        return f"{_YELLOW}{line}{_RESET}"
    if mode == "FAULT":
        return f"{_RED}{line}{_RESET}"
    return line


def print_status_line(line: str, *, stream: TextIO | None = None) -> None:
    output = sys.stdout if stream is None else stream
    print(colorize_status_line(line, color=output.isatty()), file=output)


__all__ = ["colorize_status_line", "print_status_line"]
