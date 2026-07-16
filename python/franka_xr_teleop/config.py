from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when application configuration is invalid."""


def _require_integer(field_name: str, value: object) -> None:
    if type(value) is not int:
        raise ConfigError(f"{field_name} must be an integer")


def _require_number(field_name: str, value: object) -> None:
    if type(value) not in (int, float):
        raise ConfigError(f"{field_name} must be a number")


def _require_string(field_name: str, value: object) -> None:
    if type(value) is not str:
        raise ConfigError(f"{field_name} must be a string")


@dataclass(frozen=True, slots=True)
class ControlConfig:
    rate_hz: int = 30
    max_translation_velocity: float = 0.05
    max_rotation_velocity: float = 0.3

    def validate(self) -> None:
        _require_integer("control.rate_hz", self.rate_hz)
        _require_number(
            "control.max_translation_velocity", self.max_translation_velocity
        )
        _require_number("control.max_rotation_velocity", self.max_rotation_velocity)


@dataclass(frozen=True, slots=True)
class XrConfig:
    snapshot_retries: int = 3
    stale_timeout_ms: int = 100
    grip_on: float = 0.90
    grip_off: float = 0.80

    def validate(self) -> None:
        _require_integer("xr.snapshot_retries", self.snapshot_retries)
        _require_integer("xr.stale_timeout_ms", self.stale_timeout_ms)
        _require_number("xr.grip_on", self.grip_on)
        _require_number("xr.grip_off", self.grip_off)
        if not 0.0 <= self.grip_off < self.grip_on <= 1.0:
            raise ConfigError("grip_off must be less than grip_on within [0, 1]")


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    lerobot_version: str = "0.6.0"

    def validate(self) -> None:
        _require_string("dataset.lerobot_version", self.lerobot_version)


@dataclass(frozen=True, slots=True)
class AppConfig:
    control: ControlConfig = field(default_factory=ControlConfig)
    xr: XrConfig = field(default_factory=XrConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    def validate(self) -> None:
        self.control.validate()
        self.xr.validate()
        self.dataset.validate()


def _merge_defaults(
    defaults: dict[str, Any], overrides: dict[str, Any], prefix: str = ""
) -> dict[str, Any]:
    merged = deepcopy(defaults)
    for key, value in overrides.items():
        field_name = f"{prefix}.{key}" if prefix else str(key)
        if key not in defaults:
            raise ConfigError(f"unknown configuration key: {field_name}")
        if isinstance(defaults[key], dict):
            if not isinstance(value, dict):
                raise ConfigError(f"{field_name} must be a mapping")
            merged[key] = _merge_defaults(defaults[key], value, field_name)
        else:
            merged[key] = value
    return merged


def load_config(path: Path) -> AppConfig:
    """Load a YAML configuration file over the approved application defaults."""
    try:
        with path.open(encoding="utf-8") as stream:
            loaded = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path.name}: invalid YAML: {exc}") from exc

    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ConfigError("configuration root must be a mapping")

    values = _merge_defaults(asdict(AppConfig()), loaded)
    try:
        config = AppConfig(
            control=ControlConfig(**values["control"]),
            xr=XrConfig(**values["xr"]),
            dataset=DatasetConfig(**values["dataset"]),
        )
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"invalid configuration structure: {exc}") from exc
    config.validate()
    return config
