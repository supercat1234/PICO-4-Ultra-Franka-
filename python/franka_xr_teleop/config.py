from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when application configuration is invalid."""


@dataclass(frozen=True, slots=True)
class ControlConfig:
    rate_hz: int = 30
    max_translation_velocity: float = 0.05
    max_rotation_velocity: float = 0.3


@dataclass(frozen=True, slots=True)
class XrConfig:
    snapshot_retries: int = 3
    stale_timeout_ms: int = 100
    grip_on: float = 0.90
    grip_off: float = 0.80

    def validate(self) -> None:
        if not 0.0 <= self.grip_off < self.grip_on <= 1.0:
            raise ConfigError("grip_off must be less than grip_on within [0, 1]")


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    lerobot_version: str = "0.6.0"


@dataclass(frozen=True, slots=True)
class AppConfig:
    control: ControlConfig = field(default_factory=ControlConfig)
    xr: XrConfig = field(default_factory=XrConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    def validate(self) -> None:
        self.xr.validate()


def _merge_defaults(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_defaults(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: Path) -> AppConfig:
    """Load a YAML configuration file over the approved application defaults."""
    with path.open(encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)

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
