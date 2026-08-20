from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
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
    xr_to_robot: tuple[tuple[float, float, float], ...] = (
        (0.0, 0.0, -1.0),
        (-1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
    )
    position_scale: float = 0.5
    rotation_scale: float = 0.5
    max_translation_velocity: float = 0.05
    max_rotation_velocity: float = 0.3
    max_translation_acceleration: float = 0.2
    max_rotation_acceleration: float = 1.0
    max_translation_jerk: float = 1.0
    max_rotation_jerk: float = 5.0
    activation_envelope_m: float = 0.15
    jump_translation_m: float = 0.05
    jump_rotation_rad: float = float(np.deg2rad(20.0))
    xr_translation_deadband_m: float = 0.002
    xr_rotation_deadband_rad: float = float(np.deg2rad(1.0))
    xr_filter_alpha: float = 0.25
    cartesian_filter_cutoff_hz: float = 10.0

    def __post_init__(self) -> None:
        try:
            axis_map = tuple(tuple(row) for row in self.xr_to_robot)
        except TypeError as exc:
            raise ConfigError("control.xr_to_robot must be a 3x3 matrix") from exc
        object.__setattr__(self, "xr_to_robot", axis_map)

    def validate(self) -> None:
        _require_integer("control.rate_hz", self.rate_hz)
        if self.rate_hz <= 0:
            raise ConfigError("control.rate_hz must be positive")
        numeric_fields = (
            ("position_scale", self.position_scale),
            ("rotation_scale", self.rotation_scale),
            ("max_translation_velocity", self.max_translation_velocity),
            ("max_rotation_velocity", self.max_rotation_velocity),
            ("max_translation_acceleration", self.max_translation_acceleration),
            ("max_rotation_acceleration", self.max_rotation_acceleration),
            ("max_translation_jerk", self.max_translation_jerk),
            ("max_rotation_jerk", self.max_rotation_jerk),
            ("activation_envelope_m", self.activation_envelope_m),
            ("jump_translation_m", self.jump_translation_m),
            ("jump_rotation_rad", self.jump_rotation_rad),
            ("xr_translation_deadband_m", self.xr_translation_deadband_m),
            ("xr_rotation_deadband_rad", self.xr_rotation_deadband_rad),
            ("cartesian_filter_cutoff_hz", self.cartesian_filter_cutoff_hz),
        )
        for name, value in numeric_fields:
            field_name = f"control.{name}"
            _require_number(field_name, value)
            if not np.isfinite(value) or value <= 0:
                raise ConfigError(f"{field_name} must be a finite positive number")

        if self.cartesian_filter_cutoff_hz > 1000.0:
            raise ConfigError(
                "control.cartesian_filter_cutoff_hz must not exceed 1000 Hz"
            )

        _require_number("control.xr_filter_alpha", self.xr_filter_alpha)
        if not np.isfinite(self.xr_filter_alpha) or not 0.0 < self.xr_filter_alpha <= 1.0:
            raise ConfigError("control.xr_filter_alpha must be within (0, 1]")

        try:
            axis_map = np.asarray(self.xr_to_robot, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ConfigError(
                "control.xr_to_robot must contain numeric values"
            ) from exc
        if axis_map.shape != (3, 3) or not np.all(np.isfinite(axis_map)):
            raise ConfigError("control.xr_to_robot must be a finite 3x3 matrix")
        if not np.allclose(axis_map.T @ axis_map, np.eye(3), atol=1e-7) or not np.isclose(
            np.linalg.det(axis_map), 1.0, atol=1e-7
        ):
            raise ConfigError("control.xr_to_robot must be a proper rotation matrix")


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
class GripperConfig:
    force_n: float = 10.0
    speed_m_s: float = 0.05
    epsilon_inner_m: float = 0.005
    epsilon_outer_m: float = 0.005

    def validate(self) -> None:
        for name, value in (
            ("force_n", self.force_n),
            ("speed_m_s", self.speed_m_s),
            ("epsilon_inner_m", self.epsilon_inner_m),
            ("epsilon_outer_m", self.epsilon_outer_m),
        ):
            field_name = f"gripper.{name}"
            _require_number(field_name, value)
            if not np.isfinite(value) or value <= 0:
                raise ConfigError(f"{field_name} must be a finite positive number")


@dataclass(frozen=True, slots=True)
class DatasetConfig:
    lerobot_version: str = "0.6.0"

    def validate(self) -> None:
        _require_string("dataset.lerobot_version", self.lerobot_version)


@dataclass(frozen=True, slots=True)
class AppConfig:
    control: ControlConfig = field(default_factory=ControlConfig)
    xr: XrConfig = field(default_factory=XrConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)

    def validate(self) -> None:
        self.control.validate()
        self.xr.validate()
        self.gripper.validate()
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
            gripper=GripperConfig(**values["gripper"]),
            dataset=DatasetConfig(**values["dataset"]),
        )
    except (KeyError, TypeError) as exc:
        raise ConfigError(f"invalid configuration structure: {exc}") from exc
    config.validate()
    return config
