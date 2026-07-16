from pathlib import Path

import pytest

from franka_xr_teleop.config import ConfigError, load_config


def test_default_config_has_approved_limits():
    cfg = load_config(Path("config/default.yaml"))
    assert cfg.control.rate_hz == 30
    assert cfg.control.max_translation_velocity == pytest.approx(0.05)
    assert cfg.control.max_rotation_velocity == pytest.approx(0.3)
    assert cfg.xr.grip_on == pytest.approx(0.90)
    assert cfg.xr.grip_off == pytest.approx(0.80)
    assert cfg.dataset.lerobot_version == "0.6.0"


def test_first_motion_config_has_conservative_limits():
    cfg = load_config(Path("config/first-motion.yaml"))
    assert cfg.control.position_scale == pytest.approx(0.2)
    assert cfg.control.rotation_scale == pytest.approx(0.05)
    assert cfg.control.max_translation_velocity == pytest.approx(0.02)
    assert cfg.control.max_rotation_velocity == pytest.approx(0.05)
    assert cfg.control.activation_envelope_m == pytest.approx(0.05)


def test_invalid_hysteresis_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("xr:\n  grip_on: 0.7\n  grip_off: 0.8\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="grip_off must be less than grip_on"):
        load_config(path)


@pytest.mark.parametrize(
    ("yaml_text", "field"),
    [
        ('control:\n  rate_hz: "30"\n', "control.rate_hz"),
        ("xr:\n  grip_on: null\n", "xr.grip_on"),
        ("control:\n  max_translation_velocity: true\n", "control.max_translation_velocity"),
    ],
)
def test_numeric_fields_reject_wrong_runtime_types(
    tmp_path: Path, yaml_text: str, field: str
):
    path = tmp_path / "bad-type.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ConfigError, match=field):
        load_config(path)


def test_malformed_yaml_is_reported_as_config_error(tmp_path: Path):
    path = tmp_path / "malformed.yaml"
    path.write_text("xr: [\n", encoding="utf-8")
    with pytest.raises(ConfigError, match=r"malformed\.yaml: invalid YAML"):
        load_config(path)


@pytest.mark.parametrize(
    ("yaml_text", "unknown_key"),
    [
        ("contorl:\n  rate_hz: 60\n", "contorl"),
        ("control:\n  max_transltion_velocity: 0.1\n", "control.max_transltion_velocity"),
    ],
)
def test_unknown_configuration_keys_are_rejected(
    tmp_path: Path, yaml_text: str, unknown_key: str
):
    path = tmp_path / "unknown.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ConfigError, match=unknown_key):
        load_config(path)


def test_valid_partial_override_retains_recursive_defaults(tmp_path: Path):
    path = tmp_path / "partial.yaml"
    path.write_text("control:\n  rate_hz: 60\n", encoding="utf-8")

    cfg = load_config(path)

    assert cfg.control.rate_hz == 60
    assert cfg.control.max_translation_velocity == pytest.approx(0.05)
    assert cfg.xr.stale_timeout_ms == 100
