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


def test_invalid_hysteresis_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text("xr:\n  grip_on: 0.7\n  grip_off: 0.8\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="grip_off must be less than grip_on"):
        load_config(path)
