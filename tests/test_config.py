from pathlib import Path

import pytest

from franka_xr_teleop.config import ConfigError, load_config


def test_default_config_has_valid_operator_tuned_limits():
    cfg = load_config(Path("config/default.yaml"))
    assert cfg.control.rate_hz == 30
    assert cfg.control.max_translation_velocity > 0.0
    assert cfg.control.max_rotation_velocity > 0.0
    assert cfg.control.xr_translation_deadband_m == pytest.approx(0.002)
    assert cfg.control.xr_rotation_deadband_rad == pytest.approx(
        0.017453292519943295
    )
    assert 0.0 < cfg.control.xr_filter_alpha <= 1.0
    assert cfg.control.trajectory_natural_frequency == pytest.approx(2.0)
    assert cfg.control.cartesian_filter_cutoff_hz == pytest.approx(10.0)
    assert cfg.xr.grip_on == pytest.approx(0.90)
    assert cfg.xr.grip_off == pytest.approx(0.80)
    assert cfg.gripper.force_n == pytest.approx(10.0)
    assert cfg.gripper.speed_m_s == pytest.approx(0.05)


def test_first_motion_config_has_valid_operator_tuned_limits():
    cfg = load_config(Path("config/first-motion.yaml"))
    assert cfg.control.position_scale > 0.0
    assert cfg.control.rotation_scale > 0.0
    assert cfg.control.max_translation_velocity > 0.0
    assert cfg.control.max_rotation_velocity > 0.0
    assert cfg.control.activation_envelope_m > 0.0
    assert 0.0 < cfg.control.xr_filter_alpha <= 1.0
    assert cfg.control.trajectory_natural_frequency == pytest.approx(2.0)
    assert cfg.control.cartesian_filter_cutoff_hz == pytest.approx(10.0)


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
        ("control:\n  xr_filter_alpha: true\n", "control.xr_filter_alpha"),
        (
            "control:\n  trajectory_natural_frequency: true\n",
            "control.trajectory_natural_frequency",
        ),
        (
            "control:\n  cartesian_filter_cutoff_hz: true\n",
            "control.cartesian_filter_cutoff_hz",
        ),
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
    assert cfg.gripper.force_n == pytest.approx(10.0)


def test_gripper_force_can_be_overridden(tmp_path: Path):
    path = tmp_path / "gripper.yaml"
    path.write_text("gripper:\n  force_n: 25.0\n", encoding="utf-8")

    cfg = load_config(path)

    assert cfg.gripper.force_n == pytest.approx(25.0)


@pytest.mark.parametrize("force", [0.0, -1.0, float("nan")])
def test_gripper_force_must_be_finite_and_positive(tmp_path: Path, force: float):
    path = tmp_path / "bad-gripper-force.yaml"
    path.write_text(f"gripper:\n  force_n: {force}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="gripper.force_n"):
        load_config(path)


@pytest.mark.parametrize("alpha", [0.0, -0.1, 1.1])
def test_xr_filter_alpha_must_be_within_open_closed_unit_interval(
    tmp_path: Path, alpha: float
):
    path = tmp_path / "bad-alpha.yaml"
    path.write_text(
        f"control:\n  xr_filter_alpha: {alpha}\n", encoding="utf-8"
    )

    with pytest.raises(ConfigError, match="control.xr_filter_alpha"):
        load_config(path)


@pytest.mark.parametrize("cutoff", [0.0, -1.0, 1000.1])
def test_cartesian_filter_cutoff_must_be_within_libfranka_range(
    tmp_path: Path, cutoff: float
):
    path = tmp_path / "bad-cutoff.yaml"
    path.write_text(
        f"control:\n  cartesian_filter_cutoff_hz: {cutoff}\n", encoding="utf-8"
    )

    with pytest.raises(ConfigError, match="control.cartesian_filter_cutoff_hz"):
        load_config(path)


@pytest.mark.parametrize("frequency", [0.0, -1.0, float("nan")])
def test_trajectory_natural_frequency_must_be_finite_and_positive(
    tmp_path: Path, frequency: float
):
    path = tmp_path / "bad-natural-frequency.yaml"
    path.write_text(
        f"control:\n  trajectory_natural_frequency: {frequency}\n",
        encoding="utf-8",
    )

    with pytest.raises(
        ConfigError, match="control.trajectory_natural_frequency"
    ):
        load_config(path)
