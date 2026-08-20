from __future__ import annotations

import sys
import json
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_xr
from scripts.diagnose_xr_stream import StreamStats
from scripts.check_franka_state import run_check as run_franka_check
from scripts.check_environment import TELEOP_PREFIX, build_report, known_paths
from scripts.check_xr import run_check as run_xr_check


def test_report_distinguishes_required_and_hardware_dependencies(monkeypatch):
    monkeypatch.setattr(sys, "prefix", str(TELEOP_PREFIX))

    report = build_report(find_spec=lambda name: None, paths=known_paths())

    assert report["python"]["inside_teleop"] is True
    assert report["xrobotoolkit_sdk"]["available"] is False
    assert report["libfranka"]["config_exists"] is True
    assert report["ready_for_dry_run"] is True
    assert report["ready_for_xr"] is False


def test_xr_ready_requires_importable_sdk(monkeypatch):
    monkeypatch.setattr(sys, "prefix", str(TELEOP_PREFIX))

    report = build_report(
        find_spec=lambda name: ModuleSpec(name, loader=None), paths=known_paths()
    )

    assert report["xrobotoolkit_sdk"]["available"] is True
    assert report["ready_for_xr"] is True


def test_non_teleop_python_is_not_ready(monkeypatch):
    monkeypatch.setattr(sys, "prefix", "/tmp/not-teleop")

    report = build_report(
        find_spec=lambda name: ModuleSpec(name, loader=None), paths=known_paths()
    )

    assert report["python"]["inside_teleop"] is False
    assert report["ready_for_dry_run"] is False
    assert report["ready_for_xr"] is False


class AdvancingXrSdk:
    def __init__(self, timestamps=range(1, 101)):
        self.timestamps = list(timestamps)
        self.index = 0
        self.timestamp_reads = 0
        self.init_calls = 0
        self.close_calls = 0

    def init(self):
        self.init_calls += 1

    def close(self):
        self.close_calls += 1

    def get_time_stamp_ns(self):
        value = self.timestamps[self.index]
        self.timestamp_reads += 1
        if self.timestamp_reads % 2 == 0:
            self.index += 1
        return value

    def get_right_controller_pose(self):
        return (0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0)

    def get_right_trigger(self):
        return 0.25

    def get_right_grip(self):
        return 0.75

    def get_A_button(self):
        return False

    def get_B_button(self):
        return True

    def get_right_axis_click(self):
        return False


def test_xr_check_reads_100_advancing_snapshots_and_closes():
    sdk = AdvancingXrSdk()
    lines = []

    run_xr_check(sdk=sdk, output=lines.append)

    assert sdk.init_calls == 1
    assert sdk.close_calls == 1
    assert sdk.index == 100
    assert len(lines) == 100
    assert '"grip": 0.75' in lines[-1]
    assert '"right_axis_click": false' in lines[-1]


def test_xr_check_skips_duplicate_source_frames():
    sdk = AdvancingXrSdk([1, 1, 2, 3])
    lines: list[str] = []

    run_xr_check(sdk=sdk, frame_count=3, output=lines.append)

    assert [json.loads(line)["source_timestamp_ns"] for line in lines] == [1, 2, 3]
    assert sdk.close_calls == 1


def test_xr_check_rejects_backward_timestamp_and_still_closes():
    sdk = AdvancingXrSdk([2, 1, 1, 1])

    with pytest.raises(RuntimeError, match="moved backwards"):
        run_xr_check(sdk=sdk, frame_count=2, output=lambda line: None)

    assert sdk.close_calls == 1


def test_xr_check_spaces_printed_snapshots():
    sdk = AdvancingXrSdk(range(1, 4))
    now = 0.0
    sleeps: list[float] = []

    def monotonic() -> float:
        return now

    def sleep(seconds: float) -> None:
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    run_xr_check(
        sdk=sdk,
        frame_count=3,
        output=lambda line: None,
        output_interval_s=0.2,
        monotonic=monotonic,
        sleep=sleep,
    )

    assert sleeps == pytest.approx([0.2, 0.2])


def test_xr_check_cli_defaults_to_30_seconds_at_5_hz(monkeypatch):
    calls: list[dict[str, object]] = []
    monkeypatch.setattr(check_xr, "run_check", lambda **kwargs: calls.append(kwargs))

    assert check_xr.main([]) == 0
    assert calls == [{"frame_count": 150, "output_interval_s": 0.2}]


def test_xr_stream_stats_distinguish_pose_updates_from_timestamp_updates():
    stats = StreamStats()
    pose_0 = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    pose_1 = (0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)

    stats.observe(host_ns=0, source_timestamp_ns=10, pose=pose_0)
    stats.observe(host_ns=10_000_000, source_timestamp_ns=10, pose=pose_1)
    stats.observe(host_ns=20_000_000, source_timestamp_ns=11, pose=pose_1)

    report = stats.report(host_ns=30_000_000)
    assert report["samples"] == 3
    assert report["source_updates"] == 2
    assert report["pose_updates"] == 2
    assert report["pose_updates_same_timestamp"] == 1
    assert report["source_age_ms"] == pytest.approx(10.0)
    assert report["max_source_gap_ms"] == pytest.approx(20.0)


def test_franka_check_calls_only_read_once_entrypoint():
    calls = []
    lines = []

    def read_once(hostname, *, realtime):
        calls.append((hostname, realtime))
        return SimpleNamespace(
            pose=np.eye(4),
            q=np.arange(7, dtype=float),
            dq=np.zeros(7),
            wrench=np.zeros(6),
            timestamp_ns=123,
            watchdog_expired=False,
            worker_error="",
        )

    run_franka_check("172.16.0.2", read_state=read_once, output=lines.append)

    assert calls == [("172.16.0.2", False)]
    assert len(lines) == 1
    assert '"timestamp_ns": 123' in lines[0]


def test_installer_rejects_non_teleop_prefix_before_clone(tmp_path):
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    fake_python = fake_bin / "python"
    fake_python.write_text("#!/bin/sh\nprintf '%s\\n' /tmp/not-teleop\n")
    fake_python.chmod(0o755)
    git_marker = tmp_path / "git-was-called"
    fake_git = fake_bin / "git"
    fake_git.write_text(f"#!/bin/sh\ntouch {git_marker}\n")
    fake_git.chmod(0o755)

    script = Path(__file__).parents[1] / "scripts" / "install_xr_sdk.sh"
    completed = __import__("subprocess").run(
        ["/usr/bin/bash", str(script)],
        env={"PATH": f"{fake_bin}:/usr/bin:/bin"},
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode != 0
    assert "requires sys.prefix exactly" in completed.stderr
    assert not git_marker.exists()


def test_installer_is_pinned_and_avoids_sample_full_setup():
    script = (
        Path(__file__).parents[1] / "scripts" / "install_xr_sdk.sh"
    ).read_text()

    assert "v1.0.2" in script
    assert "85bac4dbc1fd5cef42c74a160d9c30aa3491f122" in script
    assert "XRoboToolkit-PC-Service-Pybind" in script
    assert "setup_ubuntu.sh" not in script
    assert "conda install" not in script
    assert "setup_conda.sh" not in script
