# PICO 4 Ultra → Franka Teleoperation and LeRobot Recording Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a safe first-phase PICO 4 Ultra right-controller teleoperator for one Franka arm and Franka Hand, with synchronized 30 Hz LeRobotDataset v3.0 state/action recording and no camera dependency.

**Architecture:** A Python supervisor owns XR input, button/state logic, Cartesian pose mapping, gripper coordination, and asynchronous dataset recording. A pybind11 C++ extension owns the libfranka CartesianPose external control loop on a dedicated worker thread using JointImpedance and exposes only non-blocking target/state methods to Python. Hardware-independent interfaces and fakes make the complete orchestration testable without a PICO or robot.

**Tech Stack:** Python 3.13 in `/home/k324/miniconda3/envs/teleop`, NumPy, SciPy, PyYAML, pytest, LeRobot 0.6.0 Dataset v3, C++17, CMake, pybind11, libfranka 0.21.2, XRoboToolkit PC-Service-Pybind v1.0.2.

## Global Constraints

- Repository root is `/home/k324/franka_my_code/franka_xr_teleop`; do not edit the sibling XRoboToolkit or libfranka source repositories.
- Install Python packages only into `/home/k324/miniconda3/envs/teleop`; never modify base, `franka`, system Python, or user site-packages.
- Run Python commands with `PYTHONNOUSERSITE=1` and with the inherited ROS Python 3.12 `PYTHONPATH` removed.
- Pin the recorder dependency to `lerobot[dataset]==0.6.0` and the XR binding source to tag `v1.0.2`.
- Link only against `/home/k324/franka_my_code/libfranka-0.21.2/build/FrankaConfig.cmake`; do not modify or reinstall libfranka.
- The arm loop is CartesianPose external control with `research_interface::robot::Move::ControllerMode::kJointImpedance`; do not introduce a custom torque controller or automatic error recovery.
- Dataset rate is 30 Hz; phase one contains no D435 image feature.
- Default limits: position scale `0.5`, rotation scale `0.5`, translation velocity `0.05 m/s`, rotation velocity `0.3 rad/s`, translation acceleration `0.2 m/s²`, rotation acceleration `1.0 rad/s²`, translation jerk `1.0 m/s³`, rotation jerk `5.0 rad/s³`, activation envelope ±`0.15 m`, XR stale and bridge watchdog `100 ms`.
- Grip hysteresis is on at `0.90` and off at `0.80`; Trigger closes above `0.65`, opens below `0.35`.
- Never start a real motion from an automated test. Hardware commands require an explicit CLI mode plus an interactive acknowledgement while the Franka physical stop is in reach.

---

### Task 1: Isolated package scaffold and validated configuration

**Files:**
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `scripts/run_in_teleop_env.sh`
- Create: `config/default.yaml`
- Create: `python/franka_xr_teleop/__init__.py`
- Create: `python/franka_xr_teleop/config.py`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: `/home/k324/miniconda3/envs/teleop/bin/python` and the approved YAML defaults.
- Produces: `AppConfig`, `load_config(path: Path) -> AppConfig`, and the environment-isolated command wrapper used by every later task.

- [ ] **Step 1: Write the failing configuration tests**

```python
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
```

- [ ] **Step 2: Run the tests and verify the import fails**

Run:

```bash
PYTHONNOUSERSITE=1 PYTHONPATH=python /home/k324/miniconda3/envs/teleop/bin/python -m pytest tests/test_config.py -v
```

Expected: FAIL because `franka_xr_teleop.config` does not exist.

- [ ] **Step 3: Add the package metadata, environment wrapper, YAML, and typed loader**

`scripts/run_in_teleop_env.sh` must isolate Python while retaining this package:

```bash
#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONNOUSERSITE=1
export PYTHONPATH="${ROOT}/python"
exec /home/k324/miniconda3/envs/teleop/bin/python "$@"
```

`config.py` must use frozen dataclasses, `yaml.safe_load`, recursive default merging, and these validation rules:

```python
@dataclass(frozen=True, slots=True)
class XrConfig:
    snapshot_retries: int = 3
    stale_timeout_ms: int = 100
    grip_on: float = 0.90
    grip_off: float = 0.80

    def validate(self) -> None:
        if not 0.0 <= self.grip_off < self.grip_on <= 1.0:
            raise ConfigError("grip_off must be less than grip_on within [0, 1]")
```

`pyproject.toml` must define Python `>=3.12`, runtime dependencies `numpy`, `scipy`, `PyYAML`, optional `record = ["lerobot[dataset]==0.6.0"]`, and dev dependencies `pytest`, `ruff`, `pybind11`, `scikit-build-core`.

- [ ] **Step 4: Install only the small development dependencies into `teleop`**

Run with network approval:

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/k324/miniconda3/envs/teleop/bin/python -m pip install "numpy>=2,<3" "scipy>=1.14,<2" "PyYAML>=6,<7" "pytest>=8,<9" "ruff>=0.12,<1" "pybind11>=2.13,<4" "scikit-build-core>=0.10,<1"
```

Expected: packages install under `/home/k324/miniconda3/envs/teleop/lib/python3.13/site-packages` only.

- [ ] **Step 5: Run configuration tests and environment isolation checks**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_config.py -v
scripts/run_in_teleop_env.sh -c "import sys; assert '/opt/ros/jazzy/lib/python3.12/site-packages' not in sys.path"
```

Expected: tests PASS and the assertion exits 0.

- [ ] **Step 6: Commit**

```bash
git add .gitignore pyproject.toml scripts/run_in_teleop_env.sh config/default.yaml python/franka_xr_teleop tests/test_config.py
git commit -m "build: scaffold isolated teleop package"
```

---

### Task 2: Pose conversion, relative mapping, and safety limits

**Files:**
- Create: `python/franka_xr_teleop/geometry.py`
- Create: `python/franka_xr_teleop/safety.py`
- Create: `tests/test_geometry.py`
- Create: `tests/test_safety.py`
- Modify: `config/default.yaml`
- Modify: `python/franka_xr_teleop/config.py`

**Interfaces:**
- Consumes: `ControlConfig` and XR pose order `[x, y, z, qx, qy, qz, qw]`.
- Produces: `pose7_to_matrix`, `matrix_to_pose7`, `matrix_to_action6`, `RelativePoseMapper.capture`, `RelativePoseMapper.target`, and `SafetyLimiter.limit`.

- [ ] **Step 1: Write failing geometry and limit tests**

```python
import numpy as np
import pytest

from franka_xr_teleop.geometry import RelativePoseMapper, pose7_to_matrix
from franka_xr_teleop.safety import SafetyLimiter


def test_relative_translation_uses_approved_axis_map():
    mapper = RelativePoseMapper(
        xr_to_robot=np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], dtype=float),
        position_scale=0.5,
        rotation_scale=0.5,
    )
    robot_ref = np.eye(4)
    xr_ref = pose7_to_matrix([0, 0, 0, 0, 0, 0, 1])
    mapper.capture(xr_ref, robot_ref)
    xr_now = pose7_to_matrix([0.10, 0, 0, 0, 0, 0, 1])
    target = mapper.target(xr_now)
    np.testing.assert_allclose(target[:3, 3], [0, -0.05, 0], atol=1e-9)


def test_limiter_rejects_jump_and_clamps_velocity():
    limiter = SafetyLimiter(max_translation_velocity=0.05, max_rotation_velocity=0.3,
                            activation_envelope_m=0.15, jump_translation_m=0.05,
                            jump_rotation_rad=np.deg2rad(20))
    reference = np.eye(4)
    previous = np.eye(4)
    requested = np.eye(4)
    requested[0, 3] = 0.04
    limited = limiter.limit(reference, previous, requested, dt_s=0.1)
    assert limited[0, 3] == pytest.approx(0.005)
```

- [ ] **Step 2: Run tests and verify failure**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_geometry.py tests/test_safety.py -v`

Expected: FAIL because the modules are absent.

- [ ] **Step 3: Implement explicit pose semantics and safety ordering**

The mapper must compute:

```python
delta_p_robot = position_scale * xr_to_robot @ (p_now - p_ref)
delta_r_xr = r_now @ r_ref.T
delta_r_robot = xr_to_robot @ delta_r_xr @ xr_to_robot.T
scaled = Rotation.from_rotvec(rotation_scale * Rotation.from_matrix(delta_r_robot).as_rotvec())
target[:3, :3] = scaled.as_matrix() @ robot_ref[:3, :3]
target[:3, 3] = robot_ref[:3, 3] + delta_p_robot
```

The limiter must validate finite homogeneous transforms and orthonormal rotations, reject raw XR jumps, clamp the target to the activation envelope, then clamp translation and rotation increments by `dt_s`. It returns a new `(4,4)` array and never mutates its inputs.

- [ ] **Step 4: Run focused and full Python tests**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_geometry.py tests/test_safety.py -v
scripts/run_in_teleop_env.sh -m pytest -q
```

Expected: all tests PASS.

- [ ] **Step 5: Commit**

```bash
git add config/default.yaml python/franka_xr_teleop/config.py python/franka_xr_teleop/geometry.py python/franka_xr_teleop/safety.py tests/test_geometry.py tests/test_safety.py
git commit -m "feat: add relative Cartesian pose mapping"
```

---

### Task 3: XRoboToolkit consistent snapshot reader and input edges

**Files:**
- Create: `python/franka_xr_teleop/xr_input.py`
- Create: `python/franka_xr_teleop/input_events.py`
- Create: `tests/fakes.py`
- Create: `tests/test_xr_input.py`
- Create: `tests/test_input_events.py`

**Interfaces:**
- Consumes: an `XrSdkProtocol`, monotonic clock, and `XrConfig`.
- Produces: immutable `XrSnapshot`, `XrReader.read()`, `XrReader.is_stale()`, and `InputEventDetector.update()`.

- [ ] **Step 1: Write failing snapshot consistency tests**

```python
def test_reader_retries_entire_group_when_timestamp_changes():
    sdk = FakeXrSdk.with_frames([frame(timestamp=10), frame(timestamp=11)])
    sdk.roll_after_getter = "get_right_grip"
    reader = XrReader(sdk=sdk, retries=3, monotonic_ns=lambda: 1_000)
    snapshot = reader.read()
    assert snapshot.source_timestamp_ns == 11
    assert sdk.call_log.count("get_right_controller_pose") == 2


def test_three_inconsistent_reads_raise_without_overwriting_last_good():
    sdk = FakeXrSdk.always_rollover()
    reader = XrReader(sdk=sdk, retries=3, monotonic_ns=lambda: 1_000)
    with pytest.raises(XrSnapshotUnavailable):
        reader.read()
    assert reader.last_good is None
```

- [ ] **Step 2: Write failing edge-priority tests**

```python
def test_grip_hysteresis_and_abort_priority():
    detector = InputEventDetector(grip_on=0.90, grip_off=0.80)
    detector.reset(snapshot(grip=0.0))
    assert detector.update(snapshot(ts=2, grip=0.90)).grip_rising
    assert not detector.update(snapshot(ts=3, grip=0.85)).grip_falling
    assert detector.update(snapshot(ts=4, grip=0.80)).grip_falling
    events = detector.update(snapshot(ts=5, b=True, right_axis_click=True))
    assert events.abort
    assert not events.toggle_recording
```

- [ ] **Step 3: Run tests and verify failure**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_xr_input.py tests/test_input_events.py -v`

Expected: FAIL because `XrReader` and `InputEventDetector` are absent.

- [ ] **Step 4: Implement the lazy SDK adapter and immutable snapshot**

Use this exact protocol and getter order:

```python
class XrSdkProtocol(Protocol):
    def init(self) -> None: ...
    def close(self) -> None: ...
    def get_time_stamp_ns(self) -> int: ...
    def get_right_controller_pose(self) -> Sequence[float]: ...
    def get_right_trigger(self) -> float: ...
    def get_right_grip(self) -> float: ...
    def get_A_button(self) -> bool: ...
    def get_B_button(self) -> bool: ...
    def get_right_axis_click(self) -> bool: ...


@dataclass(frozen=True, slots=True)
class XrSnapshot:
    source_timestamp_ns: int
    host_received_monotonic_ns: int
    right_controller_pose: tuple[float, float, float, float, float, float, float]
    trigger: float
    grip: float
    a: bool
    b: bool
    right_axis_click: bool
```

Each attempt calls timestamp, pose, trigger, grip, A, B, axis-click, timestamp. Publish only when timestamps are equal and positive and all values validate. Duplicate source timestamps may return the cached object but must not create duplicate edges. Stale detection uses host monotonic time, never XR clock epoch.

- [ ] **Step 5: Run focused and full tests**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_xr_input.py tests/test_input_events.py -v
scripts/run_in_teleop_env.sh -m pytest -q
```

Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add python/franka_xr_teleop/xr_input.py python/franka_xr_teleop/input_events.py tests/fakes.py tests/test_xr_input.py tests/test_input_events.py
git commit -m "feat: add consistent XR input snapshots"
```

---

### Task 4: Teleoperation and recording state machines

**Files:**
- Create: `python/franka_xr_teleop/models.py`
- Create: `python/franka_xr_teleop/state_machine.py`
- Create: `tests/test_state_machine.py`

**Interfaces:**
- Consumes: `XrSnapshot`, `InputEvents`, measured robot `(4,4)` pose, previous safe target, and current monotonic time.
- Produces: `ControlDecision(mode, arm_target, bridge_hold, gripper_command, record_command, reason)` with explicit priority.

- [ ] **Step 1: Write failing transition and continuity tests**

```python
def test_grip_capture_active_release_hold_and_recapture_are_continuous():
    machine = TeleopStateMachine(mapper=mapper(), limiter=limiter())
    detector = InputEventDetector()
    robot_pose = np.eye(4)
    first = snapshot(ts=1, grip=0.0)
    decision = machine.step(first, detector.update(first), robot_pose, now_ns=0)
    assert decision.mode is ControlMode.HOLD
    pressed = snapshot(ts=2, grip=0.95)
    decision = machine.step(pressed, detector.update(pressed), robot_pose, now_ns=10_000_000)
    assert decision.mode is ControlMode.ACTIVE
    np.testing.assert_allclose(decision.arm_target, robot_pose)
    released = snapshot(ts=3, grip=0.0)
    decision = machine.step(released, detector.update(released), robot_pose, now_ns=20_000_000)
    assert decision.bridge_hold


def test_stale_requires_release_then_new_grip_rise():
    machine = active_machine()
    detector = InputEventDetector()
    machine.on_stale("xr timeout")
    assert machine.mode is ControlMode.HOLD
    held = snapshot(ts=4, grip=0.95)
    assert machine.step(held, detector.update(held), np.eye(4), now_ns=200_000_000).mode is ControlMode.HOLD
    released = snapshot(ts=5, grip=0.0)
    machine.step(released, detector.update(released), np.eye(4), now_ns=210_000_000)
    pressed = snapshot(ts=6, grip=0.95)
    assert machine.step(pressed, detector.update(pressed), np.eye(4), now_ns=220_000_000).mode is ControlMode.ACTIVE
```

- [ ] **Step 2: Run and verify failure**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_state_machine.py -v`

Expected: FAIL because state-machine types are absent.

- [ ] **Step 3: Implement explicit enums and decision priority**

```python
class ControlMode(IntEnum):
    HOLD = 0
    ACTIVE = 1
    FAULT = 2


class RecordCommand(Enum):
    NONE = "none"
    START = "start"
    SAVE = "save"
    ABORT = "abort"


class GripperCommand(Enum):
    NONE = "none"
    OPEN = "open"
    GRASP = "grasp"
```

Priority in each step is: fault/stale → axis abort → Grip falling → Grip rising → A recapture → B toggle → pose update. A and Grip capture both store current XR and measured robot references. B never changes arm mode. A stale recovery while Grip remains high cannot activate.

- [ ] **Step 4: Run tests**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_state_machine.py -v`

Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add python/franka_xr_teleop/models.py python/franka_xr_teleop/state_machine.py tests/test_state_machine.py
git commit -m "feat: add teleoperation safety state machine"
```

---

### Task 5: C++ libfranka CartesianPose bridge and pybind module

**Files:**
- Create: `CMakeLists.txt`
- Create: `cpp/include/franka_xr_teleop/loop_core.hpp`
- Create: `cpp/include/franka_xr_teleop/franka_bridge.hpp`
- Create: `cpp/src/loop_core.cpp`
- Create: `cpp/src/franka_bridge.cpp`
- Create: `cpp/src/bindings.cpp`
- Create: `cpp/tests/test_loop_core.cpp`
- Create: `python/franka_xr_teleop/franka_bridge.py`
- Create: `tests/test_franka_bridge_api.py`

**Interfaces:**
- Consumes: validated `(4,4)` targets and `ControllerOptions`.
- Produces: `_franka_bridge.CartesianPoseJointImpedance`, `_franka_bridge.FrankaGripper`, `_franka_bridge.read_robot_state_once`, Python `FrankaBridgeProtocol`, and a hardware-free `FakeFrankaBridge`.

- [ ] **Step 1: Write the failing C++ pure-core test**

```cpp
int main() {
  TargetMailbox mailbox;
  PoseMatrix identity = identityPose();
  auto sequence = mailbox.publish(identity, 1'000'000);
  auto snapshot = mailbox.tryRead();
  assert(snapshot.has_value());
  assert(snapshot->sequence == sequence);

  LoopCore core(std::chrono::milliseconds(100));
  core.accept(*snapshot);
  assert(!core.watchdogExpired(100'999'999));
  assert(core.watchdogExpired(101'000'001));
  return 0;
}
```

- [ ] **Step 2: Write failing Python matrix validation tests**

```python
def test_bridge_accepts_only_finite_homogeneous_4x4(fake_native):
    bridge = NativeFrankaBridge("172.16.0.2", native_module=fake_native)
    bridge.set_target(np.eye(4))
    with pytest.raises(ValueError, match=r"shape \(4, 4\)"):
        bridge.set_target(np.eye(3))
    bad = np.eye(4)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        bridge.set_target(bad)
```

- [ ] **Step 3: Add CMake with explicit local dependency boundaries**

```cmake
cmake_minimum_required(VERSION 3.18)
project(franka_xr_bridge LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(Threads REQUIRED)
find_package(Poco REQUIRED COMPONENTS Foundation Net)
find_package(Franka 0.21.2 EXACT CONFIG REQUIRED)
pybind11_add_module(_franka_bridge cpp/src/bindings.cpp cpp/src/franka_bridge.cpp cpp/src/loop_core.cpp)
target_include_directories(_franka_bridge PRIVATE cpp/include)
target_link_libraries(_franka_bridge PRIVATE Franka::Franka Threads::Threads)
set_target_properties(_franka_bridge PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/python/franka_xr_teleop"
  BUILD_RPATH "/home/k324/franka_my_code/libfranka-0.21.2/build")
add_executable(test_loop_core cpp/tests/test_loop_core.cpp cpp/src/loop_core.cpp)
target_include_directories(test_loop_core PRIVATE cpp/include)
target_link_libraries(test_loop_core PRIVATE Franka::Franka Threads::Threads)
enable_testing()
add_test(NAME loop_core COMMAND test_loop_core)
```

- [ ] **Step 4: Implement the real-time ownership contract**

`CartesianPoseJointImpedance` must construct `franka::Robot` inside its worker, start:

```cpp
auto active = robot.startCartesianPoseControl(
    research_interface::robot::Move::ControllerMode::kJointImpedance);
```

and loop `readOnce → try-publish snapshot → choose mailbox/hold target → rate limit → writeOnce`. It initializes the first target from `state.O_T_EE_c`. `hold()` freezes the last applied pose and disables watchdog expiry until a new `set_target()`. A stale active target freezes and sets `watchdog_expired=true` but keeps the control loop alive. `request_stop()` sends `MotionFinished` once and joins. No real-time iteration calls Python, logging, gripper methods, dynamic configuration, or a blocking mutex.

The binding accepts only NumPy `(4,4)` row/column semantic matrices and explicitly copies `pose(row, col)` to the libfranka column-major array index `col * 4 + row`.

The module also exposes `read_robot_state_once(hostname, realtime=False) -> StateSnapshot`. It releases the GIL, constructs a temporary `franka::Robot`, calls only `readOnce()`, returns measured joint/pose/wrench values, and never starts a control or gripper command. This is the sole backend used by `check_franka_state.py`.

- [ ] **Step 5: Build and run the hardware-free native tests**

Run:

```bash
PYBIND_DIR="$(env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/k324/miniconda3/envs/teleop/bin/python -m pybind11 --cmakedir)"
cmake -S . -B build -DFranka_DIR=/home/k324/franka_my_code/libfranka-0.21.2/build -Dpybind11_DIR="${PYBIND_DIR}" -DPython3_EXECUTABLE=/home/k324/miniconda3/envs/teleop/bin/python -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
scripts/run_in_teleop_env.sh -m pytest tests/test_franka_bridge_api.py -v
```

Expected: compile/link succeeds, `loop_core` passes, Python API tests pass without connecting to a robot.

- [ ] **Step 6: Commit**

```bash
git add CMakeLists.txt cpp python/franka_xr_teleop/franka_bridge.py tests/test_franka_bridge_api.py
git commit -m "feat: add libfranka Cartesian pose bridge"
```

---

### Task 6: Non-real-time Franka Hand worker

**Files:**
- Create: `python/franka_xr_teleop/gripper.py`
- Create: `tests/test_gripper.py`

**Interfaces:**
- Consumes: a `GripperBackend` with `move`, `grasp`, `stop`, and config values.
- Produces: `GripperWorker.submit(GripperCommand)`, `accepted_target_width`, `last_error`, and deterministic shutdown.

- [ ] **Step 1: Write failing hysteresis and serialization tests**

```python
def test_gripper_worker_submits_each_state_change_once():
    backend = FakeGripper()
    worker = GripperWorker(backend, max_width=0.08, speed=0.05, force=20.0,
                           epsilon_inner=0.005, epsilon_outer=0.08)
    worker.start()
    worker.submit(GripperCommand.GRASP)
    worker.submit(GripperCommand.GRASP)
    worker.wait_idle(timeout=1.0)
    assert backend.calls == [("grasp", 0.0, 0.05, 20.0, 0.005, 0.08)]
    worker.close()
```

- [ ] **Step 2: Run and verify failure**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_gripper.py -v`

Expected: FAIL because `GripperWorker` is absent.

- [ ] **Step 3: Implement a one-owner command worker**

Use a bounded queue of size 2 and coalesce duplicate states. `GRASP` calls `grasp(0.0, speed, force, epsilon_inner, epsilon_outer)`; `OPEN` calls `move(max_width, speed)`. On failure set sticky `last_error`; never retry inside the arm loop. `close()` issues backend `stop()` and joins once.

- [ ] **Step 4: Run tests and commit**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_gripper.py -v`

Expected: PASS.

```bash
git add python/franka_xr_teleop/gripper.py tests/test_gripper.py
git commit -m "feat: add asynchronous Franka Hand worker"
```

---

### Task 7: LeRobot v3 backend and bounded asynchronous recorder

**Files:**
- Create: `python/franka_xr_teleop/dataset_schema.py`
- Create: `python/franka_xr_teleop/recorder.py`
- Create: `tests/test_dataset_schema.py`
- Create: `tests/test_recorder.py`

**Interfaces:**
- Consumes: a fresh frame dict containing `observation.state`, `action`, diagnostics, teleop fields, control fields, and `task`.
- Produces: `FEATURES`, `LeRobotBackend`, and `AsyncEpisodeRecorder.start_episode/add_frame/save_episode/abort_episode/close` with acknowledgements.

- [ ] **Step 1: Write failing schema tests**

```python
def test_feature_schema_keeps_only_canonical_policy_state():
    assert FEATURES["observation.state"]["shape"] == (7,)
    assert FEATURES["action"]["shape"] == (7,)
    assert "diagnostic.robot.joint_position" in FEATURES
    assert "observation.joint_position" not in FEATURES
    assert FEATURES["control.capture_monotonic_ns"]["dtype"] == "int64"
```

- [ ] **Step 2: Write failing queue failure tests**

```python
def test_queue_overflow_invalidates_whole_episode_and_holds():
    backend = BlockingFakeDatasetBackend()
    recorder = AsyncEpisodeRecorder(backend, frame_capacity=1)
    recorder.start_episode("pick cube")
    recorder.add_frame(frame(0))
    with pytest.raises(RecorderOverflow):
        recorder.add_frame(frame(1))
    backend.release()
    recorder.wait_idle()
    assert backend.saved_episodes == 0
    assert backend.clear_calls == 1
    assert recorder.poisoned
```

- [ ] **Step 3: Run and verify failure**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_dataset_schema.py tests/test_recorder.py -v`

Expected: FAIL because recorder modules are absent.

- [ ] **Step 4: Implement exact LeRobot 0.6.0 integration**

The production backend lazily imports `LeRobotDataset` and calls:

```python
LeRobotDataset.create(repo_id=repo_id, fps=30, features=FEATURES, root=root,
                      robot_type="franka_cartesian_xr", use_videos=False)
```

Each numeric value is a fresh NumPy array with exact dtype/shape; each frame contains all features plus `task`. Do not pass `timestamp`, `frame_index`, `episode_index`, `index`, or `task_index`. Save calls `save_episode(parallel_encoding=True)`, abort calls `clear_episode_buffer(delete_images=True)`, and shutdown calls idempotent `finalize()`.

Only the writer thread owns the LeRobot object. FIFO commands are `Frame`, `Save`, `Abort`, `Shutdown`; reserve control capacity so overflow cannot block abort. Frame overflow invalidates and aborts the whole episode. A save failure poisons the dataset and is never retried because LeRobot save is not transactional.

- [ ] **Step 5: Run fake-backend tests**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_dataset_schema.py tests/test_recorder.py -v`

Expected: PASS without LeRobot installed.

- [ ] **Step 6: Install and smoke-test the pinned dataset dependency inside `teleop`**

Run with network approval:

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/k324/miniconda3/envs/teleop/bin/python -m pip install "lerobot[dataset]==0.6.0"
scripts/run_in_teleop_env.sh -c "from lerobot.datasets.lerobot_dataset import LeRobotDataset; print('lerobot dataset import ok')"
```

Expected: import succeeds in `teleop`; no package is added to base or `franka`.

- [ ] **Step 7: Add a real temporary-dataset round trip test and run it**

```python
def test_real_lerobot_round_trip(tmp_path):
    pytest.importorskip("lerobot")
    recorder = make_real_recorder(root=tmp_path / "dataset", repo_id="local/franka-test")
    recorder.start_episode("move safely")
    recorder.add_frame(frame(0))
    recorder.save_episode()
    recorder.close()
    loaded = LeRobotDataset("local/franka-test", root=tmp_path / "dataset")
    assert len(loaded) == 1
    assert loaded[0]["action"].shape == (7,)
```

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_recorder.py -v`

Expected: fake and real backend tests PASS.

- [ ] **Step 8: Commit**

```bash
git add python/franka_xr_teleop/dataset_schema.py python/franka_xr_teleop/recorder.py tests/test_dataset_schema.py tests/test_recorder.py
git commit -m "feat: record LeRobot v3 episodes"
```

---

### Task 8: Supervisor loop, dry-run adapters, and CLI

**Files:**
- Create: `python/franka_xr_teleop/supervisor.py`
- Create: `python/franka_xr_teleop/cli.py`
- Create: `python/franka_xr_teleop/__main__.py`
- Create: `tests/test_supervisor.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Consumes: `XrReader`, `InputEventDetector`, `TeleopStateMachine`, `FrankaBridgeProtocol`, `GripperWorker`, recorder, config, and clock.
- Produces: fixed-rate `TeleopSupervisor.run()`, `python -m franka_xr_teleop`, `--dry-run`, `--xr-only`, `--franka-state-only`, and `--teleop` modes.

- [ ] **Step 1: Write a failing end-to-end fake integration test**

```python
def test_supervisor_records_exact_safe_action_and_aborts_on_axis_click():
    clock = FakeClock(step_ns=33_333_333)
    xr = ReplayXrReader([released(), grip_rise(), moved_x(0.10), axis_abort()])
    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    recorder = FakeRecorder()
    supervisor = make_supervisor(clock, xr, bridge, recorder)
    supervisor.run(max_ticks=4)
    assert bridge.targets[0][1, 3] == pytest.approx(-0.05)
    assert recorder.abort_calls == 1
    assert bridge.hold_calls >= 1
```

- [ ] **Step 2: Run and verify failure**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_supervisor.py -v`

Expected: FAIL because supervisor and CLI are absent.

- [ ] **Step 3: Implement the deterministic 30 Hz loop**

Each tick must execute in this order:

```python
robot = bridge.get_state()
xr = xr_reader.read()
events = event_detector.update(xr)
decision = state_machine.step(xr, events, robot, clock.monotonic_ns())
apply_arm_and_gripper(decision)
apply_record_command(decision.record_command)
if recorder.is_recording:
    recorder.add_frame(build_frame(robot, xr, decision, clock.monotonic_ns(), task))
clock.sleep_until(next_tick_ns)
```

XR read failure/stale, recorder failure, non-finite state, bridge watchdog, or gripper sticky error transitions to HOLD and emits a structured reason. A libfranka worker error transitions to FAULT. `--teleop` prints a motion warning and requires the literal acknowledgement `MOVE` before `bridge.start()`.

- [ ] **Step 4: Run integration tests**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_supervisor.py -v
scripts/run_in_teleop_env.sh -m franka_xr_teleop --dry-run --ticks 10 --config config/default.yaml
```

Expected: tests PASS; dry run exits 0 without importing XR SDK or connecting to Franka.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml python/franka_xr_teleop/supervisor.py python/franka_xr_teleop/cli.py python/franka_xr_teleop/__main__.py tests/test_supervisor.py
git commit -m "feat: integrate teleoperation supervisor"
```

---

### Task 9: Minimal XR SDK bootstrap and read-only diagnostics

**Files:**
- Create: `scripts/install_xr_sdk.sh`
- Create: `scripts/check_environment.py`
- Create: `scripts/check_xr.py`
- Create: `scripts/check_franka_state.py`
- Create: `tests/test_check_environment.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: official XR binding tag v1.0.2, PC Service, robot hostname, and the isolated environment.
- Produces: reproducible SDK installation under `.deps/`, JSON dependency report, PICO read-only stream check, and Franka read-only state check.

- [ ] **Step 1: Write a failing environment-report test**

```python
def test_report_distinguishes_required_and_hardware_dependencies(monkeypatch):
    report = build_report(find_spec=lambda name: None, paths=known_paths())
    assert report["python"]["inside_teleop"] is True
    assert report["xrobotoolkit_sdk"]["available"] is False
    assert report["libfranka"]["config_exists"] is True
    assert report["ready_for_dry_run"] is True
    assert report["ready_for_xr"] is False
```

- [ ] **Step 2: Implement a pinned SDK installer without touching sibling repos**

`install_xr_sdk.sh` must refuse to run unless `sys.prefix` is exactly `/home/k324/miniconda3/envs/teleop`, clone tag `v1.0.2` into `.deps/XRoboToolkit-PC-Service-Pybind`, run its Ubuntu setup using the active interpreter, and verify:

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/k324/miniconda3/envs/teleop/bin/python -c "import xrobotoolkit_sdk; print(xrobotoolkit_sdk.__file__)"
```

The script must not invoke the XR sample repository's full `setup_conda.sh --install`.

- [ ] **Step 3: Implement read-only diagnostics**

`check_xr.py` initializes one SDK owner, requires a positive and advancing source timestamp for 100 consecutive snapshots, prints pose/Grip/Trigger/button values, and always closes in `finally`. `check_franka_state.py` imports the native bridge but uses a read-only state connection path; it must not start Cartesian control or a gripper command.

- [ ] **Step 4: Run offline checks and, with network approval, install SDK**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_check_environment.py -v
scripts/run_in_teleop_env.sh scripts/check_environment.py
bash scripts/install_xr_sdk.sh
scripts/run_in_teleop_env.sh scripts/check_environment.py
```

Expected: offline tests PASS; final report finds `xrobotoolkit_sdk` inside `teleop`.

- [ ] **Step 5: Run PICO and Franka read-only diagnostics when devices are available**

Run manually:

```bash
scripts/run_in_teleop_env.sh scripts/check_xr.py
scripts/run_in_teleop_env.sh scripts/check_franka_state.py --robot-ip 172.16.0.2
```

Expected: XR timestamp advances and all mapped controls print; Franka state prints without arm motion. If hardware is unavailable, record these commands as pending hardware acceptance rather than claiming they passed.

- [ ] **Step 6: Commit**

```bash
git add .gitignore scripts/install_xr_sdk.sh scripts/check_environment.py scripts/check_xr.py scripts/check_franka_state.py tests/test_check_environment.py
git commit -m "chore: add isolated hardware diagnostics"
```

---

### Task 10: Operator documentation and full verification

**Files:**
- Create: `README.md`
- Create: `docs/hardware-acceptance.md`
- Modify: `docs/superpowers/specs/2026-07-16-pico-franka-teleop-lerobot-design.md`

**Interfaces:**
- Consumes: all commands and failure semantics implemented above.
- Produces: exact installation, dry-run, PICO-only, Franka-state-only, low-speed teleop, dataset validation, physical-stop, and two-camera-next-phase instructions.

- [ ] **Step 1: Write operator instructions with explicit safety gates**

README must state:

```text
PICO right Grip: hold to move; release to HOLD.
PICO Trigger: Franka Hand open/grasp.
B: start/save episode.
Right joystick click: software HOLD + discard; not an emergency stop.
Physical stop: Franka user stop/E-stop, in reach before --teleop.
```

Document the exact isolated-environment commands, PC Service startup order, default config, action/state meaning, dataset paths, and recovery rule: no automatic error recovery; restart only after operator inspection.

- [ ] **Step 2: Run the complete offline verification suite**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest -v
scripts/run_in_teleop_env.sh -m ruff check python tests scripts
cmake --build build -j2
ctest --test-dir build --output-on-failure
scripts/run_in_teleop_env.sh -m franka_xr_teleop --dry-run --ticks 300 --config config/default.yaml
git diff --check
```

Expected: pytest has zero failures, ruff has zero errors, C++ build and CTest pass, 300-tick dry run exits 0, and Git reports no whitespace errors.

- [ ] **Step 3: Validate repository and environment boundaries**

Run:

```bash
git status --short
git -C /home/k324/franka_my_code/XRoboToolkit-Teleop-Sample-Python status --short
git -C /home/k324/franka_my_code/libfranka-0.21.2 status --short
env -u PYTHONPATH PYTHONNOUSERSITE=1 /home/k324/miniconda3/envs/teleop/bin/python -c "import sys; assert sys.prefix == '/home/k324/miniconda3/envs/teleop'"
```

Expected: only intentional project changes exist; no task changed either sibling upstream repository; interpreter prefix is `teleop`.

- [ ] **Step 4: Commit documentation**

```bash
git add README.md docs/hardware-acceptance.md docs/superpowers/specs/2026-07-16-pico-franka-teleop-lerobot-design.md
git commit -m "docs: add safe teleoperation runbook"
```

- [ ] **Step 5: Record the hardware-only acceptance boundary**

Mark these as pending until physically run with the operator present: 100 valid PICO snapshots, Franka read-only state, 20 gripper cycles, low-speed six-axis motion, Grip release/HOLD, XR disconnect/HOLD, physical E-stop, five-minute teleoperation, and a real saved/discarded LeRobot episode. Do not replace missing hardware evidence with a software-only success claim.
