# Cartesian Pose Teleoperation Stability Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Stabilize PICO Cartesian teleoperation in ACTIVE and HOLD without replacing libfranka Cartesian-pose/joint-impedance control.

**Architecture:** Filter raw XR sensor noise once at 30 Hz, retain only geometric safety validation in Python, and own all velocity/acceleration/jerk limiting in the existing 1 kHz C++ bridge. Align bridge collision thresholds with the stable pylibfranka Cartesian pose example and expose the pose actually sent to Franka.

**Tech Stack:** Python 3.13, NumPy, SciPy Rotation, pytest, C++17, libfranka 0.21.2, pybind11, CMake/CTest.

## Global Constraints

- Keep `startCartesianPoseControl(kJointImpedance)`; do not introduce torque control.
- Do not add automatic Franka error recovery.
- Do not change `xr_to_robot` axis calibration in this work.
- Use `0.03 m/s`, `0.10 rad/s`, `0.002 m`, `1 degree`, and filter coefficient `0.25` for first-motion acceptance.
- Preserve LeRobot `action` as the validated goal plus gripper target.
- Do not create Git commits or branches; leave changes in the current working directory.

---

## File Structure

- Modify `python/franka_xr_teleop/geometry.py`: add the resettable raw-XR pose stabilizer.
- Modify `python/franka_xr_teleop/safety.py`: reduce `SafetyLimiter` to validation, jump rejection and activation-envelope clamping.
- Modify `python/franka_xr_teleop/state_machine.py`: apply the stabilizer before mapping and pass raw poses to jump checks.
- Modify `python/franka_xr_teleop/config.py`: add filter/deadband configuration.
- Modify `python/franka_xr_teleop/cli.py`: assemble the stabilizer and simplified limiter.
- Modify `config/default.yaml` and `config/first-motion.yaml`: declare filter settings and conservative acceptance rates.
- Modify `cpp/include/franka_xr_teleop/franka_bridge.hpp`, `cpp/src/franka_bridge.cpp`, and `cpp/src/bindings.cpp`: set official collision thresholds and expose `commanded_pose`.
- Modify `python/franka_xr_teleop/franka_bridge.py`: copy and expose `commanded_pose` in Python.
- Modify focused unit tests under `tests/` and `cpp/tests/`.
- Modify `docs/hardware-acceptance.md`: add the staged stabilization test.

### Task 1: Raw XR pose stabilizer

**Files:**
- Modify: `python/franka_xr_teleop/geometry.py`
- Test: `tests/test_geometry.py`

**Interfaces:**
- Produces: `XrPoseStabilizer(translation_deadband_m: float, rotation_deadband_rad: float, alpha: float)`
- Produces: `reset(pose: np.ndarray) -> np.ndarray`
- Produces: `update(pose: np.ndarray) -> np.ndarray`

- [ ] **Step 1: Write failing stabilizer tests**

Add tests proving that reset returns an independent valid transform, motion inside both deadbands is suppressed, motion outside the deadband advances by `alpha`, rotation remains orthonormal, and invalid parameters are rejected.

```python
def test_xr_pose_stabilizer_suppresses_translation_inside_deadband():
    stabilizer = XrPoseStabilizer(0.002, np.deg2rad(1.0), 0.25)
    stabilizer.reset(np.eye(4))
    sample = np.eye(4)
    sample[0, 3] = 0.001
    np.testing.assert_allclose(stabilizer.update(sample), np.eye(4))

def test_xr_pose_stabilizer_filters_motion_outside_deadband():
    stabilizer = XrPoseStabilizer(0.002, np.deg2rad(1.0), 0.25)
    stabilizer.reset(np.eye(4))
    sample = np.eye(4)
    sample[0, 3] = 0.010
    assert stabilizer.update(sample)[0, 3] == pytest.approx(0.0025)
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_geometry.py -q`

Expected: import/attribute failure because `XrPoseStabilizer` does not exist.

- [ ] **Step 3: Implement the minimal stabilizer**

Implement state using a copied 4x4 transform. Translation uses norm deadband plus first-order interpolation. Rotation uses the shortest relative rotation vector and applies `alpha * rotvec` only outside the angular deadband.

```python
class XrPoseStabilizer:
    def __init__(self, translation_deadband_m, rotation_deadband_rad, alpha):
        for name, value in (
            ("translation_deadband_m", translation_deadband_m),
            ("rotation_deadband_rad", rotation_deadband_rad),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not np.isfinite(value)
                or value <= 0.0
            ):
                raise ValueError(f"{name} must be a finite positive number")
        self.translation_deadband_m = float(translation_deadband_m)
        self.rotation_deadband_rad = float(rotation_deadband_rad)
        if not isinstance(alpha, Real) or isinstance(alpha, bool) or not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be within (0, 1]")
        self.alpha = float(alpha)
        self._filtered = None

    def reset(self, pose):
        self._filtered = _as_transform(pose, name="pose").copy()
        return self._filtered.copy()

    def update(self, pose):
        current = _as_transform(pose, name="pose")
        if self._filtered is None:
            return self.reset(current)
        delta_p = current[:3, 3] - self._filtered[:3, 3]
        if np.linalg.norm(delta_p) > self.translation_deadband_m:
            self._filtered[:3, 3] += self.alpha * delta_p
        delta_r = current[:3, :3] @ self._filtered[:3, :3].T
        rotvec = Rotation.from_matrix(delta_r).as_rotvec()
        if np.linalg.norm(rotvec) > self.rotation_deadband_rad:
            self._filtered[:3, :3] = (
                Rotation.from_rotvec(self.alpha * rotvec).as_matrix()
                @ self._filtered[:3, :3]
            )
        return self._filtered.copy()
```

- [ ] **Step 4: Run the focused tests and verify GREEN**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_geometry.py -q`

Expected: all geometry tests pass.

### Task 2: Single-owner trajectory limiting in the state machine

**Files:**
- Modify: `python/franka_xr_teleop/safety.py`
- Modify: `python/franka_xr_teleop/state_machine.py`
- Modify: `python/franka_xr_teleop/cli.py`
- Test: `tests/test_safety.py`
- Test: `tests/test_state_machine.py`
- Test: `tests/test_supervisor.py`

**Interfaces:**
- Consumes: `XrPoseStabilizer.reset()` and `XrPoseStabilizer.update()` from Task 1.
- Produces: `SafetyLimiter(activation_envelope_m, jump_translation_m, jump_rotation_rad)`.
- Produces: `SafetyLimiter.limit(reference, requested, *, raw_previous_xr, raw_current_xr) -> np.ndarray`.
- Produces: `TeleopStateMachine(mapper, limiter, stabilizer)`.

- [ ] **Step 1: Replace derivative tests with geometric-safety tests**

Delete tests that assert Python velocity, acceleration, jerk or internal derivative state. Add failing tests asserting that an in-envelope target is returned exactly, each translation axis is clamped to the activation envelope, raw jumps are still rejected before filtering, and no `dt_s` argument is accepted.

```python
def test_limiter_returns_valid_in_envelope_goal_without_rate_generation():
    limiter = SafetyLimiter(0.15, 0.05, np.deg2rad(20.0))
    requested = _pose(xyz=(0.04, -0.03, 0.02), rotvec=(0.1, 0.0, 0.0))
    limited = limiter.limit(
        np.eye(4), requested,
        raw_previous_xr=np.eye(4), raw_current_xr=np.eye(4),
    )
    np.testing.assert_allclose(limited, requested)
```

Update state-machine fixtures to provide a no-filter stabilizer (`alpha=1.0` with tiny positive deadbands), and add a test showing repeated sub-deadband controller jitter produces identical arm targets.

- [ ] **Step 2: Run focused tests and verify RED**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_safety.py tests/test_state_machine.py tests/test_supervisor.py -q`

Expected: constructor/signature failures against the old stateful limiter and state machine.

- [ ] **Step 3: Simplify SafetyLimiter and integrate stabilizer**

Implement `SafetyLimiter.limit()` as pure validation plus raw-jump checks and translation envelope clamp. Remove `_rate_step`, derivative histories, `reset()` and all derivative constructor fields.

In `_capture`, reset the stabilizer with the raw XR transform, capture the filtered pose in the mapper, then validate the mapped target. In `_update_pose`, update the stabilizer for mapping while retaining consecutive unfiltered raw transforms for jump rejection.

```python
raw_xr = pose7_to_matrix(snapshot.right_controller_pose)
filtered_xr = self._stabilizer.update(raw_xr)
requested = self._mapper.target(filtered_xr)
safe_target = self._limiter.limit(
    self._robot_reference,
    requested,
    raw_previous_xr=self._previous_raw_xr,
    raw_current_xr=raw_xr,
)
```

Remove the state machine's `_previous_safe_target`, `_last_step_ns`, `_dt_s()` and derivative-reset calls. Keep `_previous_raw_xr` for tracking-jump detection.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_safety.py tests/test_state_machine.py tests/test_supervisor.py -q`

Expected: all focused tests pass.

### Task 3: Configuration and conservative first-motion values

**Files:**
- Modify: `python/franka_xr_teleop/config.py`
- Modify: `python/franka_xr_teleop/cli.py`
- Modify: `config/default.yaml`
- Modify: `config/first-motion.yaml`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces `ControlConfig.xr_translation_deadband_m: float`.
- Produces `ControlConfig.xr_rotation_deadband_rad: float`.
- Produces `ControlConfig.xr_filter_alpha: float`.

- [ ] **Step 1: Write failing configuration tests**

Assert defaults `0.002`, `deg2rad(1.0)`, `0.25`; reject zero/negative deadbands and alpha outside `(0, 1]`; assert first-motion translation/rotation rates `0.03` and `0.10`.

- [ ] **Step 2: Run configuration tests and verify RED**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_config.py -q`

Expected: missing configuration fields and old first-motion values.

- [ ] **Step 3: Add fields, validation and assembly**

Add the three fields to `ControlConfig`. Validate both deadbands as finite positive values and alpha as a finite number in `(0, 1]`. Construct `XrPoseStabilizer` in `_machine()` and pass only the three geometric limits to `SafetyLimiter`.

Declare the new keys in both YAML files. Set `config/first-motion.yaml` to:

```yaml
max_translation_velocity: 0.03
max_rotation_velocity: 0.10
xr_translation_deadband_m: 0.002
xr_rotation_deadband_rad: 0.017453292519943295
xr_filter_alpha: 0.25
```

- [ ] **Step 4: Run configuration and integration tests**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_config.py tests/test_state_machine.py tests/test_supervisor.py -q`

Expected: all selected tests pass.

### Task 4: Align C++ bridge with stable example and expose commanded pose

**Files:**
- Modify: `cpp/include/franka_xr_teleop/franka_bridge.hpp`
- Modify: `cpp/src/franka_bridge.cpp`
- Modify: `cpp/src/bindings.cpp`
- Modify: `python/franka_xr_teleop/franka_bridge.py`
- Test: `cpp/tests/test_franka_command.cpp`
- Test: `tests/test_franka_bridge_api.py`

**Interfaces:**
- Produces: native and Python `StateSnapshot.commanded_pose` as a 4x4 pose.

- [ ] **Step 1: Write failing bridge tests**

Extend fake native snapshots and Python assertions so `commanded_pose` is copied independently. Keep the existing C++ ACTIVE/HOLD command-selection regression tests; the collision setter itself is verified by compiling against the exact libfranka overload because exercising it requires a robot connection.

- [ ] **Step 2: Run bridge tests and verify RED**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_franka_bridge_api.py -q
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Expected: missing `commanded_pose` assertions fail before implementation.

- [ ] **Step 3: Implement collision setup and commanded-pose exposure**

Add `PoseMatrix commanded_pose` to native `StateSnapshot`. Populate it from `state.O_T_EE_c` in `fillStateSnapshot`, bind it in `bindings.cpp`, add it to the Python dataclass/copy/fake paths, and keep measured `pose` sourced from `state.O_T_EE`.

Immediately after creating `franka::Robot`, call:

```cpp
robot.setCollisionBehavior(
    {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
    {{20.0, 20.0, 18.0, 18.0, 16.0, 14.0, 12.0}},
    {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}},
    {{20.0, 20.0, 20.0, 25.0, 25.0, 25.0}});
```

Do not add impedance gains or automatic recovery because the confirmed stable Python example does neither.

- [ ] **Step 4: Rebuild and run focused tests**

Run:

```bash
cmake -S . -B build
cmake --build build -j2
ctest --test-dir build --output-on-failure
scripts/run_in_teleop_env.sh -m pytest tests/test_franka_bridge_api.py -q
```

Expected: all C++ and focused Python bridge tests pass, and the rebuilt extension is copied to `python/franka_xr_teleop/`.

### Task 5: Full regression and hardware handoff

**Files:**
- Modify: `docs/hardware-acceptance.md`

**Interfaces:**
- Consumes all preceding tasks.

- [ ] **Step 1: Document the staged hardware test**

Document four stages: HOLD without Grip, ACTIVE with stationary Grip, one-axis slow translation, release-to-HOLD. State that any persistent oscillation, reflex abort or command discontinuity stops the test immediately.

- [ ] **Step 2: Run full offline verification**

Run:

```bash
cmake -S . -B build
cmake --build build -j2
ctest --test-dir build --output-on-failure
scripts/run_in_teleop_env.sh -m pytest -q
scripts/run_in_teleop_env.sh -m franka_xr_teleop --dry-run --ticks 300 --config config/first-motion.yaml
```

Expected: build succeeds, all CTest/pytest tests pass, and dry-run exits with code 0.

- [ ] **Step 3: Inspect the exact workspace delta without committing**

Run: `git diff --check` and inspect only the files listed in this plan. Preserve unrelated user changes and do not stage or commit anything.

- [ ] **Step 4: Hand off the first hardware command**

Provide a 10-second (`--ticks 300`) HOLD-only command using `config/first-motion.yaml`. Do not claim the oscillation fixed until the user reports the staged hardware acceptance result.
