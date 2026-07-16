# Cartesian HOLD Continuity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rate-limit Cartesian commands during startup and HOLD so residual commanded derivatives are not truncated, and stop the supervisor after its first FAULT.

**Architecture:** `LoopCore` selects either the active safe target or the latest applied pose as the desired command. The real-time bridge passes that desired pose through the existing libfranka rate limiter on every 1 kHz cycle. The Python supervisor terminates its tick loop when the state machine becomes FAULT.

**Tech Stack:** C++17, libfranka 0.21.2, CMake/CTest, Python 3.13, pytest.

## Global Constraints

- Do not change `config/default.yaml`, `config/first-motion.yaml`, PICO mapping, or LeRobot fields.
- Do not add automatic Franka error recovery.
- Add only one C++ regression assertion group and one Python regression test.
- Do not connect to real XR or Franka hardware during verification.

---

### Task 1: Apply Cartesian rate limiting in HOLD

**Files:**
- Modify: `cpp/include/franka_xr_teleop/loop_core.hpp`
- Modify: `cpp/src/loop_core.cpp`
- Modify: `cpp/src/franka_bridge.cpp`
- Test: `cpp/tests/test_loop_core.cpp`

**Interfaces:**
- Produces: `const PoseMatrix& LoopCore::desiredPose(const PoseMatrix& hold_pose) const noexcept`.
- Consumes: existing `LoopCore::active()`, `LoopCore::target()`, and `franka::limitRate()`.

- [ ] **Step 1: Write the failing C++ test**

```cpp
PoseMatrix active_target = identityPose();
active_target[12] = 0.1;
TargetMailbox target_mailbox;
target_mailbox.publish(active_target, 2'000'000'000);
core.accept(*target_mailbox.tryRead());
assert(core.desiredPose(identity) == active_target);

PoseMatrix last_applied = identityPose();
last_applied[12] = 0.02;
core.hold();
assert(core.desiredPose(last_applied) == last_applied);
```

- [ ] **Step 2: Configure/build and verify RED**

Run:

```bash
PYBIND_DIR="$(/home/k324/miniconda3/envs/teleop/bin/python -m pybind11 --cmakedir)"
cmake -S . -B build \
  -DFranka_DIR=/home/k324/franka_my_code/libfranka-0.21.2/build \
  -Dpybind11_DIR="${PYBIND_DIR}" \
  -DPython3_EXECUTABLE=/home/k324/miniconda3/envs/teleop/bin/python \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

Expected: compilation fails because `LoopCore::desiredPose` does not exist.

- [ ] **Step 3: Implement the selector**

```cpp
const PoseMatrix& LoopCore::desiredPose(const PoseMatrix& hold_pose) const noexcept {
  return active_ ? target_ : hold_pose;
}
```

- [ ] **Step 4: Make rate limiting unconditional**

Replace the ACTIVE-only branch with:

```cpp
const PoseMatrix command = franka::limitRate(
    options_.max_translation_velocity,
    options_.max_translation_acceleration,
    options_.max_translation_jerk,
    options_.max_rotation_velocity,
    options_.max_rotation_acceleration,
    options_.max_rotation_jerk,
    core.desiredPose(last_applied),
    robot_state.O_T_EE_c,
    robot_state.O_dP_EE_c,
    robot_state.O_ddP_EE_c);
```

- [ ] **Step 5: Build and verify GREEN**

Run: `cmake --build build -j2 && ctest --test-dir build --output-on-failure`

Expected: build exits 0 and CTest reports 100% passed.

### Task 2: Exit after the first FAULT

**Files:**
- Modify: `python/franka_xr_teleop/supervisor.py`
- Test: `tests/test_supervisor.py`

**Interfaces:**
- Consumes: `TeleopStateMachine.mode`.
- Produces: `TeleopSupervisor.run()` returns immediately after the first FAULT tick.

- [ ] **Step 1: Write the failing Python test**

```python
def test_supervisor_exits_after_first_worker_fault():
    class WorkerErrorBridge(FakeFrankaBridge):
        def get_state(self) -> StateSnapshot:
            return replace(super().get_state(), worker_error="motion aborted")

    clock = FakeClock()
    bridge = WorkerErrorBridge(initial_pose=np.eye(4))
    supervisor = make_supervisor(
        clock, ReplayXrReader([snapshot(1)]), bridge, FakeRecorder()
    )

    supervisor.run(max_ticks=5)

    assert len(supervisor.reasons) == 1
    assert bridge.stop_calls == 1
    assert clock.deadlines == []
```

- [ ] **Step 2: Run and verify RED**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_supervisor.py::test_supervisor_exits_after_first_worker_fault -q`

Expected: FAIL because the current loop records the same FAULT five times.

- [ ] **Step 3: Implement the minimal exit**

After each `_tick()`, break before sleeping when:

```python
if self.state_machine.mode is ControlMode.FAULT:
    break
```

- [ ] **Step 4: Run and verify GREEN**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_supervisor.py::test_supervisor_exits_after_first_worker_fault -q`

Expected: `1 passed`.

### Task 3: Final non-hardware verification

**Files:**
- No production files added.

**Interfaces:**
- Verifies the complete merged behavior without hardware access.

- [ ] **Step 1: Run one verification pass**

```bash
cmake --build build -j2
ctest --test-dir build --output-on-failure
scripts/run_in_teleop_env.sh -m pytest -q
scripts/run_in_teleop_env.sh -m ruff check python tests scripts
scripts/run_in_teleop_env.sh -m franka_xr_teleop --dry-run --ticks 300 --config config/first-motion.yaml
git diff --check
```

Expected: CMake, CTest, pytest, Ruff and dry-run exit 0; `git diff --check` prints nothing.
