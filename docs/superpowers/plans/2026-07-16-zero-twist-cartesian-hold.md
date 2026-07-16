# Zero-Twist Cartesian HOLD Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Cartesian HOLD request zero commanded twist so Franka decelerates under the existing libfranka limits and then stops instead of oscillating indefinitely.

**Architecture:** Extract the exact Cartesian rate-limit call into a testable C++ free function that accepts the current `O_T_EE_c` once. The helper selects the mailbox target in ACTIVE and the same current `O_T_EE_c` in HOLD, preventing the caller from pairing a moving `last_applied` HOLD target with an older robot-state pose. The 1 kHz worker remains the sole owner of libfranka control.

**Tech Stack:** C++17, libfranka 0.21.2, CMake/CTest, pybind11, Python 3.13.

## Global Constraints

- Keep CartesianPose + JointImpedance control.
- Keep `franka::limitRate()` active in every 1 kHz ACTIVE and HOLD cycle.
- Do not change PICO mappings, button semantics, Python safety limiting, LeRobot fields, or automatic error recovery.
- Do not modify the user's uncommitted `config/default.yaml` or `config/first-motion.yaml` changes.
- Do not connect to PICO or Franka during offline verification.

---

## File Structure

- `cpp/include/franka_xr_teleop/franka_bridge.hpp`: declare the testable rate-limit helper beside `ControllerOptions`.
- `cpp/src/franka_bridge.cpp`: implement the helper and call it from the 1 kHz worker.
- `cpp/tests/test_franka_command.cpp`: cover ACTIVE/HOLD desired-pose pairing without connecting hardware.
- `CMakeLists.txt`: build and register the new C++ regression test.

### Task 1: Pair HOLD with the current commanded pose

**Files:**
- Modify: `cpp/include/franka_xr_teleop/franka_bridge.hpp`
- Modify: `cpp/src/franka_bridge.cpp`
- Create: `cpp/tests/test_franka_command.cpp`
- Modify: `CMakeLists.txt`

**Interfaces:**
- Consumes: `ControllerOptions`, `LoopCore::desiredPose(const PoseMatrix&)`, `PoseMatrix`, and libfranka `limitRate()`.
- Produces: `PoseMatrix rateLimitCartesianCommand(const ControllerOptions&, const LoopCore&, const PoseMatrix&, const std::array<double, 6>&, const std::array<double, 6>&)`.

- [ ] **Step 1: Add the failing command-pairing regression test**

Create `cpp/tests/test_franka_command.cpp`:

```cpp
#include "franka_xr_teleop/franka_bridge.hpp"

#include <franka/rate_limiting.h>

#include <array>
#include <cassert>
#include <chrono>

using franka_xr_teleop::ControllerOptions;
using franka_xr_teleop::LoopCore;
using franka_xr_teleop::PoseMatrix;
using franka_xr_teleop::TargetMailbox;
using franka_xr_teleop::identityPose;
using franka_xr_teleop::rateLimitCartesianCommand;

namespace {

PoseMatrix expected(const ControllerOptions& options,
                    const PoseMatrix& desired,
                    const PoseMatrix& current,
                    const std::array<double, 6>& velocity,
                    const std::array<double, 6>& acceleration) {
  return franka::limitRate(options.max_translation_velocity,
                           options.max_translation_acceleration,
                           options.max_translation_jerk,
                           options.max_rotation_velocity,
                           options.max_rotation_acceleration,
                           options.max_rotation_jerk,
                           desired,
                           current,
                           velocity,
                           acceleration);
}

}  // namespace

int main() {
  ControllerOptions options;
  PoseMatrix current = identityPose();
  current[12] = 0.30;
  std::array<double, 6> velocity{};
  std::array<double, 6> acceleration{};
  velocity[0] = 0.01;

  LoopCore hold_core(std::chrono::milliseconds(100));
  hold_core.initialize(current);
  const auto hold_command = rateLimitCartesianCommand(
      options, hold_core, current, velocity, acceleration);
  assert(hold_command == expected(options, current, current, velocity, acceleration));

  PoseMatrix target = current;
  target[12] = 0.32;
  TargetMailbox mailbox;
  mailbox.publish(target, 1'000'000'000);
  LoopCore active_core(std::chrono::milliseconds(100));
  active_core.initialize(current);
  assert(active_core.accept(*mailbox.tryRead()));
  const auto active_command = rateLimitCartesianCommand(
      options, active_core, current, velocity, acceleration);
  assert(active_command == expected(options, target, current, velocity, acceleration));
  return 0;
}
```

Append the test target to `CMakeLists.txt`:

```cmake
add_executable(test_franka_command
  cpp/tests/test_franka_command.cpp
  cpp/src/franka_bridge.cpp
  cpp/src/loop_core.cpp)
target_include_directories(test_franka_command PRIVATE cpp/include)
target_link_libraries(test_franka_command PRIVATE Franka::Franka Threads::Threads)
target_compile_options(test_franka_command PRIVATE -UNDEBUG)
add_test(NAME franka_command COMMAND test_franka_command)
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

Expected: compilation fails because `rateLimitCartesianCommand` has not been declared or defined.

- [ ] **Step 3: Declare the paired-input helper**

Add after `ControllerOptions` in `cpp/include/franka_xr_teleop/franka_bridge.hpp`:

```cpp
PoseMatrix rateLimitCartesianCommand(
    const ControllerOptions& options,
    const LoopCore& core,
    const PoseMatrix& current_commanded_pose,
    const std::array<double, 6>& current_commanded_velocity,
    const std::array<double, 6>& current_commanded_acceleration);
```

- [ ] **Step 4: Implement zero-twist HOLD in the helper**

Add in `cpp/src/franka_bridge.cpp` after the anonymous namespace:

```cpp
PoseMatrix rateLimitCartesianCommand(
    const ControllerOptions& options,
    const LoopCore& core,
    const PoseMatrix& current_commanded_pose,
    const std::array<double, 6>& current_commanded_velocity,
    const std::array<double, 6>& current_commanded_acceleration) {
  return franka::limitRate(options.max_translation_velocity,
                           options.max_translation_acceleration,
                           options.max_translation_jerk,
                           options.max_rotation_velocity,
                           options.max_rotation_acceleration,
                           options.max_rotation_jerk,
                           core.desiredPose(current_commanded_pose),
                           current_commanded_pose,
                           current_commanded_velocity,
                           current_commanded_acceleration);
}
```

The HOLD branch of `LoopCore::desiredPose()` returns `current_commanded_pose`, so desired and previous poses are identical and the requested twist is zero. ACTIVE still returns `core.target()`.

- [ ] **Step 5: Replace the worker's inline rate-limit call**

Replace the existing `franka::limitRate(...)` block in `CartesianPoseJointImpedance::run()` with:

```cpp
const PoseMatrix command = rateLimitCartesianCommand(options_,
                                                     core,
                                                     robot_state.O_T_EE_c,
                                                     robot_state.O_dP_EE_c,
                                                     robot_state.O_ddP_EE_c);
```

Keep `last_applied = command` after `writeOnce()`, but do not pass `last_applied` into HOLD target selection.

- [ ] **Step 6: Build and verify GREEN**

Run:

```bash
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

Expected: both `loop_core` and `franka_command` pass.

- [ ] **Step 7: Commit the focused fix**

```bash
git add CMakeLists.txt \
  cpp/include/franka_xr_teleop/franka_bridge.hpp \
  cpp/src/franka_bridge.cpp \
  cpp/tests/test_franka_command.cpp
git commit -m "fix: request zero twist during Cartesian hold"
```

### Task 2: Verify the rebuilt runtime artifact

**Files:**
- No additional production files.
- Verify: `python/franka_xr_teleop/_franka_bridge.cpython-313-x86_64-linux-gnu.so`

**Interfaces:**
- Consumes: the C++ helper and pybind module rebuilt by Task 1.
- Produces: a locally rebuilt extension ready for operator-led HOLD testing.

- [ ] **Step 1: Run focused non-hardware verification**

Run:

```bash
ctest --test-dir build --output-on-failure
scripts/run_in_teleop_env.sh -m pytest \
  tests/test_franka_bridge_api.py \
  tests/test_supervisor.py -q
scripts/run_in_teleop_env.sh -m franka_xr_teleop \
  --dry-run \
  --ticks 300 \
  --config config/first-motion.yaml
git diff --check
```

Expected: CTest reports two passing tests; focused pytest and dry-run exit 0; `git diff --check` prints nothing.

- [ ] **Step 2: Confirm the extension and protected config files**

Run:

```bash
ls -l python/franka_xr_teleop/_franka_bridge.cpython-313-x86_64-linux-gnu.so
git status --short
```

Expected: the extension exists. Git status shows only the user's pre-existing modifications to `config/default.yaml` and `config/first-motion.yaml`; the ignored binary need not appear.

- [ ] **Step 3: Hand off the single-variable hardware acceptance test**

Do not run hardware from the implementation session. Tell the operator to verify, in order:

1. Startup HOLD for 10 seconds with Grip released: no sustained motion or vibration.
2. One small single-axis movement with Grip held.
3. Full Grip release: controlled deceleration, then no drift or sustained vibration.
4. Stop immediately on any repeated vibration or libfranka FAULT; do not recover automatically.
