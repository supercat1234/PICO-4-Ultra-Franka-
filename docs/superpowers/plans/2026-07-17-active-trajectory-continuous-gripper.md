# ACTIVE Trajectory and Continuous Gripper Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make Cartesian ACTIVE/HOLD commands settle and map PICO Trigger continuously to Franka Hand width.

**Architecture:** Advance a monotonic speed-bounded Cartesian generator pose in the official libfranka 1 kHz callback, with a fixed HOLD latch, then use libfranka's built-in low-pass and rate limiter. Send normalized continuous gripper closure through a latest-target mailbox.

**Tech Stack:** C++17, libfranka 0.21.2, pybind11, Python 3, pytest, CMake/CTest.

## Global Constraints

- Keep Cartesian pose control with joint impedance; do not introduce velocity or torque control.
- Keep `xr_stale -> HOLD` and do not add automatic Franka recovery.
- Do not change the LeRobot action layout.
- Do not create commits, branches, or worktrees.

---

### Task 1: Fixed HOLD and single 1 kHz arm smoothing chain

**Files:**
- Modify: `cpp/include/franka_xr_teleop/franka_bridge.hpp`
- Modify: `cpp/src/franka_bridge.cpp`
- Modify: `cpp/src/bindings.cpp`
- Modify: `python/franka_xr_teleop/franka_bridge.py`
- Modify: `python/franka_xr_teleop/config.py`
- Modify: `python/franka_xr_teleop/cli.py`
- Test: `cpp/tests/test_franka_command.cpp`
- Test: `tests/test_franka_bridge_api.py`
- Test: `tests/test_config.py`

- [ ] Replace the one-cycle command test with a failing multi-cycle test that calls `slewCartesianPose(options, target, previous)` for at least 2,000 cycles and requires every translation step to be in `[0, 0.08 * 0.001]`, never cross the target, and settle exactly at it.
- [ ] Add the equivalent shortest-path rotation assertions with a `0.10 * 0.001 rad` per-cycle bound.
- [ ] Build and verify RED because `slewCartesianPose` does not exist and the live path still calls custom `franka::limitRate()`.
- [ ] Implement translation norm clamping and shortest-path angle clamping from the previous generator pose; snap to the target when the remaining distance/angle is below one step.
- [ ] In ACTIVE, advance the persistent generator pose; on the ACTIVE-to-HOLD transition, reset it once to the latched `O_T_EE_c`.
- [ ] Call `robot.control(callback, kJointImpedance, true, cartesian_filter_cutoff_hz)` and remove custom low-speed `franka::limitRate()`/manual low-pass from the live command path.
- [ ] Rebuild and run CTest, then retain the existing Python state and diagnostic tests.

### Task 2: Continuous latest-target gripper

**Files:**
- Modify: `python/franka_xr_teleop/models.py`
- Modify: `python/franka_xr_teleop/state_machine.py`
- Modify: `python/franka_xr_teleop/gripper.py`
- Modify: `python/franka_xr_teleop/supervisor.py`
- Modify: `python/franka_xr_teleop/cli.py`
- Test: `tests/test_state_machine.py`
- Test: `tests/test_gripper.py`
- Test: `tests/test_supervisor.py`

- [ ] Add failing tests for Trigger values `0, .25, .5, .75, 1`, meter-width mapping, 1 mm suppression, and overwrite of a waiting target.
- [ ] Run the focused tests and verify the expected failures.
- [ ] Replace binary gripper commands with optional normalized closure targets.
- [ ] Replace the FIFO with a condition-variable latest-target mailbox and use `move(width, speed)`.
- [ ] Run focused tests and verify continuous LeRobot target-width recording.

### Task 3: Diagnostics and verification

**Files:**
- Modify: `python/franka_xr_teleop/supervisor.py`
- Modify: `python/franka_xr_teleop/cli.py`
- Modify: `docs/hardware-acceptance.md`

- [ ] Add optional one-Hz control JSON output and document the staged hardware command.
- [ ] Run the full pytest suite, CTest suite, native build, and dry-run.
- [ ] Report only offline verification; require user hardware acceptance before claiming oscillation fixed.
