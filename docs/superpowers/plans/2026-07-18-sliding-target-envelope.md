# Sliding Target Envelope Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fixed Grip-capture translation envelope with a spherical envelope centered on the current measured Franka end-effector, allowing continuous commanded travel while limiting target lead.

**Architecture:** `RelativePoseMapper` continues to produce the absolute pose requested from the Grip capture reference. `SafetyLimiter` validates XR jumps, then projects requested translation into a sphere centered on the current measured robot pose. The state machine passes the measured pose every tick and no longer rewrites the XR translation reference when projection occurs.

**Tech Stack:** Python 3.11, NumPy, SciPy Rotation, pytest, existing pybind11/libfranka bridge.

## Global Constraints

- Set only `control.activation_envelope_m` in `config/first-motion.yaml` from `0.15` to `0.2`; preserve every other user-tuned value.
- Keep raw XR translation and rotation jump rejection unchanged.
- Keep the C++ 1 kHz velocity, acceleration, jerk and Cartesian filtering logic unchanged.
- Do not perform Git commits or branch operations.

---

### Task 1: Spherical measured-pose envelope

**Files:**
- Modify: `tests/test_safety.py`
- Modify: `python/franka_xr_teleop/safety.py`

**Interfaces:**
- Consumes: `SafetyLimiter.limit(envelope_center, requested, *, raw_previous_xr, raw_current_xr)` with homogeneous transforms.
- Produces: a copy of `requested` whose translation is unchanged when within the radius, otherwise projected to exactly `activation_envelope_m` from `envelope_center`; requested orientation remains unchanged.

- [ ] **Step 1: Write failing projection tests**

Replace the per-axis clamp expectation with a diagonal request whose resulting Euclidean offset must have norm `0.2`. Add a nonzero measured-center case to prove the sphere follows the supplied center.

- [ ] **Step 2: Verify the focused safety tests fail**

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_safety.py -q
```

Expected: the old per-axis clamp returns a vector with norm greater than the configured radius.

- [ ] **Step 3: Implement vector projection**

Compute `offset = requested_position - center_position`. When `norm(offset) > activation_envelope_m`, set translation to `center_position + offset * activation_envelope_m / norm(offset)`. Do not alter jump checks or orientation.

- [ ] **Step 4: Verify safety tests pass**

Run the command from Step 2 and require zero failures.

### Task 2: Continuous sliding behavior

**Files:**
- Modify: `tests/test_state_machine.py`
- Modify: `python/franka_xr_teleop/state_machine.py`
- Modify: `python/franka_xr_teleop/geometry.py`
- Modify: `tests/test_geometry.py`

**Interfaces:**
- Consumes: the new measured-center semantics from Task 1.
- Produces: `TeleopStateMachine._update_pose()` passes `measured_robot_pose` as the envelope center on every tick and preserves the original Grip mapping reference after projection.

- [ ] **Step 1: Write a failing continuous-progress test**

Capture at zero, hold the XR request at `x=0.5`, and provide measured robot X positions `0.0`, `0.1`, `0.2`, `0.3`. With a `0.2 m` envelope, assert safe target X progresses as `0.2`, `0.3`, `0.4`, then `0.5` without additional hand movement or Grip cycling.

- [ ] **Step 2: Verify the state-machine test fails**

```bash
scripts/run_in_teleop_env.sh -m pytest tests/test_state_machine.py -q
```

Expected: the old fixed-reference limiter and anti-windup alignment leave the target at the original boundary.

- [ ] **Step 3: Implement measured-center flow**

Pass `measured_robot_pose` to `SafetyLimiter.limit()` during ACTIVE updates. Remove the post-limit `align_translation_reference()` call and remove the now-unused mapper method and its unit test.

- [ ] **Step 4: Verify focused state and geometry tests pass**

```bash
scripts/run_in_teleop_env.sh -m pytest \
  tests/test_state_machine.py tests/test_geometry.py -q
```

Expected: zero failures.

### Task 3: Hardware configuration, diagnostics text and verification

**Files:**
- Modify: `config/first-motion.yaml`
- Modify: `README.md`
- Modify: `docs/hardware-acceptance.md`
- Test: all `tests/`

**Interfaces:**
- Consumes: `control.activation_envelope_m` as the spherical target-lead radius.
- Produces: first-motion target lead of `0.2 m` and operator documentation that explains sliding behavior and XR jump pauses.

- [ ] **Step 1: Change the authorized configuration field**

Change only `activation_envelope_m: 0.15` to `activation_envelope_m: 0.2` in `config/first-motion.yaml`.

- [ ] **Step 2: Update current operator documentation**

Explain that `activation_envelope_m` bounds three-dimensional target lead from the current measured EE, no longer total travel from the Grip capture point. State that `xr_tracking_jump` still discards an impossible tracking jump and recaptures safely.

- [ ] **Step 3: Run the full Python test suite**

```bash
scripts/run_in_teleop_env.sh -m pytest -q
```

Expected: all tests pass with exit code 0.

- [ ] **Step 4: Verify the protected configuration diff**

Inspect the `config/first-motion.yaml` diff and verify the only change made by this task is `activation_envelope_m: 0.2`.
