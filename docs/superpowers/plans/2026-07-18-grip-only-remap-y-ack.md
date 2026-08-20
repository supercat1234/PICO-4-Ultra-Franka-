# Grip-Only Remap and `y` Acknowledgement Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove A-button mapping recapture and require lowercase `y` instead of `MOVE` to enable Franka motion.

**Architecture:** Keep A in the XR snapshot and diagnostics but remove it from teleoperation state transitions. Keep Grip rising as the only operator mapping-capture event. Change only the CLI acknowledgement token and current user-facing documentation.

**Tech Stack:** Python 3.11, pytest, XRoboToolkit SDK adapter, libfranka bridge.

## Global Constraints

- Do not modify `config/first-motion.yaml` or any motion parameter.
- Do not commit or perform Git version-management operations.
- Preserve XR-ready and released-Grip checks before motion acknowledgement.

---

### Task 1: Control and startup behavior

**Files:**
- Modify: `tests/test_state_machine.py`
- Modify: `tests/test_supervisor.py`
- Modify: `python/franka_xr_teleop/state_machine.py`
- Modify: `python/franka_xr_teleop/cli.py`

**Interfaces:**
- Consumes: `InputEvents.recapture`, retained for XR input diagnostics compatibility.
- Produces: `TeleopStateMachine.step()` ignores A; `require_move_acknowledgement()` accepts only lowercase `y`.

- [ ] **Step 1: Write failing behavior tests**

Add a state-machine test that presses A while ACTIVE after controller motion and asserts the target remains the same mapping result, with no `operator_a` capture source. Change acknowledgement tests so `MOVE` is rejected and `y` starts the bridge.

- [ ] **Step 2: Verify the tests fail for the expected old behavior**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest \
  tests/test_state_machine.py \
  tests/test_supervisor.py -q
```

Expected: failure because A currently recaptures and `MOVE` is currently the accepted token.

- [ ] **Step 3: Implement the minimal behavior changes**

Delete the ACTIVE A-recapture branch from `TeleopStateMachine.step()`. Change the CLI prompt, comparison and rejection text from `MOVE` to lowercase `y`; do not change XR readiness or bridge startup ordering.

- [ ] **Step 4: Verify focused tests pass**

Run the focused pytest command from Step 2 and require zero failures.

### Task 2: Current documentation and full verification

**Files:**
- Modify: `README.md`
- Modify: `docs/hardware-acceptance.md`
- Test: all files under `tests/`

**Interfaces:**
- Consumes: behavior established in Task 1.
- Produces: current operator instructions matching the implemented buttons and acknowledgement token.

- [ ] **Step 1: Update current instructions**

Document A as diagnostic-only/no control action, Grip rising as the only remapping operation, and lowercase `y` as the startup confirmation. Do not rewrite historical design/plan documents.

- [ ] **Step 2: Run full verification**

```bash
scripts/run_in_teleop_env.sh -m pytest -q
```

Expected: all tests pass with exit code 0.

- [ ] **Step 3: Confirm protected configuration is untouched by this task**

Inspect `config/first-motion.yaml` without editing it and report that no task edit targeted the file.
