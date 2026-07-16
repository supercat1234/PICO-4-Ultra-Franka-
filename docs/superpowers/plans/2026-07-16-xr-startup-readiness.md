# XR Startup Readiness Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ensure XR is live and the right Grip is released before Franka control can start, accept normal duplicate XR polls in diagnostics, and add the missing conservative first-motion configuration.

**Architecture:** Add a small, hardware-independent readiness helper beside `XrReader`, then call it before constructing or starting `NativeFrankaBridge`. Keep the 100-frame diagnostic separate but make it count only unique advancing source frames. Store all first-motion limits in a standalone YAML file so no merge with the operator's locally edited default config is required.

**Tech Stack:** Python 3.13, pytest, PyYAML, Ruff, existing XRoboToolkit Pybind adapter and libfranka bridge.

## Global Constraints

- Do not issue real Franka or gripper commands during automated verification.
- Do not modify or commit the operator's existing `config/default.yaml` changes.
- XR readiness timeout is 5 seconds.
- Motion remains disabled until `grip <= grip_off` and the operator types literal `MOVE`.
- `config/first-motion.yaml` uses `position_scale=0.2`, `rotation_scale=0.05`, `max_translation_velocity=0.02`, `max_rotation_velocity=0.05`, and `activation_envelope_m=0.05`.

---

### Task 1: Add the standalone first-motion configuration

**Files:**
- Create: `config/first-motion.yaml`
- Modify: `tests/test_config.py`

**Interfaces:**
- Consumes: `load_config(path: Path) -> AppConfig`.
- Produces: a complete conservative YAML configuration loadable without merging another file.

- [ ] **Step 1: Write the failing configuration test**

```python
def test_first_motion_config_has_conservative_limits():
    cfg = load_config(Path("config/first-motion.yaml"))
    assert cfg.control.position_scale == pytest.approx(0.2)
    assert cfg.control.rotation_scale == pytest.approx(0.05)
    assert cfg.control.max_translation_velocity == pytest.approx(0.02)
    assert cfg.control.max_rotation_velocity == pytest.approx(0.05)
    assert cfg.control.activation_envelope_m == pytest.approx(0.05)
```

- [ ] **Step 2: Run the test and verify RED**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_config.py::test_first_motion_config_has_conservative_limits -q`

Expected: FAIL with `FileNotFoundError` for `config/first-motion.yaml`.

- [ ] **Step 3: Create the complete YAML**

```yaml
control:
  rate_hz: 30
  xr_to_robot:
    - [0, 0, -1]
    - [-1, 0, 0]
    - [0, 1, 0]
  position_scale: 0.2
  rotation_scale: 0.05
  max_translation_velocity: 0.02
  max_rotation_velocity: 0.05
  max_translation_acceleration: 0.2
  max_rotation_acceleration: 1.0
  max_translation_jerk: 1.0
  max_rotation_jerk: 5.0
  activation_envelope_m: 0.05
  jump_translation_m: 0.05
  jump_rotation_rad: 0.3490658503988659
xr:
  snapshot_retries: 3
  stale_timeout_ms: 100
  grip_on: 0.90
  grip_off: 0.80
dataset:
  lerobot_version: "0.6.0"
```

- [ ] **Step 4: Run the focused test and verify GREEN**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_config.py::test_first_motion_config_has_conservative_limits -q`

Expected: `1 passed`.

### Task 2: Gate Franka startup on XR readiness and released Grip

**Files:**
- Modify: `python/franka_xr_teleop/xr_input.py`
- Modify: `python/franka_xr_teleop/cli.py`
- Modify: `tests/test_xr_input.py`

**Interfaces:**
- Produces: `wait_for_xr_ready(reader, *, grip_off, timeout_s=5.0, poll_interval_s=0.01, monotonic=time.monotonic, sleep=time.sleep) -> XrSnapshot`.
- Produces: `enable_motion_after_xr_ready(reader, bridge, *, grip_off, input_fn=input, output_fn=print, timeout_s=5.0, monotonic=time.monotonic, sleep=time.sleep) -> bool`.
- Consumes: the same initialized `XrReader` in `_run_teleop`; `require_move_acknowledgement` remains the only function that calls `bridge.start()`.

- [ ] **Step 1: Write failing readiness tests**

```python
def test_wait_for_xr_ready_retries_until_valid_released_snapshot():
    reader = SequencedReader([XrSnapshotUnavailable("starting"), released_snapshot])
    clock = FakeSecondsClock()
    result = wait_for_xr_ready(
        reader, grip_off=0.8, timeout_s=5.0,
        monotonic=clock.monotonic, sleep=clock.sleep,
    )
    assert result is released_snapshot

def test_wait_for_xr_ready_times_out_if_grip_remains_pressed():
    reader = RepeatingReader(snapshot_with_grip_0_95)
    clock = FakeSecondsClock(step=1.0)
    with pytest.raises(XrStartupError, match="Release the right Grip"):
        wait_for_xr_ready(
            reader, grip_off=0.8, timeout_s=2.0,
            monotonic=clock.monotonic, sleep=clock.sleep,
        )
```

- [ ] **Step 2: Run the tests and verify RED**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_xr_input.py -q`

Expected: collection FAIL because `wait_for_xr_ready` and `XrStartupError` do not exist.

- [ ] **Step 3: Implement the minimal readiness helper**

Implement a loop that catches `XrSnapshotUnavailable`, waits by `poll_interval_s`, returns only a snapshot with `grip <= grip_off`, and raises `XrStartupError` at the deadline. Validate positive timeout and poll interval. If at least one valid frame was seen with Grip pressed, the timeout message must say `Release the right Grip before enabling motion`; otherwise it must say `No valid XR snapshot received within 5.0 seconds`.

- [ ] **Step 4: Run readiness tests and verify GREEN**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_xr_input.py -q`

Expected: all `tests/test_xr_input.py` tests pass.

- [ ] **Step 5: Add the tested readiness/acknowledgement coordinator**

```python
def test_xr_readiness_failure_does_not_start_bridge():
    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    output: list[str] = []
    clock = FakeSecondsClock()
    assert not enable_motion_after_xr_ready(
        AlwaysUnavailableReader(), bridge,
        grip_off=0.8, timeout_s=0.02,
        monotonic=clock.monotonic,
        sleep=clock.sleep, output_fn=output.append,
    )
    assert not bridge.started
    assert any("XR not ready" in line for line in output)

def test_released_xr_then_move_starts_bridge():
    bridge = FakeFrankaBridge(initial_pose=np.eye(4))
    assert enable_motion_after_xr_ready(
        RepeatingReader(released_snapshot), bridge,
        grip_off=0.8, input_fn=lambda _: "MOVE",
    )
    assert bridge.started
```

Implement the coordinator so it catches `XrStartupError`, emits `XR not ready; motion not enabled: <reason>`, returns `False`, and never reaches `require_move_acknowledgement` on failure.

- [ ] **Step 6: Reorder `_run_teleop` and run the CLI regression tests**

Initialize SDK and reader, call `enable_motion_after_xr_ready`, and only continue to Franka Hand, recorder, and supervisor after it returns true. Return exit code 2 otherwise. Pass the already-ready reader into `TeleopSupervisor`. Track SDK initialization so `finally` closes it only after successful initialization.

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_supervisor.py tests/test_xr_input.py -q`

Expected: both focused suites pass.

### Task 3: Count unique XR diagnostic frames

**Files:**
- Modify: `scripts/check_xr.py`
- Modify: `tests/test_check_environment.py`

**Interfaces:**
- Consumes: initialized `XrReader` and injectable `monotonic`/`sleep` functions.
- Produces: exactly `frame_count` JSON lines for unique strictly increasing source timestamps.

- [ ] **Step 1: Replace the old duplicate rejection test with RED tests**

```python
def test_xr_check_skips_duplicate_source_frames():
    sdk = AdvancingXrSdk([1, 1, 2, 3])
    lines: list[str] = []
    run_xr_check(sdk=sdk, frame_count=3, output=lines.append, sleep=lambda _: None)
    assert len(lines) == 3
    assert [json.loads(line)["source_timestamp_ns"] for line in lines] == [1, 2, 3]

def test_xr_check_rejects_backward_timestamp_and_still_closes():
    sdk = AdvancingXrSdk([2, 1])
    with pytest.raises(RuntimeError, match="moved backwards"):
        run_xr_check(sdk=sdk, frame_count=2, output=lambda _: None)
    assert sdk.close_calls == 1
```

- [ ] **Step 2: Run focused tests and verify RED**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_check_environment.py -q`

Expected: duplicate-frame test fails because the current implementation raises `did not advance`.

- [ ] **Step 3: Implement unique-frame polling**

Extend `run_check` with `timeout_s=5.0`, `poll_interval_s=0.01`, `monotonic=time.monotonic`, and `sleep=time.sleep`. Catch temporary `XrSnapshotUnavailable`, but surface its `XR source timestamp moved backwards` cause immediately. Skip equal snapshots, reset the progress deadline after each unique frame, and raise an explicit timeout if no unique frame arrives by the deadline. Keep SDK close in `finally`.

- [ ] **Step 4: Run focused tests and verify GREEN**

Run: `scripts/run_in_teleop_env.sh -m pytest tests/test_check_environment.py -q`

Expected: all diagnostic tests pass.

### Task 4: Document and verify the safe first-motion workflow

**Files:**
- Modify: `README.md`
- Modify: `docs/hardware-acceptance.md`

**Interfaces:**
- Consumes: `config/first-motion.yaml` and the new startup messages.
- Produces: one copyable first-motion command that explicitly selects the conservative config.

- [ ] **Step 1: Update the operator documentation**

Change the first real motion command to `--config config/first-motion.yaml`. State that the program waits for a valid XR frame and released Grip before displaying the `MOVE` prompt, and that `server connect` alone is insufficient without live device frames.

- [ ] **Step 2: Run full non-hardware verification**

Run:

```bash
scripts/run_in_teleop_env.sh -m pytest -q
scripts/run_in_teleop_env.sh -m ruff check python tests scripts
scripts/run_in_teleop_env.sh -m franka_xr_teleop --dry-run --ticks 300 --config config/first-motion.yaml
git diff --check
```

Expected: pytest and Ruff exit 0, dry-run exits 0 without hardware access, and `git diff --check` prints nothing.

- [ ] **Step 3: Review the final diff**

Confirm `config/default.yaml` is absent from the implementation diff, no command contacts real hardware, and every design requirement maps to a test or documentation change.
