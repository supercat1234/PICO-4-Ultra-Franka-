# PICO–Franka Cartesian Pose Teleoperation Stability Design

## Goal

Eliminate persistent arm oscillation in both ACTIVE and HOLD while retaining the same low-level control mode proven stable by `pylibfranka/examples/cartesian_pose_example.py`:

- Cartesian pose motion generation;
- Franka internal joint-impedance controller;
- 1 kHz libfranka read/write loop.

This change does not switch to custom torque control and does not address XR-to-robot axis calibration.

## Root-cause model

The stable pylibfranka example generates one continuous analytic Cartesian trajectory directly in its 1 kHz loop. The current teleoperation pipeline instead creates a stateful derivative-limited target at 30 Hz in Python and rate-limits that changing target again at 1 kHz in C++. ACTIVE also follows small PICO pose changes even when the controller appears stationary.

The resulting cascade has two independent trajectory states and can continually chase XR noise. HOLD was separately changed to request zero commanded twist, but that does not stabilize ACTIVE input.

## Selected architecture

Keep `startCartesianPoseControl(kJointImpedance)` and the external 1 kHz read/write loop.

The command path becomes:

```text
PICO pose at 30 Hz
  -> relative capture on Grip rising edge
  -> XR pose stabilizer (deadband and low-pass filtering)
  -> axis mapping and activation-envelope/jump validation
  -> latest-goal mailbox
  -> one 1 kHz libfranka Cartesian rate limiter
  -> franka::CartesianPose
```

Python will no longer generate velocity-, acceleration-, or jerk-limited Cartesian reference trajectories. Those motion derivatives are owned only by the C++ 1 kHz loop.

## Python changes

Introduce a resettable XR pose stabilizer before relative pose mapping:

- reset it when Grip activates or tracking is re-captured;
- suppress translation changes inside a configurable raw-XR deadband;
- suppress rotation changes inside a configurable angular deadband;
- apply a configurable first-order low-pass filter outside the deadband;
- preserve a valid unit quaternion/rotation matrix.

Refactor `SafetyLimiter` so that it retains:

- finite homogeneous-transform validation;
- raw XR translation/rotation jump rejection;
- activation-envelope clamping.

Remove its 30 Hz velocity, acceleration and jerk state. Existing C++ limits remain the sole motion-rate limits.

## C++ and libfranka changes

Retain the current active-control API and controller mode. At each 1 kHz cycle:

- ACTIVE: rate-limit from `robot_state.O_T_EE_c`, `O_dP_EE_c` and `O_ddP_EE_c` toward the latest validated goal;
- HOLD: request zero twist by using the current commanded pose as the desired pose, allowing the same limiter to remove residual commanded velocity;
- STOP: finish with the last pose actually written.

Before starting the control loop, set the same collision thresholds used by `cartesian_pose_example.py`. Do not add automatic error recovery.

## Initial parameters

Use conservative first-motion values:

- maximum translation velocity: `0.03 m/s`;
- maximum rotation velocity: `0.10 rad/s`;
- raw XR translation deadband: `0.002 m`;
- raw XR rotation deadband: `1 degree`;
- XR low-pass coefficient: configurable, initial value `0.25` where `1.0` means no smoothing.

The existing acceleration and jerk limits remain in the C++ controller. These initial values are acceptance-test settings, not final teleoperation tuning.

## Data recording

The LeRobot `action` remains the validated Cartesian goal plus gripper target. The exact pose written by the 1 kHz bridge is exposed separately as a diagnostic commanded pose so target tracking and later tuning can be evaluated without changing the dataset action definition.

## Failure behavior

- Stale or inconsistent XR input enters HOLD.
- A raw tracking jump enters HOLD and requires Grip re-activation.
- A libfranka exception enters FAULT and stops the control worker.
- No automatic Franka error recovery is performed.

## Tests and hardware acceptance

Automated tests cover:

- stabilizer deadband, low-pass behavior, reset and rotation validity;
- safety validation/envelope behavior without the removed Python derivative state;
- ACTIVE and HOLD 1 kHz command selection;
- configuration parsing and bridge state exposure;
- supervisor recording semantics.

Hardware acceptance is staged:

1. Start in HOLD without touching Grip: no persistent motion for 10 seconds.
2. Hold Grip without moving the controller: no persistent motion for 10 seconds.
3. Move only one controller axis slowly, then release Grip: corresponding robot motion is smooth and stops after bounded deceleration.
4. Repeat one axis at a time before calibrating `xr_to_robot`.

