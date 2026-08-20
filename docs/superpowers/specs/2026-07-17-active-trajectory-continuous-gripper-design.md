# ACTIVE Trajectory and Continuous Gripper Design

## Scope

Fix the two locally owned behaviors observed in hardware testing:

- ACTIVE Cartesian commands excite persistent motion and HOLD does not settle;
- the continuous PICO Trigger value is reduced to binary Franka Hand commands.

PICO sleep remains an upstream device setting. `xr_stale -> HOLD` is retained.

## Arm command path

Keep Cartesian pose motion generation with Franka joint impedance. Replace the external
`readOnce/writeOnce` loop with `franka::Robot::control()` so command generation and robot state
updates share the official 1 kHz callback lifecycle.

Hardware diagnostics showed that the earlier custom low-speed `franka::limitRate()` chain is not a
stable online position trajectory generator. The validated PICO target moved gradually while
`O_T_EE_c` repeatedly crossed it and reversed. Joint stiffness is therefore outside this fix.

Within the callback, use exactly one trajectory chain:

1. read the latest 30 Hz validated Cartesian goal;
2. advance a persistent Cartesian generator pose monotonically toward that goal, with translation
   bounded to `0.08 m/s` and rotation bounded to `0.10 rad/s`;
3. never cross the target on either translation or shortest-path rotation;
4. return the generator pose and enable libfranka's built-in rate limiter and 10 Hz low-pass filter.

Remove custom low-speed `franka::limitRate()` from the live path. When ACTIVE changes to HOLD,
latch `O_T_EE_c` once and reset the generator pose to it. Repeated HOLD messages must not move the
latched target. Libfranka owns the final acceleration/jerk-safe settling.

## Gripper command path

Carry Trigger as a normalized closure target in `ControlDecision`: `0.0` is fully open and `1.0`
is fully closed. `GripperWorker` maps it to
`target_width = max_width * (1.0 - trigger)` and calls `move()`.

Because `move()` blocks, replace the FIFO command queue with a single latest-target mailbox. A new
Trigger target overwrites any target waiting behind the currently executing command. Ignore width
changes below 1 mm.

The LeRobot action schema remains unchanged: action element 7 is the accepted target width in
meters.

## Diagnostics and acceptance

An optional low-frequency control diagnostic prints mode, Trigger/Grip, validated target,
`O_T_EE_c`, and commanded Cartesian velocity. Offline tests verify command selection, fixed HOLD,
continuous width mapping, latest-target overwrite, and existing data recording semantics.

Automated C++ tests run the generator for thousands of cycles and require monotonic convergence,
per-cycle speed bounds, no overshoot, and a stationary result after reaching HOLD. Hardware
acceptance remains the authority for oscillation: stationary HOLD, stationary ACTIVE,
one-axis motion, then Grip release. Any persistent motion stops the test.
