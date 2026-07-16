# Cartesian HOLD 连续性修复设计

日期：2026-07-16

状态：已批准

## 问题与根因

实机在输入 `MOVE` 后、尚未按下 Grip 时立即触发：

```text
cartesian_motion_generator_acceleration_discontinuity
```

Franka 的 Execution mode 正确。故障发生在 PICO 目标进入控制以前，排除坐标映射和 `first-motion.yaml` 速度参数。

C++ bridge 当前只在 `LoopCore::active()` 时调用 `franka::limitRate()`。启动和 HOLD 时直接重复发送 `last_applied`。如果 `RobotState::O_dP_EE_c` 或 `O_ddP_EE_c` 非零，这相当于要求控制器在一个 1 ms 周期内把速度截断到零，产生 Franka 检测到的 Cartesian jerk 不连续。

## 修复

每个 1 kHz 周期都调用同一个 Cartesian pose rate limiter：

- ACTIVE 的期望位姿为最新安全 PICO 目标。
- 启动、Grip 松开、XR 超时和普通 HOLD 的期望位姿为 `last_applied`。
- rate limiter 始终使用当前 `O_T_EE_c`、`O_dP_EE_c` 和 `O_ddP_EE_c`，让残余速度和加速度连续衰减。
- `last_applied` 每周期更新为实际限速后的命令。

不修改 libfranka、控制模式、限速参数、PICO 映射、LeRobot schema 或自动错误恢复策略。

## 故障退出

`TeleopSupervisor.run()` 在第一次进入 `FAULT` 后立即结束循环，不再为剩余 tick 重复打印同一个 libfranka 错误。现有 `hold()`、`request_stop()` 和数据清理仍执行。

## 最小验证

- 一个 C++ 回归测试验证 HOLD 选择 `last_applied`，ACTIVE 选择安全目标。
- 一个 Python 回归测试验证 worker error 只产生一次 FAULT 并立即退出。
- 完成一次 C++ 构建/CTest、一次全量 pytest、Ruff 和 300 tick dry-run。
- 不运行实机；最终由操作者在恢复 Franka 后先验证 10 秒 Grip 松开的 HOLD，再验证低速 Grip 运动。
