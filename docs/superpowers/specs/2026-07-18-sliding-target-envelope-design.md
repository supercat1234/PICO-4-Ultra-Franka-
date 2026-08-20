# Franka 连续滑动目标包络设计

## 问题证据

实机日志中，最后一次 XR 跳变重捕获后的 Franka 末端 X 约为 `0.2536 m`。当前固定包络为 `0.15 m`，因此目标 X 连续固定在 `0.403632694... m`；同期手柄前后轴仍持续变化。这证明前后不响应来自固定捕获点包络钳位，而不是 XR 轴映射或 libfranka 执行失败。

日志另有四次 `xr_tracking_jump`，最大原始位置跳变约 `0.864 m`。该保护继续保留；软件不能把追踪坐标跳变解释为操作者意图。

## 目标行为

- `activation_envelope_m` 改为目标相对当前实测 Franka 末端位置的最大三维欧氏距离。
- `config/first-motion.yaml` 中该值设为 `0.2`，表示目标最多领先实测末端 `0.2 m`。
- 当手柄目标较远时，安全目标位于以当前实测末端为球心、半径 `0.2 m` 的边界；机械臂追上后球心移动，安全目标继续向手柄目标前进。
- Grip 捕获点仍定义 XR 相对位姿映射原点，不随包络触边而改变。

## 数据流

1. `RelativePoseMapper` 根据 Grip 捕获参考生成绝对请求目标 `requested`。
2. `SafetyLimiter` 先检查相邻原始 XR 位姿跳变。
3. `SafetyLimiter` 使用本周期 `measured_robot_pose` 作为滑动包络中心，将 `requested` 的平移向量按欧氏范数投影到半径 `activation_envelope_m` 内；姿态不在此层修改。
4. 状态机不再在包络触边后调用 `align_translation_reference()`，从而保留远端请求；随着实测末端追上，请求目标可以连续推进。
5. C++ 1 kHz 控制桥继续负责速度、加速度、jerk 与滤波限制。

## 故障处理

- 原始 XR 单帧平移或旋转跳变仍触发 `xr_tracking_jump` 并在当前实测末端重新捕获，避免追踪跳变成为远距离指令。
- XR stale、Grip HOLD、libfranka FAULT 和物理停止逻辑不变。

## 验证

- 请求目标在包络内时保持不变。
- 请求目标超过包络时，目标与实测末端的欧氏距离等于配置半径，而不是逐轴钳位。
- 手柄保持远端不动、实测末端逐步追上时，安全目标随实测位置连续前移，最终到达原始请求目标。
- 反向移动立即生效，不需要先消除隐藏超程。
- `first-motion.yaml` 除 `activation_envelope_m: 0.2` 外不改变其他参数。
