# Grip 单一重映射与 `y` 启动确认设计

## 目标

- 只有右手 Grip 从松开变为按下时，才重新捕获当前 PICO 手柄位姿和当前 Franka 末端位姿作为相对映射原点。
- A 键不再参与控制状态机，避免与 Grip 重映射重复；SDK 仍读取并在诊断中显示 A，便于验证硬件输入。
- Franka 启动确认由字面量 `MOVE` 改为小写字面量 `y`。其他输入取消启动。

## 保持不变

- 启动前仍必须先收到有效 XR 帧，并确认 Grip 已松开。
- 物理停止装置警告、Franka 就绪检查、Grip 松开 HOLD、B 数据录制、Trigger 夹爪控制和右摇杆点击中止均保持不变。
- 不修改 `config/first-motion.yaml` 或任何速度、加速度、滤波参数。

## 实现范围

1. 删除 `TeleopStateMachine` 中 A 上升沿触发 `_capture()` 的分支。
2. 保留 `XrSnapshot.a`、SDK getter 和诊断字段，但文档将 A 标为“无控制作用/仅诊断”。
3. 将启动提示、确认判断和失败提示从 `MOVE` 改为 `y`。
4. 更新相关自动测试、README 与硬件验收说明；历史设计与实施记录不回写。

## 验证

- A 在 ACTIVE 状态变化时不改变映射目标，也不产生 `operator_a` 重捕获事件。
- Grip 再次按下仍产生 `grip_press` 重捕获事件，并以当前手柄/末端位姿作为新原点。
- 只有输入 `y` 才调用 `bridge.start()`；`Y`、`MOVE` 和其他输入均不启动。
- 完整 Python 测试通过。
