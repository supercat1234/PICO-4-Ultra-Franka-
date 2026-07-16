# Cartesian 零速度 HOLD 修复设计

日期：2026-07-16

状态：已批准，待实现

## 问题与实机证据

此前为修复启动阶段的
`cartesian_motion_generator_acceleration_discontinuity`，C++ bridge 改为在
ACTIVE 和 HOLD 中都调用 `franka::limitRate()`。实机随后确认：

- Grip 按住且手柄静止时，机械臂持续振荡；
- Grip 完全松开后，振荡仍持续到 30 秒程序结束；
- 没有新的 libfranka FAULT。

因此持续振荡不可能只由 XR 位姿噪声造成，HOLD 控制路径本身未能把命令速度降到零。

## 根因

当前 HOLD 调用等价于：

```cpp
franka::limitRate(
    /* desired */ last_applied,
    /* previous */ robot_state.O_T_EE_c,
    robot_state.O_dP_EE_c,
    robot_state.O_ddP_EE_c);
```

`last_applied` 是 bridge 上一周期写出的命令，`O_T_EE_c` 是本周期机器人状态中的当前命令。
两者可能相差一个 1 kHz 控制周期。因此 HOLD 中的期望位移差并非零，限幅器会把残余运动继续带入下一周期；随后 `last_applied` 又更新为新输出，使 HOLD 目标持续移动，无法形成稳定停止状态。

直接恢复到旧实现也不可接受：旧实现跳过 HOLD 限幅并立即重复一个固定命令，已经在实机触发 Cartesian acceleration discontinuity。

## 选择的修复

HOLD 时把 `robot_state.O_T_EE_c` 同时用作期望位姿和限幅器的上一命令位姿：

```cpp
const PoseMatrix& desired =
    core.active() ? core.target() : robot_state.O_T_EE_c;

const PoseMatrix command = franka::limitRate(
    /* configured limits */,
    desired,
    robot_state.O_T_EE_c,
    robot_state.O_dP_EE_c,
    robot_state.O_ddP_EE_c);
```

HOLD 时期望位移差为零，即期望 Cartesian twist 为零。`franka::limitRate()` 继续使用当前命令速度和加速度，在 1 kHz 循环中受限减速。停止位置允许随制动过程前移少量；速度和加速度归零后，命令位姿不再漂移。

ACTIVE 仍使用 Python supervisor 发布的安全 PICO 目标。`last_applied` 只保留实际输出，供下一次写入和正常退出使用，不再决定 HOLD 目标。

## 范围

本次只修复 C++ Cartesian HOLD 目标选择：

- 不改变 libfranka CartesianPose + JointImpedance 控制模式；
- 不改变 PICO 坐标映射、Grip/A/B/Trigger 语义；
- 不改变 Python 安全限幅器、LeRobot schema 或采集频率；
- 不增加自动 Franka 错误恢复；
- 不修改用户当前未提交的 `config/default.yaml` 和 `config/first-motion.yaml`。

ACTIVE 阶段剩余的方向映射、XR 噪声和 Python 限幅行为，在 HOLD 稳定后分别验证，不与本次修复混合。

## 回归验证

修改现有 C++ 回归测试，验证：

1. ACTIVE 选择 mailbox 中最新目标；
2. HOLD 选择调用者传入的当前 `O_T_EE_c`，即使它与 `last_applied` 不同；
3. 每个周期仍通过 `franka::limitRate()`，不恢复直接截断命令的旧路径；
4. CMake 构建和 CTest 通过；
5. 运行与 bridge/supervisor 相关的最小 Python 测试，确认接口未回归。

离线验证只能证明目标选择和控制连续性逻辑。机械臂是否停止振荡必须由操作者在现场确认。

## 实机验收顺序

修复并重新编译后，只进行单变量 HOLD 验收：

1. 清空工作空间，物理停止装置保持可及；
2. 启动控制后不按 Grip，观察 10 秒，机械臂不得持续移动或振荡；
3. 按 Grip，只做一次小幅、低速的单轴平移；
4. 完全松开 Grip；
5. 允许短暂的受限制动，但振荡不得持续，停止后位姿不得继续漂移；
6. 若出现任何持续振荡或 libfranka FAULT，立即停止测试，不自动恢复。

通过 HOLD 验收后，才继续处理 ACTIVE 静止噪声、三轴方向和数据采集。
