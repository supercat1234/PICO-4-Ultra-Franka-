# XR 启动就绪与首次运动配置设计

日期：2026-07-16

状态：已批准

## 目标

消除实机遥操作启动时的竞态：XRoboToolkit SDK 尚未收到第一帧有效数据时，不得启动 Franka 控制桥。与此同时，提供独立的保守首次运动配置，并让 XR 只读诊断按“唯一递增帧”验收，避免把正常的重复轮询误判为时间戳故障。

## 根因

当前 `--teleop` 流程先要求操作者输入 `MOVE` 并启动 Franka bridge，之后才初始化 XR SDK。XR SDK 与 PC Service/PICO 的连接是异步的，因此 supervisor 可能在首个有效时间戳到达前连续读取三次零值，产生 `no consistent XR snapshot after 3 attempts` 并反复进入 HOLD。

重复的 XR 来源时间戳不是故障。应用轮询速度可能高于 XR 发布速度，同一来源帧会被读取多次；只有时间戳倒退、数据超时或在一组 getter 读取期间发生变化才代表异常。

## 启动顺序

实机 `--teleop` 固定使用以下顺序：

1. 创建并初始化 `XrSdkAdapter` 和 `XrReader`。
2. 最多等待 5 秒，直到 `XrReader` 返回第一帧有效、一致的快照。
3. 要求右 Grip 处于释放状态，即 `grip <= grip_off`。超时或 Grip 未释放都直接退出，且不启动 Franka bridge。
4. 显示物理停止装置警告，并要求操作者输入字面量 `MOVE`。
5. 只有确认成功后才启动 Franka bridge，然后初始化 Franka Hand、记录器和 supervisor。
6. supervisor 复用已经通过就绪检查的同一个 `XrReader`，不重新初始化 XR。

退出清理只关闭已经初始化的组件。就绪失败不会连接或启动机器人控制；控制运行期间现有 XR 超时 HOLD 和 Franka FAULT 规则保持不变。

## XR 只读诊断

`scripts/check_xr.py` 在 SDK 初始化后同样最多等待 5 秒获得首帧。它只输出并计数来源时间戳严格递增的唯一帧：

- 时间戳与上一帧相同：跳过并继续等待。
- 时间戳大于上一帧：输出并计数。
- 时间戳小于上一帧：立即报错。
- 5 秒内没有首帧，或后续 5 秒内没有新帧：报出明确的超时错误。

默认验收仍为 100 个唯一递增 XR 帧。

## 首次运动配置

新增完整配置 `config/first-motion.yaml`，不依赖与 `default.yaml` 合并，使用以下保守运动参数：

| 参数 | 值 |
|---|---:|
| `position_scale` | 0.2 |
| `rotation_scale` | 0.05 |
| `max_translation_velocity` | 0.02 m/s |
| `max_rotation_velocity` | 0.05 rad/s |
| `activation_envelope_m` | 0.05 m |

其余控制、XR 和 dataset 字段与当前默认配置保持一致。首次低速实机验收命令必须显式使用 `--config config/first-motion.yaml`；`config/default.yaml` 的现有本地改动不纳入本次修改。

## 测试与验收

自动化测试覆盖：

- 首帧暂时不可用时等待，之后成功返回。
- 启动超时时 Franka bridge 从未启动。
- Grip 未释放时 Franka bridge 从未启动。
- 就绪成功且输入 `MOVE` 后才启动 bridge。
- XR 诊断跳过重复时间戳、拒绝倒退时间戳，并计满唯一帧。
- `first-motion.yaml` 可由现有配置加载器完整加载，且关键限值等于上述值。

完成单元测试、全量测试、静态检查和 `--dry-run` 后，才交由操作者进行实机复测。自动化测试不宣称实机运动已经通过。
