# 真实硬件验收清单

以下项目必须由操作者在机器人旁完成。当前离线测试不代表它们已通过。

| 项目 | 验收方法 | 状态 |
|---|---|---|
| PICO 100 帧 | PC Service 先启动，Motion Tracker=`Object`；`check_xr.py` 输出 100 个唯一递增来源帧，正常重复轮询不计数 | 待验收 |
| Franka 只读 | `check_franka_state.py --robot-ip 172.16.0.2` 输出有限 pose/q/dq/wrench，机械臂不动 | 待验收 |
| 夹爪二值抓取 | Trigger 松开时完全张开；按过 50% 后接触任意尺寸物体并以配置力抓取；默认力为 10 N | 待验收 |
| 带物遥操作 | 抓住物体后继续验证末端平移和旋转；物体脱落只出现黄色 `gripper_warning`，机械臂不得进入 HOLD | 待验收 |
| 六轴低速运动 | 无障碍空间内验证 ±X/±Y/±Z 与三个旋转轴的方向、比例和限速 | 待验收 |
| Grip HOLD | 运动中松开 Grip，目标立即冻结；重按不跳变 | 待验收 |
| XR 断流 HOLD | ACTIVE 时断开 PICO/PC Service，100 ms 后不再接受新目标 | 待验收 |
| 物理停止 | 低速运动时操作 Franka user stop/急停，确认硬件独立停止 | 待验收 |
| 5 分钟遥操作 | 无连接、watchdog、非有限数或控制循环错误 | 待验收 |
| LeRobot 保存/丢弃 | B 保存的 episode 可重新加载；右摇杆丢弃的 episode 不进入数据集 | 待验收 |

每次测试前：清空工作空间，把物理停止装置放在伸手可及处，显式使用 `--config config/first-motion.yaml`。程序必须先报告 XR 有效且 Grip 已松开，之后才出现 `y` 提示。任何 libfranka 故障后不自动恢复；先检查机器人、工装和环境，再重启程序。

## 稳定性分阶段验收

以下四步必须按顺序通过；每一步单独启动程序。出现持续振荡、突然跳动、反射中止或指令不连续时，立即使用物理停止装置并终止程序，不进入下一步。

1. HOLD 静止：输入 `y` 后完全不碰 Grip 和其他按键，观察 10 秒。机械臂不得持续移动或振荡。
2. ACTIVE 静止：重新启动，输入 `y`，按住 Grip 但保持手柄静止 10 秒。机械臂不得持续移动或振荡。
3. 单轴慢移：重新启动，只沿一个 PICO 平移轴缓慢移动 1–2 cm；不要同时旋转手柄。机械臂运动应连续、无往复振荡。
4. 松开停止：单轴慢移过程中松开 Grip。机械臂应在受限减速度下停止，随后保持静止。
5. 姿态单轴：只按住 Grip，保持手柄追踪点位置基本不变，分别缓慢绕三个手柄轴旋转；末端姿态应连续跟随。A 不参与控制；需要重新确定映射原点时，松开并重新按下 Grip。

测试输出每秒一条控制诊断。重点对照：

- `control_mode` 在握住 Grip 时为 `ACTIVE`，松开后为 `HOLD`；
- `control_axis` 在握住 Grip 时固定为 `pose`，表示平移和旋转来自同一个完整 6DoF 相对位姿；
- 手柄静止时 `target_xyz` 不应持续漂移；
- `generator_xyz` 应以不超过 `0.08 m/s` 的速度向 `target_xyz` 单调靠近，不能越过目标后反向追赶；
- `commanded_xyz` 是 libfranka 最终发送的 `O_T_EE_c`，应平滑跟随 `generator_xyz`；
- `target_xyz` 与 `measured_xyz` 的三维距离不得超过 `activation_envelope_m`；该包络以实测末端为中心随运动滑动，不限制一次 Grip 激活后的累计行程；
- 松开 Grip 后 `controller_active` 变为 `false`，`generator_xyz` 固定，`commanded_velocity` 应迅速衰减到接近零；
- 若 `generator_xyz` 或 `commanded_xyz` 仍往复变化，立即停止并保留完整输出。

前三轮统一使用 30 秒测试命令：

```bash
scripts/run_in_teleop_env.sh \
  -m franka_xr_teleop \
  --teleop \
  --ticks 900 \
  --robot-ip 172.16.0.2 \
  --repo-id local/franka-xr-teleop \
  --dataset-root datasets/franka-xr \
  --task "cartesian stability acceptance" \
  --config config/first-motion.yaml \
  --control-diagnostics
```

稳定性通过后再校准 `xr_to_robot`，一次只验证一个平移或旋转轴。

## 摘下头显

`XR snapshot exceeded freshness timeout` 表示 PC Service 回调中的 PICO `timeStampNs` 已超过配置时限没有前进；消息中的 `frame_age_ms` 是冻结时长。程序只在一次断流开始时报告该消息并进入 HOLD，不会重复旧姿态继续运动。

`source: xr_tracking_jump` 表示相邻原始手柄帧发生不可能的位姿跳变。程序会丢弃该跳变并在当前 Franka 末端重新捕获映射，因此该瞬间会短暂停顿；这与滑动目标包络触边不同。

- PICO 4 Ultra Enterprise：在头显 Business Settings 中关闭 Auto Sleep，并把 screen-off/system sleep 设为 Never。
- 消费版 PICO 4 Ultra：当前 PC Service SDK 没有 headless tracking/keep-awake 接口。需要让镜片间距离传感器保持“佩戴”状态，同时确保外部追踪相机无遮挡；头显休眠后不能继续遥操作。
- XR 恢复后，先完全松开 Grip，再重新按下 Grip 捕获新的相对参考；即使 release/press 之间又短暂断流，重新按下边沿也不会再被状态机丢弃。
