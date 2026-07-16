# 真实硬件验收清单

以下项目必须由操作者在机器人旁完成。当前离线测试不代表它们已通过。

| 项目 | 验收方法 | 状态 |
|---|---|---|
| PICO 100 帧 | PC Service 先启动，Motion Tracker=`Object`；`check_xr.py` 输出 100 个唯一递增来源帧，正常重复轮询不计数 | 待验收 |
| Franka 只读 | `check_franka_state.py --robot-ip 172.16.0.2` 输出有限 pose/q/dq/wrench，机械臂不动 | 待验收 |
| 夹爪 20 周期 | Trigger 开/合 20 次，确认宽度读回、力和失败不重试 | 待验收 |
| 六轴低速运动 | 无障碍空间内验证 ±X/±Y/±Z 与三个旋转轴的方向、比例和限速 | 待验收 |
| Grip HOLD | 运动中松开 Grip，目标立即冻结；重按不跳变 | 待验收 |
| XR 断流 HOLD | ACTIVE 时断开 PICO/PC Service，100 ms 后不再接受新目标 | 待验收 |
| 物理停止 | 低速运动时操作 Franka user stop/急停，确认硬件独立停止 | 待验收 |
| 5 分钟遥操作 | 无连接、watchdog、非有限数或控制循环错误 | 待验收 |
| LeRobot 保存/丢弃 | B 保存的 episode 可重新加载；右摇杆丢弃的 episode 不进入数据集 | 待验收 |

每次测试前：清空工作空间，把物理停止装置放在伸手可及处，显式使用 `--config config/first-motion.yaml`。程序必须先报告 XR 有效且 Grip 已松开，之后才出现 `MOVE` 提示。任何 libfranka 故障后不自动恢复；先检查机器人、工装和环境，再重启程序。
