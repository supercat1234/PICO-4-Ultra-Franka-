# PICO 4 Ultra → Franka 单臂遥操作

本项目使用 XRoboToolkit PC Service 读取 PICO 4 Ultra 右手柄，通过 libfranka 0.21.2 的笛卡尔位姿控制循环遥操作 Franka，并支持 Franka Hand 抓取。项目不包含数据采集、LeRobot、相机或训练依赖。

控制链路：

```text
PICO 手柄 → XRoboToolkit PC Service/SDK → Python 遥操作层
          → C++ bridge → libfranka → FCI → Franka
```

适用于franka control 5.9.2，libfranka 0.21.2

## 使用方法

### 1. 启动 XR 服务

PC 与 PICO 连接到同一局域网，在独立终端运行：

```bash
/opt/apps/roboticsservice/runService.sh
```

### 2. 配置 PICO 端

1. 打开头显中的 `XRoboToolkit`。
2. 选择运行 PC Service 的电脑 IP，连接成功后状态应为 `WORKING`。
3. 打开 `Controller` 和 `Data & Control → Send`。
4. 将 `PICO Motion Tracker → Mode` 设为 `Object`。
5. 关闭 `Switch w/ A Button`，避免误按 A 停止数据发送。
6. 保持应用在前台并保持头显唤醒。若摘下头显，需要保持佩戴传感器触发且不能遮挡追踪相机。

### 3. 检查连接

```bash
cd /home/k324/franka_my_code/franka_xr_teleop

# 连续检查右手柄数据
scripts/run_in_teleop_env.sh scripts/check_xr.py

# 仅读取一次 Franka 状态，不会控制机械臂
scripts/run_in_teleop_env.sh scripts/check_franka_state.py \
  --robot-ip 172.16.0.2
```

结束检查程序后再启动遥操作，避免多个程序同时访问设备。

### 4. 启动遥操作

确认 Franka 处于 Execution 模式、工作空间无障碍、物理停止装置可触及，然后运行：

```bash
cd /home/k324/franka_my_code/franka_xr_teleop

scripts/run_in_teleop_env.sh \
  -m franka_xr_teleop \
  --teleop \
  --robot-ip 172.16.0.2 \
  --config config/first-motion.yaml
```

启动时完全松开右 Grip。程序确认 XR 和 Franka 状态有效后，直接按 `Enter` 使能运动。不指定 `--ticks` 时会持续运行，按 `Ctrl-C` 平滑停止并退出。

需要显示详细控制状态并保存日志时，在命令末尾增加：

```bash
--control-diagnostics 2>&1 | tee docs/logs/franka_xr_integration.log
```

### 5. 按键操作

| 操作 | 作用 |
|---|---|
| 按住右 Grip | 捕获“当前手柄位姿 ↔ 当前末端位姿”，控制末端平移和旋转。 |
| 松开右 Grip | 进入 `HOLD`，停止接受手柄运动目标。 |
| 再按右 Grip | 在新位置重新建立映射并继续控制，不产生目标跳变。 |
| Trigger 按过 50% | 夹爪以配置力执行抓取，默认 10 N。 |
| 松开 Trigger | 完全张开夹爪。 |
| 按下右摇杆 | 进入软件 `HOLD`；它不是物理急停。 |
| A、B | 本项目不使用。 |
| `Ctrl-C` | 平滑停止控制并退出。 |

XR 断流时程序报告 `XR snapshot exceeded freshness timeout` 并自动进入 `HOLD`。数据恢复后，以“恢复时手柄位姿 ↔ 当前机械臂末端位姿”重新对齐，丢弃中断期间的手柄动作。

## 环境与构建

Python 依赖使用 `/home/k324/miniconda3/envs/teleop`。遥操作不需要 CUDA、Torch 或 LeRobot。

首次安装 XR SDK：

```bash
cd /home/k324/franka_my_code/franka_xr_teleop
conda activate teleop
bash scripts/install_xr_sdk.sh
```

构建 libfranka/pybind 控制桥：

```bash
PYBIND_DIR="$(/home/k324/miniconda3/envs/teleop/bin/python -m pybind11 --cmakedir)"
cmake -S . -B build \
  -DFranka_DIR=/home/k324/franka_my_code/libfranka-0.21.2/build \
  -Dpybind11_DIR="${PYBIND_DIR}" \
  -DPython3_EXECUTABLE=/home/k324/miniconda3/envs/teleop/bin/python \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ctest --test-dir build --output-on-failure
```

离线检查：

```bash
scripts/run_in_teleop_env.sh scripts/check_environment.py
scripts/run_in_teleop_env.sh -m franka_xr_teleop \
  --dry-run --ticks 300 --config config/default.yaml
```

## 控制原理与安全

XRoboToolkit 给出 XR 追踪坐标系下的手柄绝对位姿，但系统不把它直接作为 Franka 的绝对目标。每次 Grip 按下时同时捕获手柄和机器人末端参考位姿，之后将手柄相对平移和相对旋转经 `xr_to_robot` 变换后叠加到末端参考位姿。

Python 层按 `control.rate_hz` 处理 XR 输入、状态机、安全限制和夹爪任务；C++ bridge 在 libfranka 约 1 kHz 回调中生成速度、加速度和 jerk 连续的 `franka::CartesianPose`。本项目发送笛卡尔位姿目标，不直接发送关节力矩。

- `HOLD`：平滑停止并保持，不接受新的手柄目标。
- `ACTIVE`：Grip 有效且 XR 数据正常，跟随完整六自由度相对位姿。
- `FAULT`：libfranka 或控制线程发生不可继续的异常，本次控制结束。
- `activation_envelope_m`：目标相对实测末端允许领先的最大距离，包络会随机器人移动。
- `xr_tracking_jump`：检测到不可信的单帧追踪跳变，丢弃该增量并安全重对齐。

软件 `HOLD` 不能替代 Franka 的物理停止装置。libfranka 故障后程序不会自动恢复；应先检查机器人、工装和环境，再重新启动。

实机参数统一由 `config/first-motion.yaml` 管理。程序不会自动覆盖其中的速度、比例、坐标映射和安全限幅。

### 跟随延迟调节

`control.trajectory_natural_frequency` 是 C++ 二阶轨迹跟随器的自然频率，单位为 `1/s`。值越大，生成轨迹越快逼近 Python 目标；速度、加速度和 jerk 上限仍然生效。默认 `2.0` 与原实现一致，实机建议在固定其他参数时依次测试 `3.0`、`4.0`，每次确认无振荡、无反射停机后再继续增大。

若仍有延迟，依次检查 XR 数据是否连续，再单独测试提高 `rate_hz`、提高 `xr_filter_alpha`、最后调整加速度和 jerk。不要同时修改多组参数，否则无法判断延迟来源。
