# PICO 4 Ultra → Franka 单臂遥操作与 LeRobot 采集

本项目使用 XRoboToolkit PC Service 读取 PICO 4 Ultra 右手柄，通过 libfranka 0.21.2 的 CartesianPose + JointImpedance 外部控制循环遥操一台 Franka，并以 30 Hz 写入 LeRobot v3 数据集。第一阶段只采集机器人状态、安全 action 和手柄输入，不包含 D435 图像。

简单理解控制链路：

```
XR 遥操作 → 构建的C++ bridge → libfranka → FCI → Franka
```

## 日常使用

### 1. 启动 XR 服务

PC 与 PICO 应连接到同一局域网。在一个独立终端启动 PC Service：

```bash
/opt/apps/roboticsservice/runService.sh
```

PC Service 必须先于 PICO 端连接和遥操作程序启动。保持服务进程运行，不要在该终端启动 Franka 控制程序。

### 2. PICO 头显端操作

1. 打开 PICO 4 Ultra 上的 `XRoboToolkit` 应用。
2. 在连接提示中用手柄 Trigger 选择运行 PC Service 的电脑 IP；连接成功后状态应显示 `WORKING`。
3. 在主面板打开 `Controller` 和 `Data & Control → Send`。
4. 将 `PICO Motion Tracker → Mode` 设为 `Object`，这是本机已验证能够正常输出手柄数据的配置。
5. 关闭 `Switch w/ A Button`，防止误按 A 暂停 XR 数据发送；本项目中的 A 键不参与控制。
6. 保持 XRoboToolkit 在前台运行，并保持头显唤醒。消费版头显摘下后可能自动休眠，从而导致 XR 数据中断；若不佩戴头显，需要保持佩戴传感器触发，同时不得遮挡外部追踪相机。

### 3. 检查连接

```bash
cd /home/k324/franka_my_code/franka_xr_teleop

# 应连续输出变化的手柄位姿和递增时间戳
scripts/run_in_teleop_env.sh scripts/check_xr.py

# 应输出一次 Franka 状态，不启动运动控制
scripts/run_in_teleop_env.sh scripts/check_franka_state.py \
  --robot-ip 172.16.0.2
```

先结束检查程序，再启动遥操作，避免多个程序同时访问设备。

### 4. 启动遥操作与采集

确认 Franka 处于 Execution 模式、工作空间无障碍且物理停止装置可触及，然后运行：

```bash
cd /home/k324/franka_my_code/franka_xr_teleop

scripts/run_in_teleop_env.sh \
  -m franka_xr_teleop \
  --teleop \
  --robot-ip 172.16.0.2 \
  --repo-id local/franka-xr-teleop \
  --dataset-root datasets/franka-xr \
  --task "franka manipulation" \
  --config config/first-motion.yaml
```

启动时完全松开 Grip；程序确认 XR 和 Franka 状态有效后，输入小写 `y` 使能运动。不传 `--ticks` 时程序持续运行，按 `Ctrl-C` 正常结束。`--task` 是写入数据集的任务文字标签，应填写本次示教内容。

需要输出控制诊断并保存日志时，在命令末尾增加：

```bash
--control-diagnostics 2>&1 | tee docs/logs/franka_xr_integration.log
```

### 5. 遥操作流程与按键

| 操作 | 作用 |
|---|---|
| 按住右 Grip | 捕获“当前手柄位置 ↔ 当前末端位置”并控制末端六自由度位姿。 |
| 松开右 Grip | 退出遥操作并进入 `HOLD`；可移动手柄而不移动机器人。 |
| 再按右 Grip | 在新位置重新建立映射并继续控制，不产生位置跳变。 |
| 按下/松开 Trigger | 闭合抓取/完全张开夹爪，默认抓取力为 10 N。 |
| 按一次 B | 开始记录一个 episode。 |
| 再按一次 B | 保存当前 episode。 |
| 按下右摇杆 | 进入软件 `HOLD` 并丢弃当前 episode，不等同于物理急停。 |
| A | 本项目不使用。 |
| `Ctrl-C` | 平滑停止控制并退出程序。 |

XR 断流时会出现 `XR snapshot exceeded freshness timeout`，机械臂自动进入 `HOLD`。持续断流达到重对齐门限后，恢复时系统以“当前手柄位置 ↔ 当前末端位置”重新建立映射，并丢弃中断期间的手柄动作。

## 环境

代码位于独立仓库 `/home/k324/franka_my_code/franka_xr_teleop`。所有 Python 依赖只安装到 `/home/k324/miniconda3/envs/teleop`；不使用 base、`franka`、系统 Python 或 user-site。

你已执行的 `bash setup_conda.sh --conda teleop` 只创建了环境，没有执行 XR 样例的全量安装。本项目只安装必需依赖：

```bash
cd /home/k324/franka_my_code/franka_xr_teleop
conda activate teleop
bash scripts/install_xr_sdk.sh
bash scripts/install_lerobot_dataset.sh
```

XR 安装器固定 Pybind `v1.0.2` 和 PC Service SDK commit，只在本项目 `.deps/` 构建，运行库复制到 `teleop/lib`。LeRobot 安装器先安装 CPU 版 Torch，再安装 `lerobot[dataset]==0.6.0`；采集机不需要 GPU 驱动或 CUDA。

构建本项目的 libfranka/pybind 控制桥：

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

```bash
scripts/run_in_teleop_env.sh scripts/check_environment.py
scripts/run_in_teleop_env.sh -m franka_xr_teleop --dry-run --ticks 300 \
  --config config/default.yaml
```

## 手柄映射与安全

- 右 Grip（中指侧面握把）：按住后同时映射手柄相对起始位姿的 XYZ 平移和三轴旋转，松开立即 HOLD。
- Trigger（食指前方扳机）：二值控制 Franka Hand；低于 50% 时全开，达到 50% 时闭合并在接触物体后切换为抓取。默认抓取力为 `10 N`，可用 `gripper.force_n` 修改。
- A：不参与控制，仅保留在 XR 诊断输出中用于检查实体按键。
- B：开始 episode；再按一次保存 episode。
- 右摇杆按下：软件 HOLD 并丢弃当前 episode，不是急停。
- 物理停止装置：Franka user stop/急停。启动 `--teleop` 前必须放在伸手可及处。

映射采用 XRoboToolkit 示例相同的相对位姿方法：Grip 上升沿同时捕获控制器与机器人末端参考，平移增量经过固定坐标轴旋转后叠加到末端参考位置，旋转增量经过同一坐标变换后左乘末端参考姿态。程序不自动执行 Franka error recovery；故障后必须先由操作者检查环境，再重启。

`activation_envelope_m` 是目标相对当前实测末端位置的最大三维领先距离。包络随机械臂移动，触边后不会锁死总行程；机械臂追上时目标会继续向手柄请求位置推进。`xr_tracking_jump` 仍会丢弃不可能的单帧追踪跳变并在当前末端安全重捕获。

实机运动继续使用你维护的 `config/first-motion.yaml`；比例、速度和限幅以该文件当前内容为准，程序不会覆盖它。

## LeRobot 数据与 action

`action` 是 shape `(7,)` 的 `float32`：

```text
[target_x, target_y, target_z, target_rotvec_x, target_rotvec_y,
 target_rotvec_z, target_gripper_width]
```

前 6 维是经过工作空间、跳变、速度、加速度和 jerk 限制后，实际发给 C++ 控制桥的末端绝对目标位姿；旋转用 rotation vector（弧度）。第 7 维是 Franka Hand 目标宽度（米）。它不是 PICO 原始位姿，也不是下一帧测量状态。

`observation.state` 是当前测量末端 `xyz + rotvec` 和最近一次夹爪读回宽度。`control.applied_target` 与 `action` 保存同一安全目标。LeRobot 自带 `timestamp` 是 `frame_index / 30`；`control.capture_monotonic_ns` 保存实际主机采样时间。

夹爪抓取状态记录在 `diagnostic.robot.gripper_is_grasped`。抓取后物体脱落只输出黄色 `gripper_warning` 并继续机械臂遥操作；夹爪通信或 SDK 异常才进入 HOLD。松开 Trigger 时先停止当前夹爪动作，再完全张开。

episode 只在 B 第二次按下后保存。右摇杆按下、队列溢出或写入失败会丢弃当前 episode，不会把部分 episode 当成成功数据。

## 相机下一阶段

两路 D435（外部 + 腕部）尚未加入本阶段 schema。完成 PICO/机器人/夹爪现场验收后，再增加两路图像 feature，不改变现有 `observation.state` 和 `action` 定义。
