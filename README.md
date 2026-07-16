# PICO 4 Ultra → Franka 单臂遥操作与 LeRobot 采集

本项目使用 XRoboToolkit PC Service 读取 PICO 4 Ultra 右手柄，通过 libfranka 0.21.2 的 CartesianPose + JointImpedance 外部控制循环遥操一台 Franka，并以 30 Hz 写入 LeRobot v3 数据集。第一阶段只采集机器人状态、安全 action 和手柄输入，不包含 D435 图像。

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

- 右 Grip（中指侧面握把）：按住才运动，松开立即 HOLD。
- Trigger（食指前方扳机）：低于 0.35 打开 Franka Hand，高于 0.65 抓取。
- A：重新抓取当前手柄/机器人参考位姿。
- B：开始 episode；再按一次保存 episode。
- 右摇杆按下：软件 HOLD 并丢弃当前 episode，不是急停。
- 物理停止装置：Franka user stop/急停。启动 `--teleop` 前必须放在伸手可及处。

默认参数在 `config/default.yaml`：平移/旋转比例 0.5，最大速度 0.05 m/s 和 0.3 rad/s，每次 Grip 激活限制各轴 ±0.15 m，XR 与目标心跳超时为 100 ms。程序不自动执行 Franka error recovery；故障后必须先由操作者检查环境，再重启。

首次实机运动使用 `config/first-motion.yaml`：平移/旋转比例 0.2 和 0.05，最大速度 0.02 m/s 和 0.05 rad/s，每次 Grip 激活限制各轴 ±0.05 m。

## 从只读到低速遥操作

1. 在 PC 上启动 XRoboToolkit PC Service，确认 PICO 已连接且 Motion Tracker 设为 `Object`。日志中的 `server connect` 只表示本机 SDK 已连到 PC Service；还必须能读取有效设备时间戳和手柄位姿。
2. 连续读取 100 帧 PICO 数据：

   ```bash
   scripts/run_in_teleop_env.sh scripts/check_xr.py
   ```

3. 只读 Franka 状态，不启动控制和夹爪：

   ```bash
   scripts/run_in_teleop_env.sh scripts/check_franka_state.py \
     --robot-ip 172.16.0.2
   ```

4. 清空工作空间、确认物理停止装置可及，再启动遥操作。程序先等待有效 XR 帧并确认右 Grip 已松开，随后才要求输入字面量 `MOVE`；5 秒内 XR 未就绪时不会启动 Franka 控制：

   ```bash
   scripts/run_in_teleop_env.sh -m franka_xr_teleop --teleop \
     --robot-ip 172.16.0.2 \
     --repo-id local/franka-xr-teleop \
     --dataset-root datasets/franka-xr \
     --task "first motion test" \
     --config config/first-motion.yaml
   ```

   不传 `--ticks` 时持续运行，`Ctrl-C` 会执行清理。仅调试时用 `--ticks N` 限制 tick 数。

## LeRobot 数据与 action

`action` 是 shape `(7,)` 的 `float32`：

```text
[target_x, target_y, target_z, target_rotvec_x, target_rotvec_y,
 target_rotvec_z, target_gripper_width]
```

前 6 维是经过工作空间、跳变、速度、加速度和 jerk 限制后，实际发给 C++ 控制桥的末端绝对目标位姿；旋转用 rotation vector（弧度）。第 7 维是 Franka Hand 目标宽度（米）。它不是 PICO 原始位姿，也不是下一帧测量状态。

`observation.state` 是当前测量末端 `xyz + rotvec` 和最近一次夹爪读回宽度。`control.applied_target` 与 `action` 保存同一安全目标。LeRobot 自带 `timestamp` 是 `frame_index / 30`；`control.capture_monotonic_ns` 保存实际主机采样时间。

episode 只在 B 第二次按下后保存。右摇杆按下、队列溢出或写入失败会丢弃当前 episode，不会把部分 episode 当成成功数据。

## 相机下一阶段

两路 D435（外部 + 腕部）尚未加入本阶段 schema。完成 PICO/机器人/夹爪现场验收后，再增加两路图像 feature，不改变现有 `observation.state` 和 `action` 定义。
