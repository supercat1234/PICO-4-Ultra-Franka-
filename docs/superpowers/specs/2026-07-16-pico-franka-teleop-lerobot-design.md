# PICO 4 Ultra 遥操作 Franka 与 LeRobot 数据采集设计

日期：2026-07-16

状态：已批准

## 1. 目标

在 `/home/k324/franka_my_code/franka_xr_teleop/` 构建一个独立项目，使用 PICO 4 Ultra 右手柄遥操作单台 Franka 机械臂和 Franka Hand，并将同步的机器人状态与控制 action 记录成 LeRobotDataset v3.0。

第一阶段只验收以下能力：

- 通过 XRoboToolkit PC Service 和官方 Python Pybind 读取 PICO 手柄位姿与按键。
- 按住右 Grip 时，用右手柄相对 6DoF 运动控制 Franka 末端；松开后保持。
- 使用右 Trigger 控制 Franka Hand。
- 同时以 30 Hz 记录机器人 state、实际下发的 action、PICO 输入和时间戳。
- 使用 B 开始或保存 episode，使用右摇杆按下中止并丢弃 episode。

第二阶段再加入两路 D435：外部相机和腕部相机。第一阶段产生独立的无图像验证数据集；它不与后续正式双相机数据集混写。

## 2. 非目标

- 不在第一阶段接入 D435。
- 不修改 `libfranka-0.21.2` 官方源码或官方示例。
- 不以尚未完善的 `franka_control` 自定义力矩控制器作为运动后端。
- 不实现双臂、头部、底盘或手部追踪。
- 不把 PICO 按钮当成安全认证的物理急停。
- 不在第一阶段训练或部署策略模型。

## 3. 已选方案与替代方案

`franka_xr_teleop/` 与 `XRoboToolkit-Teleop-Sample-Python/`、`libfranka-0.21.2/` 同级，而不是放进任一第三方源码目录。这样两个上游项目可以独立更新，Franka 适配、LeRobot schema 和后续 D435 集成也不会污染 XRoboToolkit 示例仓库。新项目通过已安装的 `xrobotoolkit_sdk` 和 libfranka 构建接口依赖上游；只在需要核对行为时参考 XRoboToolkit 示例代码。

### 3.1 已选方案

XR 输入使用官方 `XRoboToolkit-PC-Service-Pybind`。Franka 后端使用 `libfranka-0.21.2` 的 CartesianPose 外部控制接口和 `JointImpedance` 控制模式，并增加一个很薄的 C++ 实时适配层。Python 负责手柄输入、遥操作状态机、夹爪任务协调和 LeRobot 记录；C++ 负责 1 kHz 机械臂控制循环。

适配层复用以下官方实现思路：

- `examples/generate_cartesian_pose_motion_external_control_loop.cpp`
- `pylibfranka/examples/cartesian_pose_example.py`

Python 版官方示例证明外部循环接口可用；正式遥操作仍把 1 kHz 循环放在 C++，避免 XR、数据写盘、Python GIL 或垃圾回收影响实时控制周期。Python 与 C++ 通过一个本地 pybind11 模块交换最新目标和最新状态，不增加网络 IPC 依赖。

### 3.2 未选方案

1. **完全使用 pylibfranka Python 外部控制循环**：原型最短，但 Python 同时处理 XR、记录和 1 kHz 控制时，时序抖动和故障隔离较差。
2. **复用 `franka_control` 自定义力矩控制器**：灵活，但扩大了首阶段验证范围，并引入尚未充分验证的动力学与安全行为。
3. **先做 IK，再发送关节位置**：接近 XRoboToolkit 的部分机器人适配器，但会重复实现 Franka 运动学和关节目标管理；本项目的目标 action 本来就是末端空间命令。

## 4. 系统架构

```text
PICO 4 Ultra
    │
    ▼
XRoboToolkit PC Service
    │ xrobotoolkit_sdk
    ▼
Python Teleop Supervisor (30 Hz dataset tick)
    ├── XR input snapshot
    ├── button/state machine
    ├── relative pose mapping
    ├── safety clamp
    ├── gripper worker
    └── LeRobot recorder
    │ latest safe Cartesian target + heartbeat
    ▼
C++ franka_cartesian_bridge (1 kHz)
    ├── libfranka CartesianPose external control
    ├── JointImpedance
    ├── rate limiting/interpolation
    ├── target watchdog
    └── latest robot state snapshot
    │
    ▼
Franka arm + Franka Hand
```

### 4.1 组件边界

- `xr_input.py`：初始化/关闭官方 XR Pybind，读取右手柄位姿、Trigger、Grip、A、B、右摇杆点击和 XR 时间戳。官方 getter 不提供包含全部字段的原子快照，因此读取器在一组 getter 前后各读一次 XR 时间戳；时间戳变化时最多重试三次，只发布通过一致性检查的不可变快照。
- `pose_mapping.py`：完成坐标轴映射、相对位姿计算、平移/旋转比例缩放和工作空间裁剪；不访问硬件。
- `state_machine.py`：实现 `DISCONNECTED`、`HOLD`、`ACTIVE`、`FAULT` 及按键边沿处理；不直接写数据集。
- `franka_cartesian_bridge`：持有 `franka::Robot` 和实时线程，接受最新安全目标，输出最新机器人状态。实时循环中不得调用 Python、写日志、申请动态内存或执行夹爪命令。
- `gripper.py`：独立非实时线程串行调用 Franka Hand，避免阻塞机械臂控制线程。
- `recorder.py`：通过有界队列和独立写线程创建、写入、保存或清除 LeRobot episode，并在正常退出时执行 `finalize()`；写盘不能阻塞控制心跳。
- `run_teleop.py`：只负责生命周期、配置装配和组件协调。

### 4.2 C++ 适配层契约

Python 侧只需要以下逻辑能力：

- `start(robot_ip, safety_config)`：连接机器人并进入 CartesianPose/JointImpedance 控制。
- `set_target(pose, enabled, heartbeat_ns)`：复制最新安全目标；不在调用线程执行控制计算。
- `get_latest_sample()`：返回一次一致的机器人 state、当前插值目标、状态序号和主机单调时钟时间戳。
- `hold()`：冻结到当前连续目标，而不是跳回某个旧目标。
- `stop()`：有序结束活动控制并释放机器人。

共享目标使用预分配、无阻塞的数据交换。状态读取允许短临界区，但实时线程不能等待 Python。

## 5. 坐标与相对控制

系统不依赖 PICO 世界原点与 Franka 基坐标原点对齐。

Grip 上升沿同时保存：

- PICO 参考位姿 `(p_xr_ref, R_xr_ref)`。
- Franka 参考末端位姿 `(p_robot_ref, R_robot_ref)`。

Grip 按住时：

```text
delta_p_xr = p_xr_now - p_xr_ref
delta_p_robot = position_scale * R_xr_to_robot * delta_p_xr

delta_R_xr = R_xr_now * transpose(R_xr_ref)
delta_R_robot = R_xr_to_robot * delta_R_xr * transpose(R_xr_to_robot)
delta_R_robot_scaled = scale(rotation_vector(delta_R_robot), rotation_scale)

p_target = p_robot_ref + delta_p_robot
R_target = delta_R_robot_scaled * R_robot_ref
```

`R_xr_to_robot` 从 YAML 配置读取，并通过离线轴向测试确认。旋转比例在旋转向量空间应用。所有输出在发送给 C++ 前经过工作空间、每帧增量和速度限制。

Grip 松开后保持最后的连续目标。再次按下 Grip 会重新抓取两侧参考位姿，使操作者可以重新摆放手柄而不引起机械臂跳变。A 键执行同样的重新参考动作，但保持当前运动使能状态不变。

## 6. 按键映射

| 右手柄输入 | 行为 |
|---|---|
| Grip | 按住启用相对 6DoF 遥操作；松开进入 HOLD |
| Trigger | 控制 Franka Hand |
| A | 重新抓取手柄/机器人参考位姿 |
| B | 第一次按下开始 episode；第二次按下保存 episode |
| 右摇杆按下 | 进入 HOLD 并丢弃当前 episode |

Grip 是手柄侧面由中指按压的握把键；Trigger 是食指位置的前方扳机键。

右摇杆按下只是软件中止，不是物理急停。Panda 使用其 user stop；FR3 使用接入安全输入的 Franka Emergency Stop。Franka External Activation Device 也不能被当作急停。

## 7. 控制状态机

| 当前状态 | 事件 | 下一状态 | 动作 |
|---|---|---|---|
| `DISCONNECTED` | XR 与 Franka 均就绪 | `HOLD` | 读取当前机器人目标并保持 |
| `HOLD` | Grip 上升沿且数据新鲜 | `ACTIVE` | 同时抓取 XR/Franka 参考位姿 |
| `ACTIVE` | Grip 松开 | `HOLD` | 冻结最后连续目标 |
| `ACTIVE` | A 上升沿 | `ACTIVE` | 重新抓取参考位姿，不产生跳变 |
| 任意非故障状态 | 右摇杆点击 | `HOLD` | 保持并丢弃当前 episode |
| `ACTIVE` | XR 或目标心跳超时 | `HOLD` | 受控保持，要求重新按 Grip |
| `ACTIVE` | XR 位姿突跳 | `HOLD` | 拒绝该目标并要求重新按 Grip |
| 任意状态 | libfranka 错误、连接断开或非法数值 | `FAULT` | 结束活动控制，不自动恢复 |

`FAULT` 只能在操作者确认机器人与环境安全后，通过重新启动程序恢复。程序不自动调用 error recovery。

记录状态与运动状态正交：B 不会启动运动；正在记录时松开 Grip 仍立即进入 HOLD。HOLD 帧继续记录，以保留操作者暂停和重新抓取手柄的真实过程；训练前可以按时长过滤异常长的静止区间。

## 8. 安全限制和故障处理

第一阶段默认参数：

| 参数 | 默认值 |
|---|---:|
| 平移比例 | 0.5 |
| 旋转比例 | 0.5 |
| 最大末端平移速度 | 0.05 m/s |
| 最大末端旋转速度 | 0.3 rad/s |
| 最大末端平移加速度 | 0.2 m/s² |
| 最大末端旋转加速度 | 1.0 rad/s² |
| 最大末端平移加加速度 | 1.0 m/s³ |
| 最大末端旋转加加速度 | 5.0 rad/s³ |
| 每次 Grip 激活的 XYZ 位移范围 | 各轴 ±0.15 m |
| XR 单帧平移跳变阈值 | 0.05 m |
| XR 单帧旋转跳变阈值 | 20° |
| XR 数据新鲜度超时 | 100 ms |
| C++ 目标心跳超时 | 100 ms |

附加规则：

- NaN、Inf、非单位旋转或不可逆变换不得到达机器人接口。
- 新目标先限位置和姿态范围，再按时间差限速度，最后由 C++ 连续插值。
- 工作空间限制以每次 Grip 激活姿态为中心；还要遵守 libfranka 自身关节、笛卡尔、碰撞和安全限制。
- 碰撞阈值和关节阻抗只在进入控制循环前配置，不在实时循环中修改。
- XR 超时和 Grip 松开执行受控 HOLD；libfranka 异常或机器人安全停止执行 `FAULT`。
- LeRobot 写线程异常或有界队列溢出时，当前 episode 标记无效并进入 HOLD；机器人连接仍正常时不把数据写盘故障升级成 libfranka `FAULT`。
- 物理急停独立于 PC、Python、XR 网络和本软件，操作时必须触手可及。

## 9. Franka Hand

夹爪使用独立工作线程和迟滞，第一阶段采用二值目标：

```text
Trigger > 0.65  -> grasp target (0.00 m)
Trigger < 0.35  -> open target  (configured max width, normally 0.08 m)
0.35..0.65      -> keep previous target
```

只有目标状态发生变化时才提交新夹爪命令。闭合调用 `grasp`，默认速度为 `0.05 m/s`、夹持力为 `20 N`，允许的宽度容差覆盖配置的工作范围；打开调用 `move(max_width)`。速度、力、最大宽度和容差都在 YAML 中配置。夹爪调用串行执行；失败会报告错误，但不会在机械臂实时线程里重试。数据集 action 保存目标宽度，因此以后可把 Trigger 升级成连续模拟量而不改变 action 的物理含义。

## 10. LeRobot 数据设计

使用 LeRobotDataset v3.0，固定数据集频率为 30 Hz。控制循环仍为 1 kHz，XR 按设备实际频率更新；记录器在每个 30 Hz tick 读取各组件的最新一致快照。

### 10.1 核心训练字段

```text
observation.state = [
  measured_ee_x, measured_ee_y, measured_ee_z,
  measured_ee_rx, measured_ee_ry, measured_ee_rz,
  measured_gripper_width
]

action = [
  safe_target_ee_x, safe_target_ee_y, safe_target_ee_z,
  safe_target_ee_rx, safe_target_ee_ry, safe_target_ee_rz,
  target_gripper_width
]
```

位置单位为米，旋转使用弧度制旋转向量，夹爪宽度单位为米。`action[t]` 是安全裁剪后交给实时适配层、并持续到下一数据 tick 的监督层目标；它不是手柄原始增量，也不是实测机器人状态。

### 10.2 诊断字段

| 字段 | 形状/含义 |
|---|---|
| `diagnostic.robot.joint_position` | 7 个关节位置 |
| `diagnostic.robot.joint_velocity` | 7 个关节速度 |
| `diagnostic.robot.ee_pose_quaternion` | xyz + xyzw |
| `diagnostic.robot.gripper_width` | 1 |
| `diagnostic.robot.timestamp_ns` | 主机单调时钟中的状态接收时间 |
| `teleop.right_controller_pose` | PICO xyz + xyzw |
| `teleop.trigger` | Trigger 模拟量 |
| `teleop.grip` | Grip 状态 |
| `teleop.xr_timestamp_ns` | XR 来源时间戳 |
| `control.applied_target` | 7 维；前六维是 1 kHz 插值器当前采用的末端目标，末维是夹爪线程最新接受的目标宽度 |
| `control.mode` | 0=`HOLD`、1=`ACTIVE`、2=`FAULT` |
| `control.capture_monotonic_ns` | 30 Hz 记录 tick 的真实主机单调时钟时间 |

每帧执行顺序固定为：读取机器人状态快照，读取最新 XR 快照，计算并裁剪 action，发送 action，再把 observation/action 写入同一帧。所有来源时间戳与 episode 相对 `timestamp` 一并保存，用于检测同步偏差和陈旧数据。LeRobot 自动生成的 `timestamp` 是 `frame_index / fps`；真实 tick 抖动由 `control.capture_monotonic_ns` 保存。只有 canonical `observation.state` 使用 `observation.*` 前缀，额外诊断数据使用 `diagnostic.*`，避免策略默认把全部诊断向量选为训练输入。

B 开始一个 episode，第二次 B 保存。右摇杆点击、控制故障、写线程异常或记录队列溢出会清除未完成的 LeRobot episode；故障摘要另写轻量日志，不把故障帧混入训练数据。正常关闭记录器时必须调用 `finalize()`。

第二阶段正式数据集增加：

```text
observation.images.external
observation.images.wrist
```

两路 D435 目标频率均为 30 Hz；记录 tick 选择时间最接近且未超过允许偏差的图像帧。相机 schema 不追加入第一阶段验证数据集。

## 11. 建议项目结构

```text
franka_xr_teleop/
├── CMakeLists.txt
├── pyproject.toml
├── cpp/
│   ├── franka_cartesian_bridge.cpp
│   └── bindings.cpp
├── python/franka_xr_teleop/
│   ├── __init__.py
│   ├── xr_input.py
│   ├── pose_mapping.py
│   ├── state_machine.py
│   ├── gripper.py
│   ├── recorder.py
│   └── run_teleop.py
├── config/franka_pico.yaml
└── tests/
    ├── test_pose_mapping.py
    ├── test_state_machine.py
    ├── test_safety_limits.py
    └── test_lerobot_schema.py
```

依赖包括 `libfranka-0.21.2`、Eigen、pybind11、官方 `xrobotoolkit_sdk` 和支持 v3.0 的 LeRobot。实施时将解析出的 LeRobot 精确版本写入项目依赖锁定文件，数据格式固定为 v3.0。

### 11.1 环境隔离

- 只使用用户为 XRoboToolkit 新建的 `/home/k324/miniconda3/envs/teleop`；不向 base、`franka` Conda 环境、系统 Python或用户 site-packages 安装依赖。
- 采集环境使用 CPU 版 Torch，不在这台无 GPU 驱动的机器上安装 CUDA 训练栈；策略训练使用独立环境或 GPU 机器。
- 所有 Python 安装、测试和运行命令使用 `PYTHONNOUSERSITE=1`，并为非 ROS 步骤清除继承的 `PYTHONPATH=/opt/ros/jazzy/lib/python3.12/site-packages`，避免 Python 3.13 加载 ROS Jazzy 的 Python 3.12 包。
- 不直接运行 XRoboToolkit 示例仓库的 `setup_conda.sh --install`。该脚本会安装 R5、MuJoCo、Torch、RealSense 等首阶段不需要的依赖，并会删除/重建其 `dependencies/` 目录。
- `xrobotoolkit_sdk` 从官方 PC-Service-Pybind 仓库按固定版本单独构建并安装到 `teleop`；LeRobot 固定为 `lerobot[dataset]==0.6.0`。
- CMake、Python wheel、测试缓存和数据集测试输出都保留在 `franka_xr_teleop/` 或 `/tmp`，不写入 libfranka 和 XRoboToolkit 上游源码目录。

## 12. 验收顺序

1. **离线单元测试**：验证坐标轴、相对变换、旋转缩放、限幅、状态转移、按键边沿和 LeRobot schema。
2. **PICO 只读测试**：不连接机器人，连续读取位姿与全部映射按键；验证时间戳单调和断流检测。
3. **Franka 只读与夹爪测试**：机械臂保持，读取状态；打开/闭合夹爪至少 20 次，确认迟滞不会重复提交命令。
4. **低速机械臂测试**：不记录数据，在无遮挡工作空间验证六个方向、三个旋转轴、Grip 松开保持、A 重参考和 XR 断流保持。
5. **同步采集测试**：同时遥操作、控制夹爪并以 30 Hz 写 LeRobot；验证 B 保存和右摇杆丢弃。
6. **回放与完整性测试**：用 LeRobot 加载保存的数据集，检查字段形状、有限数值、时间戳单调、episode 边界及 state/action 曲线。

## 13. 第一阶段完成标准

- PICO 输入、Grip、Trigger、A、B 和右摇杆映射均按定义工作。
- Grip 松开、XR 超时和目标心跳超时不会继续接受新运动目标。
- 重新按 Grip 或按 A 不引起目标位姿跳变。
- 在保守限速下连续遥操作和多次重新抓取手柄 5 分钟，不出现程序引起的 libfranka 通信错误。
- 夹爪完成 20 次开闭循环，机械臂实时线程不被夹爪调用阻塞。
- 保存的无图像 LeRobotDataset v3.0 能重新加载，频率为 30 Hz，核心字段和诊断字段形状正确，时间戳单调且无 NaN/Inf。
- 右摇杆中止的 episode 不出现在最终数据集中。
- 物理 Franka 安全停止能够独立停止机器人，软件不宣称或替代该安全功能。

## 14. 参考

- XRoboToolkit Teleop Sample Python：<https://github.com/XR-Robotics/XRoboToolkit-Teleop-Sample-Python>
- XRoboToolkit PC Service Pybind：<https://github.com/XR-Robotics/XRoboToolkit-PC-Service-Pybind>
- LeRobotDataset v3.0：<https://huggingface.co/docs/lerobot/lerobot-dataset-v3>
- LeRobot Action Representations：<https://huggingface.co/docs/lerobot/action_representations>
- 本地 libfranka CartesianPose Python 示例：`libfranka-0.21.2/pylibfranka/examples/cartesian_pose_example.py`
- 本地 libfranka CartesianPose C++ 示例：`libfranka-0.21.2/examples/generate_cartesian_pose_motion_external_control_loop.cpp`
