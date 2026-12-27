# 工厂流水线多机械臂混合分拣

本项目使用 MuJoCo 和 robosuite 搭建工厂流水线。不同类别的物体混合上料。每台机械臂识别自己负责的物体，将其从传送带夹起，再放入对应的储物区。项目将分别用 PID 和 MPC 完成同一项任务，并比较两套方法的表现。

## 分拣流程

1. **混合上料**。将不同类别的物体送上传送带，使它们依次经过各机械臂的抓取工位。`pipeline-mixed` 场景中罐头还会以正立和横放两种形态上料，形态由滑槽与传送带的物理接触形成。
2. **识别与分配**。各机械臂根据观测识别经过工位的物体，从中选择自己负责的类别。类别配置同时确定目标储物区。
3. **抓取与投放**。机械臂根据观测更新动作，在抓取范围内夹起目标物体，搬运至对应的储物区并松开夹爪。
4. **记录结果**。按物体记录正确投放、漏抓、掉落和错放，并记录分拣耗时。

## PID 与 MPC 对照

| 方法 | 实验任务 |
|---|---|
| PID | 使用比例、积分和微分控制执行抓取与投放，作为对照基线。 |
| MPC | 使用模型预测控制。每个控制步预测未来一段时间内的运动，优化控制指令，执行第一步后根据新观测重新计算。 |

两组实验使用相同的场景、机械臂布局、物体组合、上料顺序和带速。两组共用物体识别、类别分工和储物区映射，分别运行各自的控制方法。每组记录三类指标。

- **正确分拣率**。正确投入对应储物区的物体数除以上料物体总数。
- **分拣吞吐量**。单位仿真时间内正确分拣的物体数。
- **分拣耗时与失败类型**。记录物体从上料到正确投放的耗时，并统计漏抓、掉落和错放次数。

### 单罐验收

每个策略在 **0.02、0.05、0.10 m/s** 三档带速下分别运行。每档默认跑 8 回合。各策略使用同一组随机种子。每回合从一只罐头上料开始，在成功投放或首次失败时结束。

`benchmark`、`trace`、单臂 `demo` 和 `diagnose` 共用这套回合判定。`trace` 在终端同时打印回合结果和回放保存路径。

- **成功率**。闭爪窗口结束时双侧指垫均接触罐头，之后罐头进入目标料箱，才算成功。分母是该带速下的全部回合。
- **夹取超时**。在 `DESCEND` 或 `TRACK` 阶段，指垫高度、开合方向和沿指垫宽度方向的偏差都进入夹持窗口，且预计夹掌净空达到预留值时，策略发出闭爪指令。达到步数上限仍未满足条件时，记为接近超时。闭爪窗口结束时，如果双侧指垫没有同时接触罐头，记为闭爪超时。两种超时均记为失败。
- **非抓取碰撞**。所有阶段均允许手指和指垫接触本臂当前负责的罐头，包括对齐和闭爪前。夹掌或机械臂其他部位接触罐头，或机械臂任一部位碰到其他工位的罐头、已存放的罐头、围栏、箱壁或另一台机械臂，均记为失败。多臂回合中，仅判定失败的机械臂结束当前作业，其余机械臂继续。
- **总时长**。用仿真时间记录每个回合从上料到成功或失败的耗时。每档带速汇报全部回合耗时之和，以及成功回合的平均耗时。罐头掉落、离开传送带、松爪窗口结束仍未成功投放，或达到 500 控制步上限时，按失败结束计时。

在项目根目录运行：

```powershell
conda run -n mujoco --no-capture-output python run.py benchmark --policy baseline --episodes 8
```

### 控制步回放

默认记录原策略 `baseline` 的一回合，生成可以离线打开的三维轨迹回放。拖动旋转视角，滚轮缩放，滑块定位控制步。可以跳到状态切换或回合结束的位置。

```powershell
conda run -n mujoco --no-capture-output python run.py trace --policy baseline
```

回放在同一个世界坐标系显示状态机目标、位置指令、实际末端轨迹和物体中心。回放沿用单罐验收的结束条件，在首次成功或失败时截止，并显示结果、总步数和仿真总用时。选中控制步后，右侧看板会显示任务阶段、该阶段的时间段和步初任务误差。

接近和闭爪阶段还会显示夹持窗口的三个偏差及其无量纲值、当前夹掌净空和预计最小净空。无量纲值不超过 1 表示该方向处于夹持窗口内。`policies.pickplace.evaluate_grasp_closure` 可供策略直接调用，输入为直立圆柱体和夹爪的几何参数、物体中心、末端 XYZ 与 XYZW 四元数、指爪关节位置，以及预计停止前的相对位移。长度统一使用米。

`demo`、`benchmark` 和 `trace` 共用以下三种策略。

| 策略 | 抓取方式 |
| --- | --- |
| `baseline` | 先移到罐头上方，再下降抓取。 |
| `baseline-pid` | 沿用分阶段抓取，在各阶段用 PID 修正位置指令，默认启用模糊增益调度。 |
| `direct-track` | 根据罐头速度预测抓取位置，边追踪边下降，仅在追踪阶段用 PID 修正位置指令。 |

给回放命令加上 `--compare-policy baseline-pid` 可以从同一初始状态运行第二种策略。切换策略时保留当前步数和视角。

## 项目规范

- **固定核心物理参数**。重力、MuJoCo 物理步长、控制频率、机械臂与夹爪的质量、惯量、关节摩擦、阻尼和执行器限制，使用本项目确定的值。算法开发和对照实验中不得修改这些参数。
- **固定场景物理参数**。传送带和现有料箱的尺寸、位置、摩擦与碰撞参数，物体的质量、尺寸和接触参数，以及传送带速度和补料间隔，使用本项目确定的值。算法开发和对照实验中不得修改这些参数。
- **保持模型来源一致**。PID 和 MPC 使用相同的 MuJoCo、robosuite 版本以及机械臂、夹爪和物体模型。升级依赖前，需要核对模型参数，保持已确定的物理参数一致。
- **开发算法与场景各司其职**。场景模块负责模型组装，仿真模块负责步进和观测，机械臂接口负责状态与指令转换，算法模块负责根据观测生成控制指令。新增控制方法沿用这些接口。
- **统一对照条件**。PID 和 MPC 使用相同的机械臂布局、物体组合、上料顺序、初始条件和分拣规则。两组记录相同的指标。PID 增益、MPC 预测时域和优化权重等算法自身参数可以调整。
- **支持项目扩展**。增加机械臂、物体类别或储物区时，为新增对象定义参数，并保持已有核心物理参数和场景物理参数不变。多机械臂布局和类别分工应在两组对照实验中一致。

下方「场景物理参数」表记录当前单机械臂原型的基准值。带速与补料间隔以 `FactoryConfig` 的默认值为基准。

## 当前进度

`factory` 是单臂训练环境，使用一台 Panda 和一只罐头，支持传送带输送、漏抓回收、自动补料和 3D 演示。现有抓取策略使用状态机生成末端目标，由 robosuite 的 OSC 控制器执行。

`pipeline` 是多臂测试环境。蓝、绿、橙三只罐头依次从共用送料口沿滑槽进入带面中心线，并随传送带经过三个工位。每台机械臂按罐头身份分工，每张分拣台保留一个同色目标箱。

`pipeline-mixed` 沿用同一场景和机械臂分工，但每个三件上料组由固定种子安排 1 只正立罐和 2 只横放罐（罐轴分别沿流向和垂直流向）。罐头在现有滑槽靠近带面的出口处按目标姿态由物理释放，靠重力、滑槽和带面接触落稳后再进入输送判定；传送带只驱动沿流向位移，并抑制带面上的姿态翻转和横向漂移，使落稳后的形态保持到抓取工位。混合任务中每只料箱按两件容量循环，成功高度按正立/横放分别判定。原有 `pipeline` 场景保持全直立行为不变。

`pipeline` 和 `pipeline-mixed` 分开记录输送等待和作业时间。罐头进入对应机械臂的接件区时开始作业计时，每台臂最多作业 500 控制步。输送时限按带速和到工位的距离计算。三台都有结果后结束回合，并输出各臂及整轮结果。三台都投放成功才算整轮成功。

## 项目架构

以下是 `factory` 单臂训练环境的控制流程。每个控制步中，策略读取观测并生成目标，机械臂接口转换指令，仿真执行动作并返回下一帧观测。

```text
工厂 XML → 场景组装 → FactoryLinePickPlace → MuJoCo 物理仿真
                              ↑                    ↓
                        Panda 动作转换 ← 策略 ← 观测数据
```

场景组装由 `envs/factory_scene.py` 负责。`simulation/factory.py` 将工厂场景与 robosuite 的单罐分拣任务连接，并在仿真步进中调用传送带逻辑。MuJoCo 负责机械臂、物体和接触的物理计算。`simulation/pickplace.py` 对外提供观测和执行接口。`controllers/panda.py` 处理机械臂状态和指令转换。`policies/pickplace.py` 中的状态机决定抓取目标。

当前传送带使用位置驱动。`simulation/conveyor.py` 在每个物理子步推进带面上未接触夹爪的罐头。夹爪接触罐头后，传送带停止对该罐头的位置驱动。漏抓后，代码隐藏罐头并按配置延迟重新上料。

### 观测与机械臂指令

`PickPlaceSimulation.reset()` 返回初始观测。`step(command)` 推进一个控制步，返回 `obs, reward, done, info`。

| 数据 | 接口及含义 |
|---|---|
| 仿真时间 | `obs.time`，单位为秒 |
| 机械臂状态 | `obs.arm.eef_pos`、`eef_quat` 和 `eef_rpy` 都对应世界坐标中的 `grip_site`。位置用米，四元数按 `(x, y, z, w)` 排列，欧拉角用弧度。关节状态为 `joint_pos`、`joint_vel` 和 `gripper_qpos`。 |
| 罐头状态 | `obs.can_pos`、`can_quat` 和 `can_visible`；关闭物体观测时位置和姿态为 `None` |
| 场景观测 | `obs.belt_speed`；启用相机观测后，图像位于 `obs.images` |
| 流水线事件 | `info` 中包含带速、罐头是否在带面，以及发生时的 `conveyor_miss`、`conveyor_fed` |

算法通过 `ArmCommand(target_xyz, gripper, target_rpy=...)` 提交指令。`target_xyz` 和可选的 `target_rpy` 指定 `grip_site` 在世界坐标系中的目标位姿。欧拉角顺序为 roll、pitch、yaw，旋转矩阵为 `Rz(yaw) @ Ry(pitch) @ Rx(roll)`。`PandaArm` 将姿态目标转换成 OSC 使用的轴角增量。省略 `target_rpy` 时使用零旋转增量。`gripper` 的范围是 -1 到 1，其中 -1 表示张开，+1 表示闭合。

在 Python 调用策略时可通过 `PickPlaceTuning(target_rpy=...)` 指定姿态目标。外层 `CartesianPID` 处理 XYZ，姿态默认由 OSC 跟踪。两种 PID 策略的 `orientation_pid` 参数可接入外层姿态控制，接口为 `orientation_target(current_xyzw, goal_xyzw, dt)`，返回修正后的世界坐标四元数，并通过 `reset()` 清理状态。回放页面以度显示姿态，记录数据中的欧拉角使用弧度。

## 场景物理参数

以下数值来自当前默认配置和已加载的单机械臂模型。场景 XML 中的坐标、尺寸使用米；盒体 `size` 使用半尺寸。

| 参数 | 当前值 | 定义位置 |
|---|---|---|
| 机械臂 | 1 台 Panda | `simulation/factory_config.py` |
| 控制频率 | 20 Hz，即每控制步 0.05 s | `simulation/factory_config.py` |
| MuJoCo 物理步长 | 0.002 s，默认每控制步 25 个物理子步 | 已加载模型的 `model.opt.timestep` |
| 重力加速度 | `[0, 0, -9.81]` m/s² | MuJoCo 模型选项 |
| 传送带带面 | 长 1.90 m、宽 0.24 m、厚 0.02 m；顶面高度 0.86 m | `envs/xmls/factory_line_arena.xml` 的 `belt_surface` |
| 输送方向与速度 | 沿世界坐标 +Y；默认 0.05 m/s | 带速在 `simulation/factory_config.py`，推进逻辑在 `simulation/conveyor.py` |
| 补料间隔 | 默认 3.0 s | `simulation/factory_config.py` |
| 带面摩擦 | `[0.8, 0.005, 0.0001]`，依次为滑动、扭转和滚动摩擦参数；`condim=4` | 场景 XML 的 `belt_surface` |
| 料箱碰撞几何体摩擦 | `[1, 0.005, 0.0001]` | 场景 XML 的 `bin1`、`bin2` |
| 罐头 | 当前使用 robosuite 的 `CanObject`；输送逻辑使用 0.041 m 半高 | robosuite 物体模型及 `simulation/conveyor.py` |
| Panda 关节 | 7 个手臂关节的干摩擦均为 0.1 N·m；第 1–5 关节阻尼为 0.1，第 6–7 关节为 0.01 N·m·s/rad | robosuite 的 Panda 模型和机器人模型代码 |
| 夹爪 | 两个滑动关节的干摩擦均为 1.0 N，阻尼均为 100 N·s/m；指尖碰撞体摩擦为 `[1, 0.005, 0.0001]` | robosuite 的 `panda_gripper.xml` |

仿真运行参数通过 `FactoryConfig` 设置。场景几何和接触参数由工厂 XML 定义，机械臂和物体的基础模型由 robosuite 提供。重力、物理步长及机械臂参数当前没有集中在 `FactoryConfig` 中。

## 代码位置

| 路径 | 当前职责 |
|---|---|
| [`envs/`](envs/) | 加载工厂场景 XML，组装机械臂、物体和料箱。 |
| [`simulation/`](simulation/) | 推进仿真，采样观测，处理传送带输送和补料。 |
| [`simulation/factory_config.py`](simulation/factory_config.py) | 工厂仿真的机械臂、控制频率、带速和补料时间配置。 |
| [`controllers/panda.py`](controllers/panda.py) | 读取 Panda 的末端和关节状态，将末端目标与夹爪指令转换为 robosuite 动作。 |
| [`policies/pickplace.py`](policies/pickplace.py) | 根据当前观测生成单罐抓取指令。 |
| [`policies/posture_pickplace.py`](policies/posture_pickplace.py) | 按 `can_quat` 区分正立和横放罐头，复用原状态机并补充横放罐夹持窗口判定。 |
| [`run.py`](run.py) | 演示、录像、诊断和流水线验收的统一入口。 |
| [`scripts/`](scripts/) | 演示、诊断和验收的具体实现。 |
| [`scripts/diagnostics.py`](scripts/diagnostics.py) | 环境自检、流水线验收、策略诊断和可达性检查。 |

## 运行现有原型

项目使用 Python 3.10，依赖版本列在 [requirements.txt](requirements.txt)。在项目根目录创建并安装环境：

```powershell
conda create -n mujoco python=3.10 pip
conda activate mujoco
python -m pip install -r requirements.txt
```

Windows 下，robosuite 1.5.1 需要在其 `utils` 目录中加载 MuJoCo DLL。还需要关闭 robosuite 的 EGL 渲染设置。在已激活的 `mujoco` 环境中执行：

```powershell
$packages = python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])"
Copy-Item -LiteralPath (Join-Path $packages 'mujoco\mujoco.dll') -Destination (Join-Path $packages 'robosuite\utils\mujoco.dll')
$macros = Join-Path $packages 'robosuite\macros_private.py'
if (-not (Test-Path -LiteralPath $macros)) {
    Set-Content -LiteralPath $macros -Value 'MUJOCO_GPU_RENDERING = False' -Encoding ascii
}
```

如果 `macros_private.py` 已存在，将其中的 `MUJOCO_GPU_RENDERING` 设为 `False`。自检中的 PyTorch 检测为可选项，基础仿真和演示无需安装 PyTorch。

在项目根目录运行以下命令。`mujoco` 是当前的 Conda 环境名。

`factory` 训练环境使用 Panda、20 Hz 控制频率、0.05 m/s 带速和 3 秒补料间隔。这些参数在 `FactoryConfig` 中定义。单臂演示、验收和回放共用 `envs/xmls/factory_line_arena.xml` 定义的场景几何和接触摩擦。`pipeline` 的场景定义在 `envs/xmls/pipeline.xml`。

```python
from simulation.factory import FactoryLinePickPlace
from simulation.factory_config import FactoryConfig

config = FactoryConfig()
env = FactoryLinePickPlace(config=config, has_offscreen_renderer=False, use_camera_obs=False)
try:
    obs = env.reset()
finally:
    env.close()
```

补料时间按控制步向上取整，实际等待时间最多比配置多一个控制步。

```powershell
# 检查物理仿真与离屏渲染
conda run -n mujoco --no-capture-output python run.py check-env

# 验证三档带速、回收与补料
conda run -n mujoco --no-capture-output python run.py verify

# 打开单臂单罐训练环境
conda run -n mujoco --no-capture-output python run.py demo --scene factory --episodes 1

# 打开三臂流水线测试环境
conda run -n mujoco --no-capture-output python run.py demo --scene pipeline --episodes 1 --belt-speed 0.1

# 无窗口运行三臂混合形态分拣（默认每臂 3 件）
conda run -n mujoco --no-capture-output python run.py demo --scene pipeline-mixed --episodes 1 --seed 0

# 高速多罐演示：0.1 m/s、每色 6 只罐头同时在途，三臂连续并行作业
conda run -n mujoco --no-capture-output python run.py demo --scene pipeline-mixed --belt-speed 0.1 --cans-per-color 6 --seed 0

# 三档带速下验收混合形态分拣
conda run -n mujoco --no-capture-output python run.py benchmark --scene pipeline-mixed --policy mixed-posture --episodes 8

# 无窗口运行静态分拣并录制最后一回合
conda run -n mujoco --no-capture-output python run.py demo --scene static --episodes 10 --no-viewer --record

# 运行策略诊断或候选位置可达性检查
conda run -n mujoco --no-capture-output python run.py diagnose
conda run -n mujoco --no-capture-output python run.py reachability
```

演示的 `--scene` 可选 `factory`、`pipeline`、`pipeline-mixed` 或 `static`。`trace` 支持 `factory` 和 `static`，`benchmark` 支持 `factory`（默认）和 `pipeline-mixed`，`verify` 使用 `factory`。`pipeline-mixed` 演示使用 `mixed-posture` 策略（默认即为该策略），有窗口时持续补料运行。`demo` 的 `--cans-per-color` 默认为 1，仅对 `pipeline` 场景生效；设为 6 时每色 6 只罐头同时在途循环，按颜色轮转补料以减少同色等待，并使用演示专用抓取/等待参数，用于展示三臂连续协同忙线，不影响默认验收条件。`--record` 可与窗口模式一起使用，视频写入 `results/pickplace_demo.mp4`。

