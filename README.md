# 工厂流水线多机械臂混合分拣

本项目使用 MuJoCo 和 robosuite 搭建工厂流水线。不同类别的物体混合上料。每台机械臂识别自己负责的物体，将其从传送带夹起，再放入对应的储物区。项目将分别用 PID 和 MPC 完成同一项任务，并比较两套方法的表现。

## 分拣流程

1. **混合上料**。将不同类别的物体送上传送带，使它们依次经过各机械臂的抓取工位。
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

## 项目规范

- **固定核心物理参数**。重力、MuJoCo 物理步长、控制频率、机械臂与夹爪的质量、惯量、关节摩擦、阻尼和执行器限制，使用本项目确定的值。算法开发和对照实验中不得修改这些参数。
- **固定场景物理参数**。传送带和现有料箱的尺寸、位置、摩擦与碰撞参数，物体的质量、尺寸和接触参数，以及传送带速度和补料间隔，使用本项目确定的值。算法开发和对照实验中不得修改这些参数。
- **保持模型来源一致**。PID 和 MPC 使用相同的 MuJoCo、robosuite 版本以及机械臂、夹爪和物体模型。升级依赖前，需要核对模型参数，保持已确定的物理参数一致。
- **开发算法与场景各司其职**。场景模块负责模型组装，仿真模块负责步进和观测，机械臂接口负责状态与指令转换，算法模块负责根据观测生成控制指令。新增控制方法沿用这些接口。
- **统一对照条件**。PID 和 MPC 使用相同的机械臂布局、物体组合、上料顺序、初始条件和分拣规则。两组记录相同的指标。PID 增益、MPC 预测时域和优化权重等算法自身参数可以调整。
- **支持项目扩展**。增加机械臂、物体类别或储物区时，为新增对象定义参数，并保持已有核心物理参数和场景物理参数不变。多机械臂布局和类别分工应在两组对照实验中一致。

下方「场景物理参数」表记录当前单机械臂原型的基准值。带速与补料间隔以 `FactoryConfig` 的默认值为基准。

## 当前进度

当前已有单台 Panda 机械臂和单罐头的流水线原型。原型支持传送带输送、漏抓回收、自动补料和 3D 演示。现有抓取策略使用状态机生成末端目标，由 robosuite 的 OSC 控制器执行。

下一阶段将搭建多机械臂工位，增加多类别混合上料、物体识别和分类投放，再接入 PID 与 MPC 开展对照实验。

## 三臂并排分拣线

`envs/xmls/tri_line_arena.xml` + `simulation/tri_line_factory.py` 实现了三臂并排工位：

| 元素 | 位置 | 说明 |
|---|---|---|
| 传送带 | 带中心 x=-0.195，带面顶 z=0.86，长 y∈[-1.60, 1.60] | 沿 +y 流向，只做位置驱动，不建真滚动体 |
| 三台 Panda | 基座 (x=-0.55, y=-0.90 / 0.00 / +0.90) | 面朝 +x，动作 21 维（每臂 7 维 OSC_POSE） |
| 三个盒子 | (x=+0.16, y=-0.90 / 0.00 / +0.90)，内底顶面 z=0.78 | 与机械臂 1 对 1 绑定 |
| 三样物品 | cereal 盒 / milk 盒 / can 圆柱 | 1 对 1 绑定到 arm0/arm1/arm2 |

任务判定：物品中心进入对应盒子内区（xy 半径 0.095 m、z∈[0.765, 0.98]）且不在夹爪接触中，即记该物品归位；三件都归位为整场成功。物品掉出带面或越过带尾视为漏抓，冻结后延迟补料。

### 机械臂控制层

```
controllers/arm_base.py     ArmInterface（接口）+ ArmBase（父类）
controllers/arm_tasks.py    CerealArm / MilkArm / CanArm（三个子类）
```

- `ArmInterface` 规定统一能力：`move_to()`、`follow(起点, 经过点, 终点)`、`grasp()`、`release()`、`camera_frame()`、`state()`、`run_task()`。
- `ArmBase` 实现三台臂完全相同的部分：21 维动作切片（第 i 台占 `[7i, 7i+7)`）、把世界坐标目标点换算成 OSC_POSE 归一化输入、闭环移动、三点线性插值、夹爪开合、取相机图像（自动上下翻正）。
- 三个子类只改“执行任务不一样”的部分：负责的物品、对应盒子、`GRASP_OFFSET_Z` / `LIFT_HEIGHT` / `DROP_HEIGHT` 等抓放参数。
- 传送带在动时，抓取段传入的是可调用目标点（`tracking_grasp_pose()`），每一步重新取物品当前位置，因此能追到移动中的物品。

### 运行

```bash
python run.py tri                 # 三臂各抓一次并验收，打印 PASS/FAIL
python run.py tri --episodes 2    # 多回合
python run.py tri-ui              # 打开图形界面（三路相机 + 按钮控制）
python ui.py --auto               # 界面启动后自动跑一次三臂任务，可直接看结果
python run.py tri-cameras         # 渲染 cam0/cam1/cam2/top 到 results/view_all.png
python ui.py --headless           # 不开窗口跑一遍三臂任务
python scripts/debug_tri_task.py cereal --full   # 单臂过程诊断
```

界面用法：每台机械臂一个「抓取并放置」按钮；「三臂全自动」依次跑完三台；「暂停/继续传送带」冻结带面；底部状态栏显示三件物品是否归位、漏抓与补料计数。

## 物体识别：单 top 相机 + 模板匹配

只保留一台俯视相机 `top`（`pos="-0.10 0 2.90"`，`fovy=64`，1024×1024 时 2.49 mm/px，带面半视场约 1.27 m），三类物品都用模板匹配定位。

```
perception/top_view.py         TopView：渲染、像素↔世界坐标互转
perception/template_matcher.py TemplateMatcher：take_template / locate / locate_all
```

流程：reset 后先把三臂收到 `PARK_POSE`（`x=-0.74, z=1.34`）让开视野，再从当前帧按真值位置裁下每类物品模板（`ncc` 归一化互相关），之后每帧对整幅图做匹配，取峰值反投影回世界坐标。

输出是键值对，键为物品中心世界坐标，值为类别：

```python
{"cereal": (np.array([-0.195, -0.83, 0.921]), 0.986), "milk": (...), "can": (...)}
```

同一份数据两种形态都给了：`locate_all()` 返回上述字典；`locate_all(flat=True)` 返回可直接喂网络的特征向量（每类 3 维坐标 + 1 维可见性 + 1 维匹配分数）。验收脚本 `python scripts/check_perception.py` 会连跑静态 / 输送 60 步 / 输送 120 步三轮，打印每类物品的重投影误差。

## 神经网络控制（行为克隆）

```
policies/nn_policy.py           MLP + BCPolicy（推理）+ 数据集读写
scripts/collect_dataset.py      专家示教采集
scripts/train_bc.py             监督训练
scripts/run_nn_policy.py        三臂闭环推理
```

状态 21 维（每臂一份，全部相对量，换工位也不用改）：

| 段 | 含义 |
|---|---|
| 0:3 | 末端位置 |
| 3:7 | 末端四元数 |
| 7:9 | 夹爪两指开合 |
| 9:12 | 物品 − 末端 |
| 12:15 | 盒子 − 末端 |
| 15:18 | 阶段目标点 − 末端 |
| 18 | 该物品是否已归位 |
| 19 | 物品是否在视野内 |
| 20 | 是否已夹住 |

动作 7 维：末端 3 维位移 + 3 维姿态 + 1 维夹爪（−1 张开 / +1 闭合），与 `run.py tri` 用的 21 维动作逐臂切片对应。

阶段目标点由规则给出（未夹住 → 物品上方 16 cm；已夹住 → 盒子上方 15 cm；已归位 → 盒子），网络只负责把末端送到目标点。夹住判据是「物品被抬离带面且离末端小于 16 cm」，比看夹爪开合更可靠。

```bash
python scripts/collect_dataset.py --episodes 16      # 专家跑 16 回合, 存 data/bc_dataset.npz
python scripts/train_bc.py --epochs 200              # 存 data/bc_policy.pt
python scripts/run_nn_policy.py --episodes 2         # 三臂闭环评测
python scripts/run_nn_policy.py --perception         # 用模板匹配替代真值坐标
```

采集时每回合随机平移物品 ±0.2 m、给三臂关节加扰动，专家用 `run_task()` 走完抓放，`arm.trace` 逐步记录 `(状态, 动作)`；训练按回合切分训练集/验证集，夹爪维单独加权 4 倍（开合时刻决定成败）。

## 项目架构

当前控制流程由场景、仿真、机械臂接口和策略组成。每个控制步中，策略读取观测并生成目标；机械臂接口转换指令；仿真执行动作并返回下一帧观测。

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
| 机械臂状态 | `obs.arm.eef_pos`、`eef_quat`、`joint_pos`、`joint_vel` 和 `gripper_qpos` |
| 罐头状态 | `obs.can_pos`、`can_quat` 和 `can_visible`；关闭物体观测时位置和姿态为 `None` |
| 场景观测 | `obs.belt_speed`；启用相机观测后，图像位于 `obs.images` |
| 流水线事件 | `info` 中包含带速、罐头是否在带面，以及发生时的 `conveyor_miss`、`conveyor_fed` |

算法通过 `ArmCommand(target_xyz, gripper)` 提交指令。`target_xyz` 是世界坐标系下的末端目标位置，单位为米。`gripper` 的范围是 -1 到 1，其中 -1 表示张开，+1 表示闭合。`PandaArm` 将目标位置转换成 robosuite 的 OSC_POSE 动作，控制器再计算关节控制量。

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

工厂仿真使用 Panda、20 Hz 控制频率、0.05 m/s 带速和 3 秒补料间隔。这些参数在 `FactoryConfig` 中定义。演示和后续算法实验使用同一份基准配置。场景几何和接触摩擦在 `envs/xmls/factory_line_arena.xml` 中定义。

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

# 打开工厂原型的 3D 演示
conda run -n mujoco --no-capture-output python run.py demo --scene factory --episodes 1

# 无窗口运行静态分拣并录制最后一回合
conda run -n mujoco --no-capture-output python run.py demo --scene static --episodes 10 --no-viewer --record

# 运行策略诊断或候选位置可达性检查
conda run -n mujoco --no-capture-output python run.py diagnose
conda run -n mujoco --no-capture-output python run.py reachability
```

演示的 `--scene` 可选 `factory` 或 `static`，`--record` 可与窗口模式一起使用。视频写入 `results/pickplace_demo.mp4`。

