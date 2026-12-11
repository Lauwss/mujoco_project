# 三机械臂传送带分拣线（MuJoCo + robosuite）

本目录是把原来"单臂 PickPlace"的项目改造成**三台 Panda 沿传送带并排分拣**的完整实现，包含：
场景建模、机械臂控制接口（父类 + 三个子类）、图形界面、单目视觉识别、数据采集与神经网络闭环。

---

## 一、干了什么

| 模块 | 内容 | 文件 |
|---|---|---|
| 场景 | 三臂并排 + 循环传送带 + 对面三个托盘 + cereal/milk/can 三件物品 | `simulation/tri_line_factory.py`、`envs/assets/tri_line_arena.xml` |
| 机械臂接口 | 一个父类统一所有控制原语，三个子类只声明"我负责哪个物品、哪个盒子、抓多高" | `controllers/arm_base.py`、`controllers/arm_tasks.py` |
| 图形界面 | 三路相机实时预览、单臂执行、三臂全自动、暂停传送带、重置 | `ui.py` |
| 单目视觉 | 顶部一个相机 + 模板匹配，输出 `{世界坐标: 物品类型}` | `perception/top_view.py`、`perception/template_matcher.py` |
| 神经网络 | 21 维状态 → 7 维动作，含数据采集、训练、在线推理、抓取安全层 | `policies/nn_policy.py`、`policies/grasp_shield.py`、`scripts/*.py` |

改造前的单臂版本仍保留在 `simulation/factory.py`、`simulation/pickplace.py`。

---

## 二、跑起来需要什么

```powershell
# 解释器（已装好 mujoco 3.2.4 + robosuite 1.5.1 + opencv + torch）
C:\Users\30843\Downloads\mujoco\mujoco_project\.venv\Scripts\python.exe

# 每次开新终端都要设，让 import 找得到本目录
cd C:\Users\30843\Downloads\mujoco\mujoco_project\lauwss_mujoco_project
$env:PYTHONPATH = (Get-Location).Path
$py = "C:\Users\30843\Downloads\mujoco\mujoco_project\.venv\Scripts\python.exe"
```

> git 不在 PATH 里，仓库自带了 MinGit：`C:\Users\30843\Downloads\mujoco\mujoco_project\tools\mingit\cmd\git.exe`

---

## 三、场景是怎么定义的

几何全部集中在一个地方，改场景只改常量（`simulation/tri_line_factory.py:28-56`）：

```python
ARM_Y        = (-0.90, 0.00, 0.90)   # 三台机械臂基座的 y 坐标
ARM_BASE_X   = -0.55                 # 基座 x（传送带在我方一侧）
BELT_CENTER_X = -0.195               # 带面中心 x
BELT_HALF_X  = 0.12                  # 带面半宽
BELT_TOP_Z   = 0.86                  # 带面高度
FEED_Y       = -1.55                 # 进料口（带尾）
BIN_X        = 0.16                  # 盒子中心 x（机械臂对面）
BIN_FLOOR_TOP_Z = 0.78               # 盒底高度
BIN_TOL_XY   = 0.095                 # 判定"进盒"的 xy 容差
BIN_TOL_Z    = (0.765, 0.98)         # 判定"进盒"的 z 区间
```

物品排布与归属（`ITEM_SPECS`）：

| 序号 | 物品 | 几何体 | 初始 y | 负责臂 | 盒子 | 抓取高度偏移 |
|---|---|---|---|---|---|---|
| 0 | cereal | 橙棕纸盒 | -1.02 | `CerealArm`(idx 0) | 0 | +0.030 |
| 1 | milk | 白色角包 | -0.30 | `MilkArm`(idx 1) | 1 | +0.012 |
| 2 | can | 红色圆柱罐 | +0.52 | `CanArm`(idx 2) | 2 | +0.020 |

**传送带是位置驱动的**：每步把带上的物品沿 +y 平移 `belt_speed`，落到 `y > FEED_Y + 3.0` 就算漏抓，
`_re_feed()` 把它重新送回进料口，`漏抓/补料` 计数加一（`tri_line_factory.py` 的 `_should_drive`、`_re_feed`）。

---

## 四、机械臂是怎么定义的

### 4.1 父类：`ArmBase`（`controllers/arm_base.py:88`）

父类把"控制一台 Panda"需要的原语全部实现好，子类只填元数据：

```python
class ArmBase(ArmInterface):
    ITEM_NAME = ""          # 我负责哪个物品
    BIN_INDEX = -1          # 我负责哪个盒子
    GRASP_OFFSET_Z = 0.0    # 抓取点相对物品中心的高度
    LIFT_HEIGHT = 0.16      # 抓取前悬停 / 抓取后抬起高度
    DROP_HEIGHT = 0.06      # 放置时相对盒底的高度
```

对外接口（三个子类完全一致）:

| 方法 | 作用 |
|---|---|
| `state() -> ArmState` | 末端位姿、关节角、夹爪开合（`eef_pos/eef_quat/joint_pos/gripper_qpos`） |
| `move_to(xyz, gripper=None, max_steps=80, tol=0.012)` | 直线走到目标点，返回是否到位 |
| `follow(start, via, end, steps_per_segment=…)` | 经过中间点的三段式轨迹（起→经→终） |
| `grasp(steps=12)` / `release(steps=12)` | 闭合 / 张开夹爪（Panda 约定 +1 闭合、-1 张开） |
| `camera_frame(camera=None)` | 取一帧本臂相机图像（已翻正） |
| `run_task(**kwargs) -> dict` | 抓自己的物品 → 放进自己的盒子，返回 `{arm, ok, item, bin, drop, item_final}` |
| `neural_observation(item_pos=None) -> ndarray(21,)` | 给神经网络用的状态向量 |
| `sync(obs)` | 外部直接 `env.step` 后同步观测，否则状态会停在首帧 |

**动作是怎么落到仿真上的**：三臂共享一个 21 维动作向量，每臂占 7 维（3 位移 + 3 姿态 + 1 夹爪）。
`_action(target_xyz, gripper)` 把世界坐标目标点换算成 OSC 控制器的归一化增量：

```python
delta = target - eef_pos                       # 世界系目标差
if ctrl.input_ref_frame == "base":
    delta = ctrl.origin_ori.T @ delta          # 转到基座系
normalized = -1 + 2 * (delta - out_min) / (out_max - out_min)
return concat([clip(normalized,-1,1), zeros(3), [gripper]])
```

目标点可以是坐标，也可以是**函数**（`lambda: env.item_position(...)`），这样传送带在动时每步都重新取物品位置，抓取段才不会追空。

### 4.2 三个子类（`controllers/arm_tasks.py`）

```python
class CerealArm(ArmBase):
    ITEM_NAME, BIN_INDEX = "cereal", 0
    GRASP_OFFSET_Z, LIFT_HEIGHT, DROP_HEIGHT = 0.030, 0.17, 0.070

class MilkArm(ArmBase):
    ITEM_NAME, BIN_INDEX = "milk", 1
    GRASP_OFFSET_Z, LIFT_HEIGHT, DROP_HEIGHT = 0.012, 0.16, 0.060

class CanArm(ArmBase):
    ITEM_NAME, BIN_INDEX = "can", 2
    GRASP_OFFSET_Z, LIFT_HEIGHT, DROP_HEIGHT = 0.020, 0.18, 0.075
```

控制方法完全相同，差别只是**执行的任务**（谁抓什么、放哪、抓多高）。

### 4.3 控制三台臂的示例代码

```python
from ui import build_env                     # 建环境的便捷函数
from controllers import CerealArm, MilkArm, CanArm

env = build_env(belt_speed=0.03, camera_size=640)
env.reset()
arms = [CerealArm(env, 0), MilkArm(env, 1), CanArm(env, 2)]

# 方式一：一条命令跑完整任务（抓取→运输→放置）
for arm in arms:
    print(arm.run_task())

# 方式二：自己编排轨迹（起点 → 经过点 → 终点）
arm = arms[0]
approach = arm.approach_pose()               # 物品上方 LIFT_HEIGHT
grasp    = arm.grasp_pose()                  # 物品上方 GRASP_OFFSET_Z
drop     = arm.drop_pose()                   # 自己盒子盒底上方

arm.move_to(approach)                        # 悬停
arm.follow(approach, (approach + grasp) / 2, grasp, steps_per_segment=14)  # 起→经→终
arm.grasp()                                  # 夹住
arm.follow(approach, approach + [0, 0, 0.10], drop + [0, 0, 0.16])         # 抬走
arm.release()                                # 放开

# 方式三：三臂同时动（各自算 7 维，拼成 21 维一次下发）
import numpy as np
action = np.zeros(env.action_dim)            # action_dim == 21
for i, a in enumerate(arms):
    action[7*i:7*i+7] = a._action(a.grasp_pose(), 1.0)
env.step(action)

# 方式四：在 UI 里点按钮（等价于 run_task）
#   python ui.py
```

`ui.py` 里的"三臂全自动"就是把 `run_task()` 放后台线程跑，期间传送带自动暂停，避免物品跑掉。

---

## 五、怎么拿到数据

### 5.1 结构化观测（仿真真值，最适合监督学习）

```python
from ui import build_env
from controllers import CerealArm
import numpy as np

env = build_env(belt_speed=0.03, camera_size=640)
env.reset()
arm = CerealArm(env, 0)

obs = env._get_observations(force_update=True)
print(obs["robot0_eef_pos"])        # 末端世界坐标 (3,)
print(obs["robot0_eef_quat"])       # 四元数 (4,)
print(obs["robot0_gripper_qpos"])   # 夹爪两指间距 (2,)

print(env.item_position("cereal"))  # 物品世界坐标 (3,)
print(env.bin_position(0))          # 我负责的盒子中心 (3,)
print(env.placed, env.item_in_bin("cereal"))

state = arm.neural_observation()    # (21,) 神经网络输入，见第六节
```

### 5.2 专家轨迹数据集（模仿学习用）

`scripts/collect_dataset.py` 让专家跑任务、逐步记录 `(状态21, 动作7)`：

```powershell
$py scripts/collect_dataset.py --episodes 15 --out data/bc_data.npz
$py scripts/fix_dataset.py data/bc_data.npz      # 就地重算 goal/holding 两段
$py scripts/train_bc.py --data data/bc_data.npz --epochs 300
$py scripts/run_nn_policy.py --episodes 2        # 神经网络闭环
```

采集时做了两件事保证数据有分布：
- `randomize_items(span=0.20)`：物品在带面上随机前后错位 ±10cm
- `jitter_arms(steps=8, scale=0.45)`：专家动作叠加随机扰动，让状态偏离完美轨迹

数据以 `npz`（`states`, `actions`, `episode_id`）+ `csv` 两种格式保存，可直接喂任意框架。

自己写采集循环的最小例子：

```python
from ui import build_env
from controllers import CerealArm
import numpy as np

env = build_env(belt_speed=0.03, camera_size=640)
states, actions = [], []

for ep in range(20):
    env.reset()
    arm = CerealArm(env, 0)
    arm.trace = []                      # 打开轨迹记录
    arm.run_task()                      # 专家执行
    for s, a in arm.trace:              # 每步 (21,), (7,)
        states.append(s); actions.append(a)
    arm.trace = None

np.savez("data/my_data.npz", states=np.array(states, np.float32),
         actions=np.array(actions, np.float32))
print(len(states), "samples")
```

### 5.3 视觉数据（相机图像 + 模板）

见下一节。

---

## 六、摄像头输出的是什么

### 6.1 相机配置

| 相机 | 类型 | 用途 |
|---|---|---|
| `top` | 顶部俯视 | **唯一的识别相机**，模板匹配和世界坐标反投影都用它 |
| `cam0/cam1/cam2` | 各臂腕部 | UI 里给操作者看的近景，不参与识别 |

`top` 是 1024×1024 正方形视场，垂直视场角从模型里读（`fovy≈64°`），覆盖整条传送带。

### 6.2 像素 ↔ 世界坐标

`perception/top_view.py` 的 `TopView` 负责两个方向的换算：

```python
from perception import TopView

view = TopView(env, camera="top", size=1024)
img  = view.render()                       # (1024,1024,3) uint8  RGB，已翻正
u, v = view.world_to_pixel([x, y, z])      # 世界点 -> 像素
xyz  = view.pixel_to_world(u, v, 0.86)     # 像素 + 所在高度 -> 世界点
```

因为它把相机外参/内参解析成了闭式公式，反投影误差在静态时是**毫米级**（实测 1.3–1.6mm）。

### 6.3 模板匹配的输出格式

`TemplateMatcher` 在模板来源那一帧上抠出每件物品的图块，之后每帧做归一化互相关。
返回结果**就是你要的键值对：键 = 物品中心世界坐标，值 = 物品类型**。

```python
from perception import TemplateMatcher, TopView
from simulation.tri_line_factory import ITEM_SPECS

view    = TopView(env, "top", 1024)
matcher = TemplateMatcher(view, ITEM_SPECS)     # threshold=0.45

img0 = view.render()
matcher.capture(env, image=img0, save=True)     # 抠模板 + 存到 perception/templates/

img = view.render()
result, detail = matcher.match(img)

print(result)
# {(-0.1942, -0.9835, 0.92): 'cereal',
#  (-0.195,  -0.3433, 0.905): 'milk',
#  (-0.1952,  0.3393, 0.9):   'can'}

print(detail[0])
# {'type': 'cereal', 'score': 0.98, 'uv': (u, v), 'world': array([...])}

# 只想拿某一类的位置（喂网络用）：
pos = matcher.by_type(img)      # {'cereal': array([...]), 'milk': array([...]), 'can': array([...])}
# 检出不到的类别值为 None
```

两个接口的分工：
- `match(img) -> ({(x,y,z): 类型}, [明细])` —— 需求里的键值对格式
- `by_type(img) -> {类型: (x,y,z)}` —— 反向索引，直接对应三个机械臂的 `item_name`

**为什么反投影能准到毫米**：图像是俯视图，物品高度已知（`ITEM_SPECS` 的尺寸），
反投影平面直接取 `物品中心高度 = BELT_TOP_Z + half_h`，避开了"投影在带面还是盒顶"的歧义。
模板匹配的 `score` 同时起到可见性判据作用（低于阈值判为"不在场上"）。

实测（`scripts/check_perception.py`，三轮）：

| 场景 | cereal 误差 | milk 误差 | can 误差 | 匹配分数 |
|---|---|---|---|---|
| 静态（模板来源帧） | 1.3 mm | 1.6 mm | 1.4 mm | 1.000 |
| 传送带移动 60 步(9cm) | 0.7 mm | 1.9 mm | 1.2 mm | 0.98 / 0.99 |
| 再移动 120 步(18cm) | 6.7 mm | 6.6 mm | 5.0 mm | 0.81 / 0.99 |

（误差随位移增大，是透视投影下模板尺度不匹配造成的，仍在 1cm 内。）

---

## 七、神经网络：定义与训练

### 7.1 状态（21 维，`ArmBase.neural_observation`）

```
[0:3]   末端位置 eef_pos
[3:7]   末端四元数 eef_quat
[7:9]   夹爪两指位置 gripper_qpos
[9:12]  物品 − 末端
[12:15] 盒子 − 末端
[15:18] 阶段目标点 − 末端      ← 由 placed/holding 两个状态位推出
[18]    已归位 placed
[19]    物品在场 visible
[20]    已夹住 holding
```

阶段目标点的规则：`placed → 盒心`；`holding → 盒心上方 0.15`；否则 `物品上方 0.16`。
把高层任务分配交给规则、网络只负责"把末端送到目标点"，闭环才稳。

### 7.2 动作（7 维）

3 维平移（OSC 归一化 −1~1） + 3 维姿态（本任务恒 0） + 1 维夹爪（+1 闭合 / −1 张开）。
每臂 7 维，三臂拼成 21 维送入 `env.step`。

### 7.3 网络与训练

```powershell
$py scripts/collect_dataset.py --episodes 15 --out data/bc_data.npz
$py scripts/fix_dataset.py data/bc_data.npz
$py scripts/train_bc.py --data data/bc_data.npz --epochs 300
$py scripts/run_nn_policy.py --episodes 2 --max-steps 700 --action-scale 0.8
```

`policies/nn_policy.py` 里是 3 层 MLP（21→128→256→7，ReLU），`BCPolicy` 自带
`state_mean/state_std` 归一化，`save/load` 存 `data/bc_policy.pt`。

### 7.4 实际效果（如实记录）

| 链路 | 结果 |
|---|---|
| 专家系统（`run.py tri --episodes 1`） | **3/3 全部进盒，漏抓 0，43.4s** |
| 模板匹配感知 | 三轮全绿，最大误差 6.7mm |
| **BC 神经网络闭环** | **0/3（未达标）** |

已定位的根因（cereal 单臂 trace）：60 步时末端距物品 6cm、90 步物品随夹爪被抬到 z=1.132
（**抓取本身是成功的**），但 120–150 步网络在 `holding=1` 时持续输出 `a[2]=+1.0`，
把末端顶到 z=1.824 后失控回落——**问题在抬升/运输段，不在抓取段**。

已经落地的两处修补：
- `scripts/run_nn_policy.py`：`holding>0.5` 时绕过网络，改用带 ±0.05 限幅的闭环控制器直飞盒子
- `policies/grasp_shield.py`：闭合窗口改为专家实际抓取高度 `[-0.02, +0.045]`（原先错误地要求压到物品中心）

修完仍未收敛，说明还有第二个瓶颈：`holding` 段的"阶段目标点"与网络学到的"抬到 0.16"两个信号打架。
按下面的顺序改收益最大：
1. 训练时只保留"接近 → 闭合"段样本，运输段完全交给确定性控制器；
2. 状态加入 2–3 帧堆叠（单帧 BC 无法判断"该不该闭合"）；
3. 用当前策略跑 DAgger，把失败状态打专家标签回灌。

---

## 八、常用命令速查

```powershell
$py ui.py                                     # 图形界面（三路相机 + 按钮）
$py ui.py --auto                               # 启动后自动跑一次三臂任务
$py ui.py --headless --episodes 1              # 无界面跑一次
$py run.py tri --episodes 1                    # 专家分拣 + MuJoCo 窗口
$py run.py tri --episodes 2 --no-viewer        # 只出数字，不开窗口
$py scripts/check_perception.py                # 模板匹配精度验证
$py scripts/test_tri_line.py                   # 场景/传送带/回收/判定 四点验收
$py scripts/collect_dataset.py --episodes 15   # 采数据
$py scripts/train_bc.py --data data/bc_data.npz
$py scripts/run_nn_policy.py --episodes 2      # 神经网络闭环
```

## 九、目录结构

```
lauwss_mujoco_project/
├── run.py                      命令行入口（check-env / demo / tri / verify …）
├── ui.py                       Tk 界面：三路相机 + 控制按钮
├── controllers/
│   ├── arm_base.py             ★ 父类：所有控制原语 + 21 维状态
│   ├── arm_tasks.py            ★ 三个子类：CerealArm / MilkArm / CanArm
│   ├── servo_expert.py         视觉伺服版专家（备用，未启用）
│   └── panda.py                单臂封装（旧版）
├── simulation/
│   ├── tri_line_factory.py     ★ 三臂场景环境（几何常量 + 传送带 + 判定）
│   ├── factory.py / pickplace.py   改造前的单臂版本
│   └── conveyor.py             传送带物理
├── envs/
│   ├── tri_line_arena.xml      三臂场景 XML（三台 Panda + 传送带 + 三托盘）
│   └── assets/                 贴图
├── perception/
│   ├── top_view.py             ★ 单相机：像素 ↔ 世界坐标
│   ├── template_matcher.py     ★ 模板匹配 → {世界坐标: 类型}
│   └── templates/              抠出来的物品模板（运行时生成）
├── policies/
│   ├── nn_policy.py            ★ MLP + 数据读写
│   ├── grasp_shield.py         抓取安全层（闭合时机 / 抬升 / 超时重试）
│   └── pickplace.py            旧版启发式策略
├── scripts/                    采集/训练/推理/验收脚本
├── data/                       bc_data.npz、bc_policy.pt
└── results/                    截图、视频、评测输出
```

## 十、已知限制

1. **BC 端到端尚未跑通**（0/3），瓶颈见 7.4；专家链路和视觉链路是可用的。
2. 传送带是**位置驱动**（直接改物品位姿），不是摩擦驱动的真实皮带，物品不会因惯性滑动。
3. 三臂之间没有做避让规划，靠基座间距 0.9m 天然分开；同时抓中间区域的相邻物品可能碰。
4. `top` 相机是正交式俯视假设（用固定高度平面反投影），物品高度差异大时误差会到 1cm 量级。
5. 每个 panda 的 `GRASP_OFFSET_Z` 是按当前物体尺寸手工调的，换物体需要重新标定。
