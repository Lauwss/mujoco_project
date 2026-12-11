# 工厂上料/分拣工位场景（MuJoCo，独立版）

一个自包含的 MuJoCo 工厂场景：中间一条长传送带，左侧倾斜滑轨进料、右侧末端下方出料篮，
传送带一侧并排三张分拣桌（桌上有分类置物盒），背后是展示用货架，两侧墙面、地面贴图，
带 4 个预置相机（front / side / top / overview）。

> 文件夹内所有路径都是相对的，**整个文件夹可以随便拷贝/移动**，双击 `run_view.cmd` 即可打开。

## 快速开始

| 操作 | 方式 |
|---|---|
| 打开 3D 窗口 | 双击 `run_view.cmd`（或 `python view_scene.py`） |
| 重新渲染 4 张预览图 | 双击 `run_render.cmd`（输出到 `results/`） |
| 改尺寸后重新生成场景 | 双击 `run_build.cmd`（重新生成 `factory_station.xml`） |

3D 窗口操作：**左键拖动**旋转、**滚轮**缩放、**右键拖动**平移；
左侧面板往下滚的 **Camera** 下拉可切 `front / side / top / overview`；关窗口退出。

## 命令行打开（复制即用）

先进入场景文件夹：

```bat
cd /d C:\Users\A\Desktop\mujoco\factory_station
```

打开 3D 窗口（默认使用模型里的 `overview` 相机）：

```bat
python view_scene.py
```

指定相机视角（`front` / `side` / `top` / `overview`）：

```bat
python view_scene.py front
python view_scene.py side
python view_scene.py top
python view_scene.py overview
```

如果 `python` 不在 PATH（或没有装 mujoco），直接用项目自带的环境：

```bat
"..\mujoco_project\miniconda3\envs\mujoco\python.exe" view_scene.py
"..\mujoco_project\miniconda3\envs\mujoco\python.exe" view_scene.py side
```

不切换目录、用绝对路径直接开（`view_scene.py` 内部按脚本位置找 XML，跟 cwd 无关）：

```bat
python "C:\Users\A\Desktop\mujoco\factory_station\view_scene.py"
```

重新渲染 4 张预览图 / 重新生成场景：

```bat
python render_views.py
python build_scene.py
```

> 窗口打开后想自由旋转：左侧面板 **Camera → Free**，然后左键拖动旋转、滚轮缩放、右键平移；
> 关掉窗口程序即退出。

## 依赖

- Python 3.10+
- `pip install mujoco numpy imageio`

启动器会优先用 PATH 里的 python；如果没有，会尝试用旁边的项目环境
`..\mujoco_project\miniconda3\envs\mujoco\python.exe`。两者都没有时会提示安装方法。

## 目录结构

```
factory_station/
├── factory_station.xml    # 场景本体（MJCF，可直接用 MuJoCo 打开）
├── build_scene.py         # 生成器：顶部 6 个尺寸字典 = 全部可调参数
├── view_scene.py          # 打开 3D 窗口
├── render_views.py        # 渲染 front/side/top/overview 预览图
├── run_view.cmd           # 双击打开 3D 窗口
├── run_render.cmd         # 双击渲染预览图
├── run_build.cmd          # 双击重新生成 XML
├── meshes/                # 传送带真实网格 conveyor_a08.obj（NVIDIA Isaac Sim 资产）
├── textures/              # 地面 / 墙面贴图（XML 相对引用）
├── results/               # 预览图输出
└── README.md
```

## 场景规格

| 元素 | 规格 |
|---|---|
| 传送带 | 长 6.0 m（x −2.8 ~ +3.2）× 宽 0.6 m，带面高 0.85 m；30 根滚筒 + 侧导轨 + 机架支腿（纯程序化几何） |
| 进料滑轨 | 30° 斜面，顶端料斗 x=−3.79 / z=1.42 m，底端接传送带左端上沿（x=−2.8, z=0.86） |
| 出料篮 | 0.46 × 0.38 × 0.34 m，位于传送带右端下方地面（x=3.58） |
| 分拣桌 | 3 张，0.72 × 0.56 × 桌面高 0.75 m；中心 x = −1.00 / 0.92 / 2.84 m（第一张右沿与带末端 x=3.2 齐平） |
| 桌间净空 | 1.20 m（桌沿到桌沿） |
| 两端余量 | 左：带始（−2.8）到最左桌沿（−1.36）= 1.44 m；右：最右桌沿（3.2）与带末端（3.2）齐平 |
| 桌后沿 ↔ 导轨 | 2 cm（紧贴传送带侧导轨） |
| 置物盒 | 每桌 3 个分类盒（蓝/绿/橙）+ 1 个待识别物 |
| 货架 | 宽 6.4 × 深 0.38 × 高 1.85 m，三层，每层 9 件展示物 |
| 推车 | 2 辆，0.8 × 0.5 × 1.0 m（蓝色台面 + 金属框 + 4 脚轮 + 把手），放在货架左右两端（x=±4.15, y=−2.05） |
| 房间 | 宽 10.6 × 深 5.2 m，左右墙 + 背墙，墙高 3.2 m |
| 相机 | front（正视）/ side（侧视）/ top（俯视）/ overview（斜视） |

## 调整尺寸

打开 `build_scene.py`，顶部这几个字典就是全部参数，改完跑 `run_build.cmd`：

```python
BELT   = dict(x0=-3.20, x1=3.20, width=0.60, top=0.85, thick=0.02)
CHUTE  = dict(top_x=-4.19, top_z=1.42, angle_deg=30.0, length=1.12, width=0.44)
BASKET = dict(pos=(3.58, 0.0), size=(0.46, 0.38), height=0.34, wall=0.015)
TABLES = dict(y=0.64, xs=(-2.20, 0.0, 2.20), w=0.72, d=0.56, h=0.75, top_th=0.035)
SHELF  = dict(y=-2.05, x0=-3.20, width=6.40, depth=0.38, height=1.85, tiers=(0.35, 0.95, 1.55))
ROOM   = dict(x=5.30, y=2.60, wall_h=3.20)
```

坐标系：x 向右、y 向前（朝正视角）、z 向上，单位米，地面 z=0。

## 真实网格（可选，默认关闭）

- **来源**：传送带外观用 NVIDIA Isaac Sim 6.2 自带资产 `ConveyorBelt_A08.usd`
  （通过 SimScene 的 `nvidia-usd-search` 目录检索到），用 `usd-core` 烘焙世界变换后转成 `meshes/conveyor_a08.obj`：
  85 个网格 / 316,778 顶点 / 331,343 三角面 / 18.9 MB。
- **缩放**：原生 2.719 × 1.150 × 1.166 m → 本场景 6.0 × 0.6 × 0.85 m
  （x×2.207、y×0.522、z×0.729，y 方向压缩会让滚筒略扁）。
- **许可**：该资产在 NVIDIA 资产库中未标注明确许可（SimScene 返回 `license: unknown`），
  仅作本地演示；对外发布前请自行确认授权。
- **开关**：`build_scene.py` 顶部 `USE_REAL_MESH`，**当前为 `False`（默认程序化传送带）**；
  改成 `True` 即切换成真实网格；若删掉 `meshes/conveyor_a08.obj`，会自动回退程序化版本。
## 说明

- 当前是**静态场景**（无自由关节、无机器人）：传送带、桌子、货架都是固定几何，方便后续加机器人/工件时直接复用。
- 贴图通过 XML 相对路径 `textures/` 引用，移动文件夹后仍可正常加载。
- MuJoCo 被动 viewer 启动时会自动对准模型，`view_scene.py` 已等 2 秒后再设置视角；想换视角用 Camera 下拉或鼠标操作。
