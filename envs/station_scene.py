"""工厂上料 / 分拣工位场景（纯 MuJoCo，无机器人）的唯一来源。

场景几何、相机与生成逻辑集中在这里，`build_xml()` 输出 MJCF 文本，
`load_model()` 直接得到 `mujoco.MjModel`，供 `run.py station`、
`factory_station/view_scene.py` 和 `factory_station/render_views.py` 共用。

坐标约定：x 向右，y 向前（朝主视角），z 向上，单位米，地面 z=0。
场景是静态布局（无自由关节、无机器人），用于给后续多机械臂工位提供
统一的视觉与尺寸基准。改尺寸只改下面 6 个字典，然后重新生成 XML。
"""

import math
import os
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATION_DIR = PROJECT_ROOT / "factory_station"
STATION_XML = STATION_DIR / "factory_station.xml"
TEXTURE_DIR = Path(__file__).resolve().parent / "textures"
MESH_FILE = STATION_DIR / "meshes" / "conveyor_a08.obj"

# ---------------- 尺寸参数（改这里即可调整布局） ----------------
BELT = dict(x0=-2.80, x1=3.20, width=0.60, top=0.85, thick=0.02)
CHUTE = dict(top_x=-3.79, top_z=1.42, angle_deg=30.0, length=1.12, width=0.44)
BASKET = dict(pos=(3.58, 0.0), size=(0.46, 0.38), height=0.34, wall=0.015)
TABLES = dict(y=0.64, xs=(-1.00, 0.92, 2.84), w=0.72, d=0.56, h=0.75, top_th=0.035)
SHELF = dict(y=-2.05, x0=-3.20, width=6.40, depth=0.38, height=1.85, tiers=(0.35, 0.95, 1.55))
ROOM = dict(x=5.30, y=2.60, wall_h=3.20)

# 传送带外观：True = 用 factory_station/meshes/conveyor_a08.obj（NVIDIA Isaac Sim 资产，已转 OBJ）
#             False = 用纯程序化 box/cylinder
# 缺文件时会自动回退到程序化版本
USE_REAL_MESH = False

MATS = {
    "metal": 'rgba="0.62 0.64 0.67 1" specular="0.55" shininess="0.45"',
    "dark_metal": 'rgba="0.28 0.30 0.33 1" specular="0.4" shininess="0.3"',
    "belt": 'rgba="0.10 0.10 0.11 1" specular="0.15" shininess="0.2"',
    "roller": 'rgba="0.72 0.73 0.75 1" specular="0.7" shininess="0.6"',
    "wood": 'rgba="0.70 0.52 0.33 1" specular="0.1" shininess="0.1"',
    "plastic_blue": 'rgba="0.13 0.32 0.72 1" specular="0.25" shininess="0.2"',
    "plastic_green": 'rgba="0.16 0.55 0.30 1" specular="0.25" shininess="0.2"',
    "plastic_orange": 'rgba="0.85 0.45 0.10 1" specular="0.25" shininess="0.2"',
    "shelf": 'rgba="0.55 0.57 0.60 1" specular="0.5" shininess="0.4"',
}

VIEWS = ("front", "side", "top", "overview")


def _rel(target: Path, base: Path) -> str:
    """XML 内部引用用相对路径，场景文件夹整体搬走也不会丢贴图。"""
    return Path(os.path.relpath(target, base)).as_posix()


def box(name, pos, size, mat=None, euler=None, rgba=None, extra=""):
    attrs = f'name="{name}" type="box" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" ' \
            f'size="{size[0]:.4f} {size[1]:.4f} {size[2]:.4f}"'
    if euler:
        attrs += f' euler="{euler[0]:.3f} {euler[1]:.3f} {euler[2]:.3f}"'
    if mat:
        attrs += f' material="{mat}"'
    if rgba:
        attrs += f' rgba="{rgba}"'
    if extra:
        attrs += " " + extra
    return f"      <geom {attrs}/>"


def cyl(name, pos, radius, half_len, mat, euler=None):
    a = f'name="{name}" type="cylinder" pos="{pos[0]:.4f} {pos[1]:.4f} {pos[2]:.4f}" ' \
        f'size="{radius:.4f} {half_len:.4f}" material="{mat}"'
    if euler:
        a += f' euler="{euler[0]:.3f} {euler[1]:.3f} {euler[2]:.3f}"'
    return f"      <geom {a}/>"


def camera(name, pos, target, fovy=45.0):
    pos = np.asarray(pos, float)
    target = np.asarray(target, float)
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    if np.linalg.norm(right) < 1e-6:      # 正俯视时改用 y 轴做参考
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    up2 = np.cross(right, fwd)
    return (f'    <camera name="{name}" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
            f'xyaxes="{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} '
            f'{up2[0]:.4f} {up2[1]:.4f} {up2[2]:.4f}" fovy="{fovy}"/>')


def build_xml(out_path=STATION_XML):
    """生成工位场景的 MJCF 文本；贴图 / 网格按 out_path 位置写相对路径。"""
    out_path = Path(out_path).resolve()
    base = out_path.parent
    floor_tex = _rel(TEXTURE_DIR / "light-gray-floor-tile.png", base)
    wall_tex = _rel(TEXTURE_DIR / "light-gray-plaster.png", base)
    mesh_rel = _rel(MESH_FILE, base)
    use_mesh = USE_REAL_MESH and MESH_FILE.is_file()

    L = []
    L.append('<mujoco model="factory_station">')
    L.append('  <compiler angle="degree"/>')
    L.append('  <option timestep="0.002" gravity="0 0 -9.81"/>')
    L.append('  <visual>')
    L.append('    <global offwidth="1280" offheight="960"/>')
    L.append('    <headlight ambient="0.38 0.38 0.40" diffuse="0.55 0.55 0.55" specular="0.1 0.1 0.1"/>')
    L.append('    <quality shadowsize="4096"/>')
    L.append('  </visual>')
    L.append('  <asset>')
    L.append(f'    <texture name="floor_tex" type="2d" file="{floor_tex}"/>')
    L.append(f'    <texture name="wall_tex" type="2d" file="{wall_tex}"/>')
    L.append('    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.82 0.86 0.92" rgb2="0.45 0.50 0.58" width="512" height="3072"/>')
    L.append('    <material name="floor" texture="floor_tex" texrepeat="7 6" texuniform="true" reflectance="0.12"/>')
    L.append('    <material name="wall" texture="wall_tex" texrepeat="5 3" texuniform="true"/>')
    L.append('    <material name="wood" rgba="0.68 0.49 0.31 1" specular="0.08" shininess="0.1"/>')
    for k, v in MATS.items():
        if k != "wood":
            L.append(f'    <material name="{k}" {v}/>')
    if use_mesh:
        # 原生包围盒 2.719 x 1.150 x 1.166 m -> 缩放到本场景带长/带宽/带高
        sx = (BELT["x1"] - BELT["x0"]) / 2.719
        sy = BELT["width"] / 1.150
        sz = BELT["top"] / 1.166
        L.append(f'    <mesh name="conveyor_mesh" file="{mesh_rel}" '
                 f'scale="{sx:.4f} {sy:.4f} {sz:.4f}"/>')
    L.append('  </asset>')
    L.append('  <worldbody>')

    # ---------- 地面 / 墙面 ----------
    L.append('    <geom name="floor" type="plane" size="6.2 3.8 0.1" material="floor"/>')
    for sx, nm in ((-1, "wall_left"), (1, "wall_right")):
        L.append(box(nm, (sx * ROOM["x"], 0.0, ROOM["wall_h"] / 2),
                     (0.06, ROOM["y"], ROOM["wall_h"] / 2), mat="wall", extra='contype="1" conaffinity="1"'))
    # 背墙（货架后侧，矮一点当背景）
    L.append(box("wall_back", (0.0, -ROOM["y"], ROOM["wall_h"] / 2),
                 (ROOM["x"], 0.06, ROOM["wall_h"] / 2), mat="wall"))

    # ---------- 灯光 ----------
    L.append('    <light name="key" pos="1.8 -1.2 3.2" dir="-0.5 0.35 -1" directional="true" '
             'diffuse="0.75 0.75 0.72" specular="0.25 0.25 0.25" castshadow="true"/>')
    L.append('    <light name="fill" pos="-2.2 2.0 2.6" dir="0.55 -0.5 -0.8" directional="true" '
             'diffuse="0.35 0.38 0.42" specular="0.1 0.1 0.1" castshadow="false"/>')

    # ---------- 传送带 ----------
    x0, x1, w, top, th = BELT["x0"], BELT["x1"], BELT["width"], BELT["top"], BELT["thick"]
    cx = (x0 + x1) / 2
    L.append('    <body name="conveyor" pos="0 0 0">')
    if use_mesh:
        # 视觉：真实网格（原生 x 范围 [-2.719, 0]，缩放后平移使左端落在 x0）
        L.append(f'      <geom name="conveyor_visual" type="mesh" mesh="conveyor_mesh" '
                 f'pos="{x1:.4f} 0 0" rgba="0.60 0.63 0.67 1" contype="0" conaffinity="0"/>')
        # 碰撞：不可见盒（带面），后续加机器人时用
        L.append(f'      <geom name="belt_collision" type="box" pos="{cx:.4f} 0 {top - th:.4f}" '
                 f'size="{(x1 - x0) / 2:.4f} {w / 2:.4f} {th:.4f}" '
                 f'rgba="0 0 0 0" contype="1" conaffinity="1"/>')
    else:
        L.append(box("belt_surface", (cx, 0.0, top - th), ((x1 - x0) / 2, w / 2, th), mat="belt"))
        # 侧导轨
        for sy in (-1, 1):
            L.append(box(f"rail_{'l' if sy < 0 else 'r'}", (cx, sy * (w / 2 + 0.02), top + 0.05),
                         ((x1 - x0) / 2, 0.02, 0.05), mat="metal"))
        # 滚筒
        n_roll = max(11, int((x1 - x0) / 0.20))
        for i in range(n_roll):
            rx = x0 + (i + 0.5) * (x1 - x0) / n_roll
            L.append(cyl(f"roller_{i}", (rx, 0.0, top - 0.055), 0.042, w / 2 - 0.01, "roller",
                         euler=(90, 0, 0)))
        # 机架
        for sy in (-1, 1):
            L.append(box(f"frame_{'l' if sy < 0 else 'r'}", (cx, sy * (w / 2 + 0.03), top - 0.16),
                         ((x1 - x0) / 2 + 0.03, 0.03, 0.07), mat="dark_metal"))
        # 支腿
        for sx in (-1, 1):
            for sy in (-1, 1):
                L.append(box(f"leg_{sx}_{sy}", (cx + sx * ((x1 - x0) / 2 - 0.08), sy * (w / 2 - 0.04), (top - 0.2) / 2),
                             (0.035, 0.035, (top - 0.2) / 2), mat="dark_metal"))
    # 皮带上的待识别物品（沿长带分布）
    L.append(box("item_can_box", (-2.45, 0.02, top + 0.06), (0.05, 0.05, 0.06), mat="plastic_blue"))
    L.append(cyl("item_can", (-1.55, -0.03, top + 0.065), 0.032, 0.065, "plastic_orange"))
    L.append(box("item_box2", (-0.60, 0.03, top + 0.05), (0.07, 0.05, 0.05), mat="plastic_green"))
    L.append(cyl("item_can2", (0.35, -0.02, top + 0.06), 0.028, 0.06, "plastic_blue"))
    L.append(box("item_box3", (2.50, 0.02, top + 0.05), (0.06, 0.05, 0.05), mat="plastic_orange"))
    L.append('    </body>')

    # ---------- 进料滑轨（左侧，斜向下到带上沿） ----------
    ang = math.radians(CHUTE["angle_deg"])
    ang_deg = CHUTE["angle_deg"]
    tlen, tw = CHUTE["length"], CHUTE["width"]
    tx, tz = CHUTE["top_x"], CHUTE["top_z"]
    # 滑轨本体：原点在顶端，局部 +x 沿斜面向下（euler 绕 y 正向 = 向 +x 下降）
    L.append(f'    <body name="inlet_chute" pos="{tx:.4f} 0 {tz:.4f}" euler="0 {ang_deg:.2f} 0">')
    L.append(box("chute_floor", (tlen / 2, 0.0, 0.0), (tlen / 2, tw / 2, 0.012), mat="metal"))
    for sy in (-1, 1):
        L.append(box(f"chute_wall_{'l' if sy < 0 else 'r'}",
                     (tlen / 2, sy * (tw / 2 + 0.012), 0.06),
                     (tlen / 2, 0.012, 0.06), mat="metal"))
    L.append('    </body>')
    # 滑轨支撑腿
    mid_x = tx + math.cos(ang) * tlen / 2
    mid_z = tz - math.sin(ang) * tlen / 2
    for sy in (-1, 1):
        leg_h = max(mid_z - 0.08, 0.05)
        L.append(box(f"chute_leg_{sy}", (mid_x, sy * (tw / 2 + 0.02), leg_h / 2),
                     (0.02, 0.02, leg_h / 2), mat="dark_metal"))
    # 顶部料斗（开口朝上）
    hx, hz = tx - 0.04, tz
    L.append(box("hopper_bottom", (hx, 0.0, hz + 0.02), (0.18, tw / 2, 0.012), mat="metal"))
    for sy in (-1, 1):
        L.append(box(f"hopper_wall_y_{'l' if sy < 0 else 'r'}",
                     (hx, sy * (tw / 2 + 0.012), hz + 0.10), (0.18, 0.012, 0.09), mat="metal"))
    for sx in (-1, 1):
        L.append(box(f"hopper_wall_x_{sx}", (hx + sx * 0.18, 0.0, hz + 0.10),
                     (0.012, tw / 2, 0.09), mat="metal"))

    # ---------- 出料篮（右侧，传送带末端下方） ----------
    bx, by = BASKET["pos"]
    hw, hd, bh, wt = BASKET["size"][0] / 2, BASKET["size"][1] / 2, BASKET["height"], BASKET["wall"]
    L.append('    <body name="outlet_basket" pos="0 0 0">')
    L.append(box("basket_bottom", (bx, by, wt), (hw, hd, wt), mat="plastic_green"))
    for sy in (-1, 1):
        L.append(box(f"basket_wall_y_{'l' if sy < 0 else 'r'}", (bx, by + sy * (hd - wt), bh / 2),
                     (hw, wt, bh / 2), mat="plastic_green"))
    for sx in (-1, 1):
        L.append(box(f"basket_wall_x_{sx}", (bx + sx * (hw - wt), by, bh / 2),
                     (wt, hd - wt, bh / 2), mat="plastic_green"))
    L.append('    </body>')

    # ---------- 三张分拣桌 + 置物盒 ----------
    tw, td, tht, tth = TABLES["w"], TABLES["d"], TABLES["h"], TABLES["top_th"]
    for ti, tx in enumerate(TABLES["xs"]):
        ty = TABLES["y"]
        L.append(f'    <body name="table_{ti}" pos="0 0 0">')
        L.append(box(f"table_top_{ti}", (tx, ty, tht - tth), (tw / 2, td / 2, tth), mat="wood"))
        for sx in (-1, 1):
            for sy in (-1, 1):
                L.append(box(f"table_leg_{ti}_{sx}_{sy}", (tx + sx * (tw / 2 - 0.05), ty + sy * (td / 2 - 0.05), (tht - tth) / 2),
                             (0.022, 0.022, (tht - tth) / 2), mat="dark_metal"))
        # 桌面子板（可选，提升质感）
        L.append(box(f"table_shelf_{ti}", (tx, ty, 0.28), (tw / 2 - 0.03, td / 2 - 0.03, 0.012), mat="metal"))
        # 置物盒：3 个小分类盒
        box_y_cols = (-0.18, 0.0, 0.18)
        for bi, dy in enumerate(box_y_cols):
            cxx, cyy = tx + 0.14, ty + dy
            bw, bd, bhh, bwt = 0.09, 0.075, 0.075, 0.008
            mat = ("plastic_blue", "plastic_green", "plastic_orange")[bi]
            L.append(box(f"sortbox_{ti}_{bi}_bottom", (cxx, cyy, tht + bwt), (bw, bd, bwt), mat=mat))
            for sy in (-1, 1):
                L.append(box(f"sortbox_{ti}_{bi}_y{sy}", (cxx, cyy + sy * (bd - bwt), tht + bhh / 2),
                             (bw, bwt, bhh / 2), mat=mat))
            for sx in (-1, 1):
                L.append(box(f"sortbox_{ti}_{bi}_x{sx}", (cxx + sx * (bw - bwt), cyy, tht + bhh / 2),
                             (bwt, bd - bwt, bhh / 2), mat=mat))
        # 桌上一个待识别物
        L.append(cyl(f"table_item_{ti}", (tx - 0.18, ty, tht + 0.06), 0.03, 0.06, "plastic_orange"))
        L.append('    </body>')

    # ---------- 背景货架 + 展示物品 ----------
    sx0 = SHELF["x0"]
    s_w, s_d, s_h = SHELF["width"], SHELF["depth"], SHELF["height"]
    sy0, sy1 = SHELF["y"], SHELF["tiers"]
    L.append('    <body name="shelf" pos="0 0 0">')
    # 两块侧板 + 背板
    for i, sx in enumerate((sx0, sx0 + s_w)):
        L.append(box(f"shelf_side_{i}", (sx, sy0, s_h / 2), (0.02, s_d / 2, s_h / 2), mat="shelf"))
    L.append(box("shelf_back", (sx0 + s_w / 2, sy0 - s_d / 2, s_h / 2), (s_w / 2, 0.012, s_h / 2), mat="shelf"))
    # 层板
    for ti, tz in enumerate(sy1):
        L.append(box(f"shelf_tier_{ti}", (sx0 + s_w / 2, sy0, tz), (s_w / 2, s_d / 2, 0.015), mat="shelf"))
    # 展示物品：每层 5 个，颜色/形状各异
    colors = ["plastic_blue", "plastic_green", "plastic_orange", "metal", "dark_metal"]
    for ti, tz in enumerate(sy1):
        for k in range(9):
            ix = sx0 + 0.40 + k * 0.70
            mat = colors[(ti + k) % len(colors)]
            if (ti + k) % 3 == 0:
                L.append(cyl(f"shelf_item_{ti}_{k}", (ix, sy0 + 0.02, tz + 0.09), 0.045, 0.09, mat))
            elif (ti + k) % 3 == 1:
                L.append(box(f"shelf_item_{ti}_{k}", (ix, sy0 + 0.02, tz + 0.075), (0.055, 0.045, 0.075), mat=mat))
            else:
                L.append(box(f"shelf_item_{ti}_{k}", (ix, sy0 + 0.02, tz + 0.05), (0.08, 0.045, 0.05), mat=mat))
    L.append('    </body>')

    # ---------- 货架两端的两辆推车 ----------
    for cname, cx0 in (("cart_left", -4.15), ("cart_right", 4.15)):
        cy0 = SHELF["y"]
        L.append(f'    <body name="{cname}" pos="0 0 0">')
        # 脚轮（圆柱轴沿 y）
        for sx in (-1, 1):
            for sy in (-1, 1):
                L.append(cyl(f"{cname}_wheel_{sx}_{sy}", (cx0 + sx * 0.33, cy0 + sy * 0.20, 0.045),
                             0.045, 0.02, "dark_metal", euler=(90, 0, 0)))
        # 下层板 + 上层台面
        L.append(box(f"{cname}_deck_low", (cx0, cy0, 0.12), (0.34, 0.22, 0.012), mat="metal"))
        L.append(box(f"{cname}_deck", (cx0, cy0, 0.26), (0.40, 0.25, 0.018), mat="plastic_blue"))
        # 四根立柱
        for sx in (-1, 1):
            for sy in (-1, 1):
                L.append(box(f"{cname}_post_{sx}_{sy}", (cx0 + sx * 0.37, cy0 + sy * 0.23, 0.55),
                             (0.015, 0.015, 0.29), mat="metal"))
        # 上层护栏（三面，把手侧留空）
        for sy in (-1, 1):
            L.append(box(f"{cname}_rail_{sy}", (cx0, cy0 + sy * 0.23, 0.84), (0.38, 0.012, 0.012), mat="metal"))
        L.append(box(f"{cname}_rail_end", (cx0 - 0.37, cy0, 0.84), (0.012, 0.23, 0.012), mat="metal"))
        # 把手
        for sy in (-1, 1):
            L.append(box(f"{cname}_handle_post_{sy}", (cx0 + 0.37, cy0 + sy * 0.23, 0.93),
                         (0.012, 0.012, 0.09), mat="dark_metal"))
        L.append(box(f"{cname}_handle_bar", (cx0 + 0.37, cy0, 1.02), (0.012, 0.24, 0.012), mat="dark_metal"))
        L.append('    </body>')

    # ---------- 相机：主视角(正) / 侧视 / 俯视 ----------
    L.append(camera("front", (0.0, 8.60, 3.00), (0.0, 0.55, 0.85), fovy=52))
    L.append(camera("side", (5.00, 1.30, 2.40), (0.0, 0.55, 0.90), fovy=55))
    L.append(camera("top", (0.0, 0.60, 9.60), (0.0, 0.60, 0.0), fovy=58))
    L.append(camera("overview", (6.6, 6.4, 3.8), (0.0, 0.4, 0.9), fovy=52))

    L.append('  </worldbody>')
    L.append('</mujoco>')
    return "\n".join(L) + "\n"


def write_xml(out_path=STATION_XML):
    """生成并写入 XML，返回写入路径。"""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_xml(out_path), encoding="utf-8", newline="\n")
    if USE_REAL_MESH and not MESH_FILE.is_file():
        print(f"WARN: 缺少 {_rel(MESH_FILE, PROJECT_ROOT)}，已回退到程序化传送带")
    return out_path


def load_model(xml_path=STATION_XML):
    """加载工位场景，供 viewer / 离屏渲染使用。"""
    import mujoco

    xml_path = Path(xml_path)
    if not xml_path.is_file():
        raise SystemExit(f"找不到 {xml_path}，请先运行 factory_station/build_scene.py 生成")
    return mujoco.MjModel.from_xml_path(str(xml_path))


def main(argv=None):
    """python -m envs.station_scene [输出路径]：重新生成 XML 并打印编译信息。"""
    import mujoco

    argv = list(sys.argv[1:] if argv is None else argv)
    out = Path(argv[0]) if argv else STATION_XML
    path = write_xml(out)
    model = load_model(path)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)]
    print(f"written: {path}")
    print(f"compile OK: nbody={model.nbody} ngeom={model.ngeom} ncam={model.ncam} "
          f"ntex={model.ntex} cameras={names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
