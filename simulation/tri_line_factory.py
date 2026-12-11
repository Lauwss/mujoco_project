# -*- coding: utf-8 -*-
"""三臂并排分拣线环境 TriLinePickPlace。

场景 (envs/xmls/tri_line_arena.xml):
    传送带沿 y 轴延伸 (流向 +y), 带中心 x=-0.195, 带面顶 z=0.86, 长 3.2m
    三台 Panda 基座在带左侧 x=-0.55, y = -0.9 / 0.0 / +0.9 (面朝 +x)
    三个开口盒子在带右侧 x=+0.16, y = -0.9 / 0.0 / +0.9, 内底顶面 z=0.78
    带上有 cereal / milk / can 三样物品循环输送

任务: arm i 抓 items[i] 放进 bin i (1 对 1 固定绑定)
"""
import os

import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import Arena
from robosuite.models.objects import BoxObject, CylinderObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import CustomMaterial
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.transform_utils import convert_quat

XML_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        os.pardir, "envs", "xmls", "tri_line_arena.xml")

# ---- 场景几何 (与 tri_line_arena.xml 严格对应) ----
ARM_Y = (-0.90, 0.00, 0.90)
ARM_BASE_X = -0.55
NUM_ARMS = 3

BELT_CENTER_X = -0.195
BELT_HALF_X = 0.12
BELT_X_MIN, BELT_X_MAX = BELT_CENTER_X - BELT_HALF_X, BELT_CENTER_X + BELT_HALF_X
BELT_TOP_Z = 0.86
BELT_Y_MIN, BELT_Y_MAX = -1.55, 1.60
FEED_Y = -1.55

BIN_X = 0.16
BIN_FLOOR_TOP_Z = 0.78
BIN_TOL_XY = 0.095
BIN_TOL_Z = (0.765, 0.98)

HIDE_POS = np.array([10.0, 10.0, 10.0])

# 待机时机械臂末端停放点: 收到传送带外侧上方, 不遮挡俯视相机
PARK_X, PARK_Z = -0.74, 1.34

ITEM_SPECS = (
    dict(name="cereal", kind="box", size=(0.045, 0.030, 0.060),
         texture="Cereal", rgba=(0.78, 0.62, 0.35, 1.0), init_y=-1.02),
    dict(name="milk", kind="box", size=(0.030, 0.030, 0.045),
         texture="PlasterWhite", rgba=(0.92, 0.92, 0.90, 1.0), init_y=-0.38),
    dict(name="can", kind="cyl", size=(0.030, 0.040),
         texture="Can", rgba=(0.72, 0.12, 0.10, 1.0), init_y=0.30),
)


class TriLineArena(Arena):
    """加载 tri_line_arena.xml"""

    def __init__(self):
        super().__init__(XML_PATH)
        self.configure_location()

    def configure_location(self):
        pass


class TriLinePickPlace(ManipulationEnv):
    """三臂并排分拣线。

    Args:
        belt_speed: 传送带速度 (m/s), 0 表示带不动
        feed_delay_steps: 物品回收后等待多少个控制步再补料
        item_spacing: 补料时与带面其它物品的最小 y 间距
    """

    def __init__(self, belt_speed=0.04, feed_delay_steps=20, item_spacing=0.45,
                 robots=("Panda", "Panda", "Panda"), **kwargs):
        self.belt_speed = float(belt_speed)
        self.feed_delay_steps = int(feed_delay_steps)
        self.item_spacing = float(item_spacing)
        self._items = []
        self._refs = []
        self.miss_count = 0
        self.fed_count = 0
        self.placed = [False] * len(ITEM_SPECS)
        kwargs.setdefault("has_renderer", False)
        kwargs.setdefault("has_offscreen_renderer", True)
        kwargs.setdefault("use_camera_obs", False)
        kwargs.setdefault("ignore_done", True)
        kwargs.setdefault("render_camera", "top")   # 场景里没有 frontview 相机
        super().__init__(robots=list(robots), **kwargs)

    # ------------------------------------------------------------------ 建模
    def _load_model(self):
        super()._load_model()

        for i, y in enumerate(ARM_Y):
            self.robots[i].robot_model.set_base_xpos([ARM_BASE_X, y, 0.0])

        arena = TriLineArena()
        arena.set_origin([0, 0, 0])

        self._items = []
        for spec in ITEM_SPECS:
            mat = CustomMaterial(
                texture=spec["texture"],
                tex_name="tex_" + spec["name"],
                mat_name="mat_" + spec["name"],
                tex_attrib={"type": "2d"},
                mat_attrib={"texrepeat": "2 2", "specular": "0.3", "shininess": "0.2"},
            )
            if spec["kind"] == "box":
                obj = BoxObject(name=spec["name"], size=list(spec["size"]),
                                rgba=list(spec["rgba"]), material=mat,
                                friction=[1.0, 0.01, 0.001])
            else:
                obj = CylinderObject(name=spec["name"], size=list(spec["size"]),
                                     rgba=list(spec["rgba"]), material=mat,
                                     friction=[1.0, 0.01, 0.001])
            self._items.append(obj)

        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self._items,
        )

    # ------------------------------------------------------------- 引用与观测
    def _setup_references(self):
        super()._setup_references()
        self._refs = []
        for i, obj in enumerate(self._items):
            body_id = self.sim.model.body_name2id(obj.root_body)
            jids = [j for j in range(self.sim.model.njnt)
                    if self.sim.model.jnt_bodyid[j] == body_id]
            assert jids, f"{obj.name} 未找到 freejoint"
            jid = jids[0]
            self._refs.append(dict(
                name=obj.name,
                body_id=body_id,
                qpos_adr=self.sim.model.jnt_qposadr[jid],
                qvel_adr=self.sim.model.jnt_dofadr[jid],
                geom_ids=set(self.sim.model.geom_name2id(g) for g in obj.contact_geoms),
                half_h=self._item_half_h(i),
                hidden_steps=0,
                placed=False,
            ))
        self._gripper_geom_ids = []
        for robot in self.robots:
            grip = robot.gripper["right"]
            self._gripper_geom_ids.append(
                set(self.sim.model.geom_name2id(g) for g in grip.contact_geoms)
            )

    @staticmethod
    def _item_half_h(i):
        spec = ITEM_SPECS[i]
        return spec["size"][2] if spec["kind"] == "box" else spec["size"][1]

    def _setup_observables(self):
        observables = super()._setup_observables()
        modality = "object"

        @sensor(modality=modality)
        def item_pos(obs_cache):
            return np.concatenate(
                [np.array(self.sim.data.body_xpos[r["body_id"]]) for r in self._refs])

        @sensor(modality=modality)
        def item_quat(obs_cache):
            return np.concatenate(
                [convert_quat(np.array(self.sim.data.body_xquat[r["body_id"]]), to="xyzw")
                 for r in self._refs])

        @sensor(modality=modality)
        def bin_pos(obs_cache):
            return np.array([[BIN_X, y, BIN_FLOOR_TOP_Z] for y in ARM_Y]).ravel()

        @sensor(modality=modality)
        def item_placed_flag(obs_cache):
            return np.array([1.0 if p else 0.0 for p in self.placed])

        for s in (item_pos, item_quat, bin_pos, item_placed_flag):
            name = s.__name__
            observables[name] = Observable(name=name, sensor=s,
                                           sampling_rate=self.control_freq)
        return observables

    # ------------------------------------------------------------- 物品状态
    def item_index(self, name):
        for i, spec in enumerate(ITEM_SPECS):
            if spec["name"] == name:
                return i
        raise KeyError(name)

    def item_position(self, name):
        return self._item_pos(self.item_index(name))

    def item_visible(self, name):
        return self._item_visible(self.item_index(name))

    def bin_position(self, index):
        return np.array([BIN_X, ARM_Y[index], BIN_FLOOR_TOP_Z])

    def item_in_bin(self, name):
        """物品是否落在它自己的盒子里 (按 1 对 1 绑定)。"""
        i = self.item_index(name)
        p = self._item_pos(i)
        dxy = np.linalg.norm(p[:2] - np.array([BIN_X, ARM_Y[i]]))
        return bool(dxy < BIN_TOL_XY and BIN_TOL_Z[0] < p[2] < BIN_TOL_Z[1])

    def _item_pos(self, i):
        return self.sim.data.body_xpos[self._refs[i]["body_id"]].copy()

    def _item_visible(self, i):
        return np.linalg.norm(self._item_pos(i) - HIDE_POS) > 1.0

    def _in_belt_region(self, i):
        p = self._item_pos(i)
        z_line = BELT_TOP_Z + self._item_half_h(i)
        return (BELT_X_MIN - 0.03 < p[0] < BELT_X_MAX + 0.03
                and abs(p[2] - z_line) < 0.06)

    def _gripper_contact(self, i):
        d = self.sim.data
        geoms = self._refs[i]["geom_ids"]
        for j in range(d.ncon):
            c = d.contact[j]
            a, b = c.geom1, c.geom2
            if a in geoms or b in geoms:
                other = b if a in geoms else a
                for grip in self._gripper_geom_ids:
                    if other in grip:
                        return True
        return False

    def _should_drive(self, i):
        return self._in_belt_region(i) and not self._gripper_contact(i)

    def _place_item(self, i, pos, visible=True):
        r = self._refs[i]
        adr = r["qpos_adr"]
        self.sim.data.qpos[adr:adr + 7] = np.concatenate(
            [np.asarray(pos, dtype=float), [1.0, 0.0, 0.0, 0.0]])
        self.sim.data.qvel[r["qvel_adr"]:r["qvel_adr"] + 6] = 0.0
        self.sim.forward()
        r["hidden_steps"] = self.feed_delay_steps if not visible else 0

    def _freeze_item(self, i):
        r = self._refs[i]
        adr, vadr = r["qpos_adr"], r["qvel_adr"]
        self.sim.data.qpos[adr:adr + 7] = np.concatenate(
            [HIDE_POS, [1.0, 0.0, 0.0, 0.0]])
        self.sim.data.qvel[vadr:vadr + 6] = 0.0

    def _item_belt_line(self, i):
        return BELT_TOP_Z + self._item_half_h(i) + 0.001

    def _re_feed(self, i):
        y = FEED_Y
        others = [self._item_pos(j)[1] for j in range(len(self._refs))
                  if j != i and self._item_visible(j)]
        for _ in range(10):
            if y < BELT_Y_MIN - 0.02:
                return False
            if all(abs(y - oy) >= self.item_spacing for oy in others):
                self._place_item(i, [BELT_CENTER_X, y, self._item_belt_line(i)])
                self._refs[i]["hidden_steps"] = 0
                self.fed_count += 1
                return True
            y -= self.item_spacing
        return False

    # ------------------------------------------------------------- 物理挂钩
    def _pre_action(self, action, policy_step=False):
        for i, r in enumerate(self._refs):
            if r["hidden_steps"] > 0:
                self._freeze_item(i)
            elif self.belt_speed > 0 and self._should_drive(i):
                dt = self.model_timestep
                adr, vadr = r["qpos_adr"], r["qvel_adr"]
                self.sim.data.qpos[adr + 1] += self.belt_speed * dt
                self.sim.data.qpos[adr] = BELT_CENTER_X
                self.sim.data.qpos[adr + 2] = self._item_belt_line(i)
                qv = self.sim.data.qvel
                qv[vadr:vadr + 3] = 0.0
                self.sim.data.qpos[adr + 3:adr + 7] = [1.0, 0.0, 0.0, 0.0]
        super()._pre_action(action, policy_step)

    # ------------------------------------------------------------- 任务判定
    def _check_placed(self, i):
        p = self._item_pos(i)
        dxy = np.linalg.norm(p[:2] - np.array([BIN_X, ARM_Y[i]]))
        z_ok = BIN_TOL_Z[0] < p[2] < BIN_TOL_Z[1]
        if dxy < BIN_TOL_XY and z_ok and not self._gripper_contact(i):
            self._refs[i]["placed"] = True
        return self._refs[i]["placed"]

    def _check_success(self):
        self.placed = [self._check_placed(i) for i in range(len(self._refs))]
        return all(self.placed)

    def reward(self, action=None):
        self._check_success()
        return float(sum(self.placed))

    # ------------------------------------------------------------- step/reset
    def step(self, action):
        obs, reward, done, info = super().step(action)
        info = dict(info or {})

        for i, r in enumerate(self._refs):
            if r["hidden_steps"] > 0:
                r["hidden_steps"] -= 1
                if r["hidden_steps"] <= 0:
                    if self._re_feed(i):
                        info[f"fed_{r['name']}"] = True
                    else:
                        r["hidden_steps"] = 1
                continue

            p = self._item_pos(i)
            fell = p[2] < BELT_TOP_Z - 0.12
            passed = p[1] > BELT_Y_MAX + 0.05
            if fell or passed:
                self.miss_count += 1
                self._freeze_item(i)
                r["hidden_steps"] = self.feed_delay_steps
                info[f"miss_{r['name']}"] = True

        done = self._check_success() if not self.ignore_done else False
        info["items_placed"] = list(self.placed)
        info["miss_count"] = self.miss_count
        return obs, reward, done, info

    def reset(self):
        self.miss_count = 0
        self.fed_count = 0
        self.placed = [False] * len(ITEM_SPECS)
        obs = super().reset()
        # 三样物品按 init_y 摆到带面
        for i, spec in enumerate(ITEM_SPECS):
            self._place_item(i, [BELT_CENTER_X, spec["init_y"], self._item_belt_line(i)])
            self._refs[i]["placed"] = False
        self.park_arms()
        return self._get_observations(force_update=True)

    # ------------------------------------------------------------ 初始姿态
    def park_arms(self, steps: int = 26) -> None:
        """把三条臂收到带子外侧上方, 避免俯视相机被夹爪挡住。

        俯视相机是唯一的视觉传感器, 手臂默认姿态正好压在工位上,
        所以 reset 之后先把末端拉到 (PARK_X, arm_y, PARK_Z) 再交还控制权。
        """
        obs = self._get_observations(force_update=True)
        for _ in range(steps):
            action = np.zeros(self.action_dim, dtype=float)
            parked = True
            for j in range(NUM_ARMS):
                ctrl = self.robots[j].composite_controller.part_controllers["right"]
                target = np.array([PARK_X, ARM_Y[j], PARK_Z])
                delta = target - np.asarray(obs[f"robot{j}_eef_pos"], dtype=float)
                if np.linalg.norm(delta) > 0.02:
                    parked = False
                if getattr(ctrl, "input_ref_frame", "base") == "base":
                    delta = ctrl.origin_ori.T @ delta
                lo = np.asarray(ctrl.output_min[:3], dtype=float)
                hi = np.asarray(ctrl.output_max[:3], dtype=float)
                action[7 * j:7 * j + 3] = np.clip(-1.0 + 2.0 * (delta - lo) / (hi - lo),
                                                  -1.0, 1.0)
            if parked:
                break
            obs, _, _, _ = self.step(action)
