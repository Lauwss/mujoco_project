# -*- coding: utf-8 -*-
"""机械臂控制接口与公共父类。

设计:
    ArmInterface  —— 纯接口, 规定所有机械臂对外暴露的能力:
                     move_to / follow(起点, 经过点, 终点) / grasp / release /
                     camera_frame / state / run_task
    ArmBase       —— 父类, 实现三台机械臂完全一致的那部分:
                     动作切片 (三臂共 21 维, 第 i 臂占 [7i, 7i+7))、
                     OSC_POSE 误差到归一化动作的映射、闭环移动、三点插值、
                     夹爪开合、相机取图。
    ArmCereal / ArmMilk / ArmCan —— 三个子类, 只改"执行任务不一样"的部分:
                     抓哪个物品、放进哪个盒子、抓取高度和放置策略。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

DEFAULT_STEPS_PER_SEGMENT = 24


@dataclass(frozen=True)
class ArmState:
    """单台机械臂的当前状态 (世界坐标, 单位 m / rad)。"""

    index: int
    name: str
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    joint_pos: np.ndarray
    gripper_qpos: np.ndarray


class ArmInterface(ABC):
    """机械臂控制接口。三台机械臂对外表现完全一致。"""

    @property
    @abstractmethod
    def name(self) -> str:
        """机械臂名称, 例如 'cereal-arm'。"""

    @property
    @abstractmethod
    def item_name(self) -> str:
        """该臂负责抓取的物品名 (cereal / milk / can)。"""

    @property
    @abstractmethod
    def bin_index(self) -> int:
        """该臂对应的盒子序号。"""

    @abstractmethod
    def state(self) -> ArmState:
        """读取当前状态。"""

    @abstractmethod
    def move_to(self, target_xyz: Sequence[float], gripper: Optional[float] = None,
                max_steps: int = 80, tol: float = 0.012) -> bool:
        """闭环移动到目标点, 返回是否在容差内到位。"""

    @abstractmethod
    def follow(self, start: Sequence[float], via: Sequence[float],
               end: Sequence[float], gripper: Optional[float] = None,
               steps_per_segment: int = DEFAULT_STEPS_PER_SEGMENT) -> bool:
        """按 起点 -> 经过点 -> 终点 的三点轨迹运动 (每段线性插值)。"""

    @abstractmethod
    def grasp(self, steps: int = 12) -> None:
        """闭合夹爪。"""

    @abstractmethod
    def release(self, steps: int = 12) -> None:
        """张开夹爪。"""

    @abstractmethod
    def camera_frame(self, camera: Optional[str] = None) -> np.ndarray:
        """取一张手眼/工位相机图像 (已翻正, RGB, uint8)。"""

    @abstractmethod
    def run_task(self, **kwargs) -> dict:
        """执行该臂的完整任务, 返回结果字典。"""


class ArmBase(ArmInterface):
    """三台机械臂共用的控制实现。

    Args:
        env: TriLinePickPlace 实例
        index: 臂序号 0/1/2, 决定动作切片与机器人键前缀
        item_name: 负责的物品
        bin_index: 对应的盒子序号
        camera: 默认相机名
    """

    ITEM_NAME = ""
    BIN_INDEX = -1
    GRASP_OFFSET_Z = 0.0   # 抓取点相对物品中心的高度偏移
    LIFT_HEIGHT = 0.16     # 抓取后抬升高度
    DROP_HEIGHT = 0.06     # 放置时相对盒底的高度
    GRASP_APPROACH_Z = 0.16  # 神经网络输入里"接近物品"的阶段目标高度
    BIN_APPROACH_Z = 0.15    # 神经网络输入里"接近盒子"的阶段目标高度

    def __init__(self, env, index: int, camera: Optional[str] = None):
        self.env = env
        self.index = int(index)
        self.camera = camera or f"cam{self.index}"
        self._obs = None
        self._gripper = 1.0   # +1 闭合 / -1 张开 (Panda 约定)
        self.trace = None     # 设为 list 时, 每个控制步记录 (状态, 动作)
        self._refresh()

    # ------------------------------------------------------------ 接口属性
    @property
    def name(self) -> str:
        return f"{self.ITEM_NAME}-arm"

    @property
    def item_name(self) -> str:
        return self.ITEM_NAME

    @property
    def bin_index(self) -> int:
        return self.BIN_INDEX

    # ------------------------------------------------------------ 神经网络接口
    def sync(self, obs) -> None:
        """外部直接 env.step 之后同步最新观测, 保证 neural_observation 是最新状态。"""
        self._obs = obs

    def neural_observation(self, item_pos=None) -> np.ndarray:
        """21 维状态向量, 供策略网络使用 (与部署时完全一致)。

        [eef_pos(3), eef_quat(4), gripper_qpos(2),
         物品相对末端(3), 盒子相对末端(3), 阶段目标点相对末端(3),
         已归位(1), 物品在场(1), 已夹住(1)]

        阶段目标点由"已归位 / 已夹住"两个状态位推断, 把高层任务分配
        交给规则, 网络只负责把末端送到目标点, 闭环才稳定。
        """
        state = self.state()
        item = (np.asarray(item_pos, dtype=float) if item_pos is not None
                else np.asarray(self.env.item_position(self.item_name), dtype=float))
        bin_pos = np.asarray(self.env.bin_position(self.bin_index), dtype=float)
        holding = 1.0 if (float(item[2]) > 0.95
                          and float(np.linalg.norm(item - state.eef_pos)) < 0.16) else 0.0
        placed = 1.0 if self.env.placed[self.bin_index] else 0.0
        if placed > 0.5:
            goal = np.asarray(bin_pos, dtype=float)
        elif holding > 0.5:
            goal = np.asarray(bin_pos, dtype=float) + np.array([0.0, 0.0, self.BIN_APPROACH_Z])
        else:
            goal = np.asarray(item, dtype=float) + np.array([0.0, 0.0, self.GRASP_APPROACH_Z])
        return np.concatenate([
            state.eef_pos,
            state.eef_quat,
            state.gripper_qpos,
            item - state.eef_pos,
            bin_pos - state.eef_pos,
            goal - state.eef_pos,
            [placed],
            [1.0 if self.env.item_visible(self.item_name) else 0.0],
            [holding],
        ]).astype(np.float32)

    # ------------------------------------------------------------ 动作封装
    def _refresh(self) -> dict:
        if self._obs is None:
            self._obs = self.env._get_observations(force_update=True)
        return self._obs

    def _key(self, suffix: str) -> str:
        return f"robot{self.index}_{suffix}"

    def state(self) -> ArmState:
        obs = self._refresh()
        return ArmState(
            index=self.index,
            name=self.name,
            eef_pos=np.asarray(obs[self._key("eef_pos")], dtype=float).copy(),
            eef_quat=np.asarray(obs[self._key("eef_quat")], dtype=float).copy(),
            joint_pos=np.asarray(obs[self._key("joint_pos")], dtype=float).copy(),
            gripper_qpos=np.asarray(obs[self._key("gripper_qpos")], dtype=float).copy(),
        )

    def _arm_controller(self):
        robot = self.env.robots[self.index]
        return robot.composite_controller.part_controllers["right"]

    def _action(self, target_xyz: Sequence[float], gripper: float) -> np.ndarray:
        """把世界坐标目标点映射成 21 维动作里属于本臂的 7 维。"""
        ctrl = self._arm_controller()
        target = np.asarray(target_xyz, dtype=float).reshape(3)
        delta = target - self.state().eef_pos
        if getattr(ctrl, "input_ref_frame", "base") == "base":
            delta = ctrl.origin_ori.T @ delta
        out_min = np.asarray(ctrl.output_min[:3], dtype=float)
        out_max = np.asarray(ctrl.output_max[:3], dtype=float)
        span = np.where(np.abs(out_max - out_min) < 1e-9, 1.0, out_max - out_min)
        normalized = -1.0 + 2.0 * (delta - out_min) / span
        return np.concatenate([np.clip(normalized, -1.0, 1.0), np.zeros(3),
                               [float(np.clip(gripper, -1.0, 1.0))]])

    def _step(self, target_xyz, gripper=None) -> dict:
        """推进一步仿真: 本臂去目标点, 其余臂保持不动。"""
        grip = self._gripper if gripper is None else gripper
        action7 = self._action(target_xyz, grip)
        if self.trace is not None:
            self.trace.append((self.neural_observation(), np.asarray(action7, dtype=np.float32)))
        full = np.zeros(self.env.action_dim, dtype=float)
        start = 7 * self.index
        full[start:start + 7] = action7
        obs, _, _, info = self.env.step(full)
        self._obs = obs
        return info

    # ------------------------------------------------------------ 运动原语
    def _resolve(self, point) -> np.ndarray:
        """目标点可以是坐标, 也可以是一个每步重新求值的函数 (跟踪传送带上的物品)。"""
        value = point() if callable(point) else point
        return np.asarray(value, dtype=float).reshape(3)

    def move_to(self, target_xyz, gripper=None, max_steps=80, tol=0.012) -> bool:
        for _ in range(int(max_steps)):
            self._step(self._resolve(target_xyz), gripper)
            if np.linalg.norm(self._resolve(target_xyz) - self.state().eef_pos) < tol:
                return True
        return np.linalg.norm(self._resolve(target_xyz) - self.state().eef_pos) < tol * 3

    def follow(self, start, via, end, gripper=None,
               steps_per_segment=DEFAULT_STEPS_PER_SEGMENT) -> bool:
        ok = self.move_to(start, gripper)
        for a, b in ((start, via), (via, end)):
            for k in range(1, int(steps_per_segment) + 1):
                t = k / float(steps_per_segment)
                self._step(self._resolve(a) * (1.0 - t) + self._resolve(b) * t, gripper)
        return np.linalg.norm(self._resolve(end) - self.state().eef_pos) < 0.02 and ok

    def grasp(self, steps=12) -> None:
        for _ in range(int(steps)):
            self._step(self.state().eef_pos, 1.0)
        self._gripper = 1.0

    def release(self, steps=12) -> None:
        for _ in range(int(steps)):
            self._step(self.state().eef_pos, -1.0)
        self._gripper = -1.0

    def camera_frame(self, camera=None) -> np.ndarray:
        cam = camera or self.camera
        obs = self.env._get_observations(force_update=True)
        self._obs = obs
        img = obs.get(f"{cam}_image")
        if img is None:
            raise KeyError(f"相机 {cam} 没有图像, 请用 use_camera_obs=True 建环境")
        return np.asarray(img)[::-1]   # robosuite 图像上下翻转, 此处翻正

    # ------------------------------------------------------------ 任务骨架
    def grasp_pose(self) -> np.ndarray:
        """抓取点: 物品中心上方 GRASP_OFFSET_Z。"""
        item = self.env.item_position(self.item_name)
        return item + np.array([0.0, 0.0, self.GRASP_OFFSET_Z])

    def approach_pose(self) -> np.ndarray:
        return self.grasp_pose() + np.array([0.0, 0.0, self.LIFT_HEIGHT])

    def drop_pose(self) -> np.ndarray:
        return self.env.bin_position(self.bin_index) + np.array([0.0, 0.0, self.DROP_HEIGHT])

    # ---- 传送带在动, 抓取段必须每步重新取物品位置 (返回可调用对象) ----
    def tracking_grasp_pose(self):
        return lambda: self.env.item_position(self.item_name) + np.array(
            [0.0, 0.0, self.GRASP_OFFSET_Z])

    def tracking_approach_pose(self):
        return lambda: self.env.item_position(self.item_name) + np.array(
            [0.0, 0.0, self.LIFT_HEIGHT])

    def run_task(self, **kwargs) -> dict:
        """抓自己的物品 -> 放进自己的盒子。"""
        if not self.env.item_visible(self.item_name):
            return dict(arm=self.name, ok=False, reason=f"{self.item_name} 不在场上")

        approach = self.tracking_approach_pose()
        grasp = self.tracking_grasp_pose()
        drop = self.drop_pose()
        above_drop = drop + np.array([0.0, 0.0, 0.16])

        self.release(6)
        self.move_to(approach)
        self.follow(approach, lambda: (self._resolve(approach) + self._resolve(grasp)) / 2.0,
                    grasp, steps_per_segment=14)
        self.grasp()
        mid = (self._resolve(approach) + above_drop) / 2.0 + np.array([0.0, 0.0, 0.10])
        self.follow(approach, mid, above_drop)
        self.follow(above_drop, above_drop + np.array([0.0, 0.0, -0.05]), drop,
                    steps_per_segment=18)
        self.release()
        for _ in range(10):                       # 让物品在盒里落定
            self._step(self.state().eef_pos, -1.0)
        self.move_to(above_drop)
        placed = bool(self.env.placed[self.bin_index]) or self.env.item_in_bin(self.item_name)
        return dict(arm=self.name, ok=placed, item=self.item_name, bin=self.bin_index,
                    drop=drop.tolist(),
                    item_final=np.round(self.env.item_position(self.item_name), 3).tolist())
