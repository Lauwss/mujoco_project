"""Pick-and-place policies based on the current can position."""

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from controllers.cartesian_pid import CartesianPID
from controllers.panda import ArmCommand


@dataclass(frozen=True)
class PickPlaceTuning:
    hover_timeout: int = 120
    grasp_steps: int = 36
    grasp_min_steps: int = 6
    grasp_contact_exit: bool = False
    track_can_on_lift: bool = True
    move_height: float = 1.06
    place_height: float = 0.95
    release_height: float = 0.965
    hover_offset: float = 0.13
    hover_tolerance: float = 0.02
    grasp_offset: float = -0.005
    grasp_tolerance: float = 0.012
    approach_timeout: int = 100
    # 世界坐标系抓取姿态目标（roll, pitch, yaw，弧度）。None 表示不启用姿态通道，
    # OSC 保持零旋转增量，夹爪姿态只由接触反力决定（会一直被顶斜/朝下）。
    target_rpy: tuple[float, float, float] | None = None
    # 基类默认 0：HOVER/DESCEND 路线不需要横向闸门。direct 路线在
    # ``DirectTrackPolicy.default_tuning()`` 里显式打开，作为“已对齐”的判定线，
    # 由该策略的斜向锥改写为连续降高，不做高度冻结。
    lateral_gate: float = 0.0


@dataclass(frozen=True)
class PickPlaceDecision:
    """Task target and transition chosen for the most recent control step."""

    state: str
    next_state: str
    goal_xyz: Sequence[float] | np.ndarray
    reason: str | None = None


class PickPlacePolicy:
    _first_state = "HOVER"
    _track_state = "DESCEND"

    def __init__(self, drop_xy, tuning=PickPlaceTuning()):
        self.drop_xy = np.asarray(drop_xy)
        self.tuning = tuning
        self._state = self._first_state
        self._state_steps = 0
        self.last_decision = None

    @property
    def state(self):
        return self._state

    @property
    def approach_timed_out(self):
        decision = self.last_decision
        return decision is not None and decision.state == self._track_state and decision.reason == "timeout"

    def _enter(self, state):
        self._state = state
        self._state_steps = 0

    def _tracking_target(self, can):
        return can + [0.0, 0.0, self.tuning.grasp_offset]

    def _apply_lateral_gate(self, target, eef):
        """Hold the descent height until the horizontal offset is inside the gate."""
        gate = self.tuning.lateral_gate
        if gate <= 0.0:
            return np.asarray(target, dtype=float), False
        target = np.asarray(target, dtype=float)
        drift = float(np.linalg.norm(target[:2] - np.asarray(eef)[:2]))
        if drift <= gate:
            return target, False
        hold_z = max(float(eef[2]), float(target[2]))
        return np.array([target[0], target[1], hold_z]), True

    def _advance_when_ready(self, next_state, reached, timeout):
        if reached or self._state_steps > timeout:
            self._enter(next_state)
            return "target_reached" if reached else "timeout"
        return None

    def command(self, obs):
        state = self._state
        eef = obs.arm.eef_pos
        can = obs.can_pos
        if can is None:
            raise ValueError("PickPlacePolicy requires the Can_pos object observation")

        if not obs.can_visible:
            self._enter(self._first_state)
            self.last_decision = PickPlaceDecision(state, self._state, eef, "awaiting_feed")
            return ArmCommand(eef, gripper=-1.0)

        self._state_steps += 1
        gripper = -1.0
        reason = None
        if state == "HOVER":
            target = can + [0.0, 0.0, self.tuning.hover_offset]
            reached = np.linalg.norm(target - eef) < self.tuning.hover_tolerance
            reason = self._advance_when_ready(self._track_state, reached, self.tuning.hover_timeout)
        elif state == self._track_state:
            target, gated = self._apply_lateral_gate(self._tracking_target(can), eef)
            if gated:
                reason = "awaiting_alignment"
                if self._state_steps > self.tuning.approach_timeout:
                    self._enter("GRASP")
                    reason = "timeout"
            else:
                reached = np.linalg.norm(target - eef) < self.tuning.grasp_tolerance
                reason = self._advance_when_ready("GRASP", reached, self.tuning.approach_timeout)
        elif state == "GRASP":
            target = eef
            gripper = 1.0
            if (
                self.tuning.grasp_contact_exit
                and obs.grasp_confirmed
                and self._state_steps >= self.tuning.grasp_min_steps
            ):
                self._enter("LIFT")
                reason = "grasp_confirmed"
            elif self._state_steps >= self.tuning.grasp_steps:
                self._enter("LIFT")
                reason = "grasp_window_elapsed"
        elif state == "LIFT":
            lift_xy = can[:2] if self.tuning.track_can_on_lift else eef[:2]
            target = [*lift_xy, 1.08]
            gripper = 1.0
            reason = self._advance_when_ready("MOVE", eef[2] > 1.06, 100)
        elif state == "MOVE":
            target = [*self.drop_xy, self.tuning.move_height]
            gripper = 1.0
            reached = np.linalg.norm(self.drop_xy - eef[:2]) < 0.025
            reason = self._advance_when_ready("PLACE", reached, 150)
        elif state == "PLACE":
            target = [*self.drop_xy, self.tuning.place_height]
            gripper = 1.0
            reason = self._advance_when_ready("RELEASE", eef[2] < self.tuning.release_height, 100)
        elif state == "RELEASE":
            target = eef
            if self._state_steps > 30:
                self._enter("DONE")
                reason = "release_window_elapsed"
        else:
            target = [eef[0], eef[1], 1.05] if eef[2] < 1.045 else eef

        self.last_decision = PickPlaceDecision(state, self._state, target, reason)
        return ArmCommand(target, gripper, target_rpy=self.tuning.target_rpy)


class DirectTrackPolicy(PickPlacePolicy):
    """组长的直接抓取：跳过 HOVER，从 TRACK 直接斜向扑向罐子并夹住。

    与 ``PickPlacePolicy`` 的 HOVER→DESCEND 两段式不同，这里没有高度冻结：
    TRACK 期间水平与垂直由同一条命令同时推进，末端走的是斜线；指端进入
    夹持窗口后立刻闭合，不再等满固定 GRASP 窗口。

    三点让“斜线扑进去”真的夹得住（原版“z 直接指罐心”实测三档带速全
    approach_timeout，最小 3D 余量 21~37 mm，永远进不了 12 mm 窗口）：
    1. 抓取点抬到罐肩（``grasp_z_offset``），指垫掠过罐肩而不是正面顶罐壁；
    2. 高度随横向偏差连续下降（``slope``），偏差越大越保持高位，但不冻结；
    3. 带速前馈把跟踪点前移到拦截位置，消掉横向跟随滞后。
    """

    _first_state = _track_state = "TRACK"

    # 斜向锥：允许高度 = 抓取高度 + slope * 横向偏差（限幅 cone_height_max）。
    # 两件事一起改才能消掉“顶翻”：
    # 1) slope 太小（原 0.15/0.20）时，横向偏差 45 mm 只抬高 7~9 mm，指体碰撞体在
    #    罐肩上缘（末端高出罐心约 44 mm）侧撞罐壁，最深嵌入 4.6~5.0 mm，罐子被顶到
    #    11~14° 后才落进爪间，仿真里就是“被顶了个跟头再被抓住”。
    # 2) slope 直接放大到 1.5 会让远端抬高 200 mm，末端先抬到 1.11 m 再扑下来，
    #    视觉上变成“抬起来悬着”。所以用 cone_height_max 把抬升量限死在 90 mm：
    #    偏差大于 60 mm 时高度已饱和，末端不高于起始高度，只有末段才急降抓取。
    # 实测 3 档带速 18/18 成功，闭合前倾角 2~6°，穿透 ≤1.5 mm（原 12°、-4.9 mm）。
    slope_by_belt_speed = {0.02: 1.5, 0.05: 1.5, 0.10: 1.5}
    slope_default = 1.5
    cone_height_max = 0.09

    # 夹罐肩：闭合点抬到罐心上方 15 mm。
    grasp_z_offset = 0.015

    # 带速前馈：跟踪点沿罐子速度前移 lead 秒，形成拦截点。
    feedforward_lead = 0.06
    velocity_alpha = 0.4

    # OSC 位置环滞后补偿（direct 路线不收敛到固定悬停点，积分必须放闸）。
    pid_gains = {"kp": 40.0, "ki": 50.0, "kd": 0.12, "integral_gate": 0.05}

    @classmethod
    def default_tuning(cls):
        return replace(
            PickPlaceTuning(),
            lateral_gate=0.013,
            grasp_contact_exit=True,
            grasp_min_steps=6,
        )

    def __init__(self, drop_xy, tuning=None, *, control_dt=0.05):
        if tuning is None:
            tuning = self.default_tuning()
        super().__init__(drop_xy, tuning)
        self.pid = CartesianPID(control_dt, **self.pid_gains)
        self._slope = self.slope_default
        self._can_prev = None
        self._time_prev = None
        self._can_velocity = np.zeros(2)

    def _update_can_velocity(self, obs):
        if obs.can_pos is None:
            return
        can = np.asarray(obs.can_pos, dtype=float)
        if self._can_prev is not None:
            dt = max(float(obs.time) - float(self._time_prev), 1e-6)
            raw = (can[:2] - self._can_prev) / dt
            self._can_velocity = (
                1.0 - self.velocity_alpha
            ) * self._can_velocity + self.velocity_alpha * raw
        self._can_prev = can[:2].copy()
        self._time_prev = float(obs.time)

    def _tracking_target(self, can):
        """拦截点：罐子当前位置 + 前馈超前量，高度落在罐肩。"""
        can = np.asarray(can, dtype=float)
        aim = can[:2] + self._can_velocity * self.feedforward_lead
        return np.array([aim[0], aim[1], can[2] + self.grasp_z_offset])

    def _apply_lateral_gate(self, target, eef):
        """斜向接近锥：高度随横向偏差连续下降，不做高度冻结。"""
        target = np.asarray(target, dtype=float)
        drift = float(np.linalg.norm(target[:2] - np.asarray(eef, dtype=float)[:2]))
        cone_z = float(target[2]) + min(self._slope * drift, self.cone_height_max)
        return np.array([target[0], target[1], cone_z]), drift > self.tuning.lateral_gate

    def command(self, obs):
        tracking = self.state == self._track_state and obs.can_visible
        if tracking:
            belt = round(float(obs.belt_speed), 3)
            self._slope = self.slope_by_belt_speed.get(belt, self.slope_default)
            self._update_can_velocity(obs)
        command = super().command(obs)
        if not tracking:
            self.pid.reset()
            return command
        target = self.pid.position_target(obs.arm.eef_pos, command.target_xyz)
        return ArmCommand(target, command.gripper, target_rpy=command.target_rpy)

