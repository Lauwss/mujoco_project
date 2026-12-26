"""Baseline pick-and-place state machine with Cartesian PID tracking."""

import os
from dataclasses import dataclass, replace

import numpy as np

from controllers.cartesian_pid import CartesianPID
from policies.fuzzy import FuzzyScales, FuzzyTuner
from policies.pickplace import PickPlacePolicy, PickPlaceTuning

# PID 跟踪滞后较小，缩短前瞻时间以免指垫碰到罐顶前沿。
PID_TUNING = replace(PickPlaceTuning(), grasp_contact_steps=6, horizontal_lookahead_seconds=0.1)

# 用 Kp 的相对增量调节比例增益和速度上限，Ki、Kd 保持不变。
FUZZY_UNIT_SCALES = FuzzyScales(kp_span=1.0, ki_span=0.0, kd_span=0.0, e_max=0.02, ec_max=0.80)


@dataclass(frozen=True)
class GainTier:
    """按带速划分的调度档位：带速决定调度幅度，误差与变化率决定调度用量。"""

    base_kp: float
    kp_span: float      # Kp 相对基准值最多上浮的比例
    speed_span: float   # PID 输出限幅相对 1.0 m/s 最多上浮的比例


# 慢速档 speed_span 为 0：罐头仍在传送带上时输出限幅不可放大，否则追踪会撞落罐头。
SLOW_TIER = GainTier(base_kp=45.0, kp_span=0.10, speed_span=0.00)
MID_TIER = GainTier(base_kp=45.0, kp_span=0.15, speed_span=1.00)
FAST_TIER = GainTier(base_kp=60.0, kp_span=0.20, speed_span=1.00)


class BaselinePIDPolicy(PickPlacePolicy):
    """Apply PID in every phase, retaining the tracking gain tier during transport."""

    mid_belt_speed = 0.03
    fast_speed = 0.075
    # 带速只在追踪罐头的阶段可见，搬运阶段的插值速度不代表传送带速度。
    speed_aware_states = ("HOVER", "DESCEND")

    # 关闭模糊调度后仍按带速选择基础增益。
    fuzzy_default = os.environ.get("PID_FUZZY_GAIN", "1").strip() != "0"

    def __init__(self, drop_xy, tuning=PID_TUNING, *, control_dt=0.05, fuzzy=None, orientation_pid=None):
        super().__init__(drop_xy, tuning)
        self.control_dt = control_dt
        self.pid = CartesianPID(control_dt, orientation_pid=orientation_pid)
        self.fuzzy = self.fuzzy_default if fuzzy is None else bool(fuzzy)

        self._last_task_state = None
        self._previous_goal_xy = None
        self._previous_error_norm = None
        self._tuner = FuzzyTuner(FUZZY_UNIT_SCALES)
        self._tier = SLOW_TIER

    def _select_tier(self, goal_xyz):
        """Latch the belt tier while tracking the can, then reuse it for the whole cycle."""
        goal_xy = np.asarray(goal_xyz, dtype=float)[:2]
        previous = self._previous_goal_xy
        self._previous_goal_xy = goal_xy.copy()
        if previous is None or self.state not in self.speed_aware_states:
            return self._tier
        speed = float(np.linalg.norm(goal_xy - previous)) / self.control_dt
        if speed <= self.mid_belt_speed:
            self._tier = SLOW_TIER
        elif speed <= self.fast_speed:
            self._tier = MID_TIER
        else:
            self._tier = FAST_TIER
        return self._tier

    def _schedule_factor(self, obs, command):
        """Return the fuzzy scheduling factor d in [0, 1] for this step."""
        error = np.asarray(command.target_xyz, dtype=float) - np.asarray(obs.arm.eef_pos, dtype=float)
        error_norm = float(np.linalg.norm(error))
        previous = self._previous_error_norm
        self._previous_error_norm = error_norm
        if previous is None:
            return 0.0
        error_rate = (error_norm - previous) / self.control_dt
        scaled_kp, _, _ = self._tuner.apply(1.0, 0.0, 0.0, error_norm, error_rate)
        return float(np.clip(scaled_kp - 1.0, 0.0, 1.0))

    def command(self, obs):
        command = super().command(obs)
        if self.state != self._last_task_state:
            self.pid.reset()
            self.pid.max_speed = CartesianPID.max_speed
            self._last_task_state = self.state
            self._previous_goal_xy = None
            self._previous_error_norm = None

        tier = self._select_tier(command.target_xyz)
        if self.fuzzy:
            factor = self._schedule_factor(obs, command)
            self.pid.kp = tier.base_kp * (1.0 + tier.kp_span * factor)
            self.pid.max_speed = CartesianPID.max_speed * (1.0 + tier.speed_span * factor)
        else:
            self.pid.kp = tier.base_kp
            self.pid.max_speed = CartesianPID.max_speed

        return self._limit_grasp_descent(self.pid.pose_target(obs.arm, command))
