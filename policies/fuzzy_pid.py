"""Fuzzy-PID policy: baseline task state machine + fuzzy-scheduled PID tracking.

结构：::

    PickPlacePolicy  (任务层，状态机不变)
            |
    PIDPolicy        (跟踪层，PID 替代增益 1 的比例映射)
            |
    FuzzyPIDPolicy   (整定层，每步按 |e| 与 |ec| 模糊调整 Kp/Ki/Kd)

用法::

    policy = FuzzyPIDPolicy(sim.drop_xy)
    policy = FuzzyPIDPolicy(sim.drop_xy, gains=PIDGains(kp=8.0, ki=2.0, kd=0.4))
    policy = FuzzyPIDPolicy(sim.drop_xy, enable_fuzzy=False)   # 退化成纯 PID，作对照

调参入口集中在 ``PIDGains`` / ``PIDLimits`` / ``FuzzyScales`` 三个 dataclass，
以及 ``policies/fuzzy.py`` 中的三张 49 条规则表。
"""

import numpy as np

from policies.fuzzy import FuzzyScales, FuzzyTuner
from policies.pid import PIDController, PIDGains, PIDLimits, PIDPolicy, TrackingDebug
from policies.pickplace import PickPlacePolicy, PickPlaceTuning

# OSC_POSE 的 delta 位置输出上限约 0.05 m/step，对应 1 m/s；这里按物理上限放开，
# 避免 PID 的速度限幅本身成为新的瓶颈，让增益整定成为唯一变量。
DEFAULT_TRACKING_LIMITS = PIDLimits(max_speed=1.0)


class FuzzyPIDPolicy(PIDPolicy):
    """PID 跟踪 + 模糊在线整定。"""

    def __init__(
        self,
        drop_xy,
        tuning: PickPlaceTuning | None = None,
        gains: PIDGains | None = None,
        limits: PIDLimits | None = None,
        scales: FuzzyScales | None = None,
        enable_fuzzy: bool = True,
        control_dt: float = 0.05,
    ):
        super().__init__(
            drop_xy,
            tuning=tuning,
            gains=gains,
            limits=limits or DEFAULT_TRACKING_LIMITS,
            control_dt=control_dt,
        )
        # 基准增益：模糊整定始终围绕它调整，避免逐级漂移
        self.base_gains = PIDGains(self.pid.base_gains.kp, self.pid.base_gains.ki, self.pid.base_gains.kd)
        self.tuner = FuzzyTuner(scales)
        self.enable_fuzzy = bool(enable_fuzzy)
        self.last_scale = np.ones(3, dtype=float)   # [Kp_scale, Ki_scale, Kd_scale]

    def _apply_gains(self, error_norm: float, error_rate: float):
        if not self.enable_fuzzy:
            self.pid.set_gains(self.base_gains.kp, self.base_gains.ki, self.base_gains.kd)
            self.last_scale = np.ones(3, dtype=float)
            return

        kp, ki, kd = self.tuner.apply(
            self.base_gains.kp,
            self.base_gains.ki,
            self.base_gains.kd,
            error_norm,
            error_rate,
        )
        self.pid.set_gains(kp, ki, kd)

        self.last_scale = np.array([
            kp / self.base_gains.kp if self.base_gains.kp else 1.0,
            ki / self.base_gains.ki if self.base_gains.ki else 1.0,
            kd / self.base_gains.kd if self.base_gains.kd else 1.0,
        ])


def make_policy(name: str, drop_xy, **kwargs) -> PickPlacePolicy:
    """按名称构造策略，供 benchmark 脚本统一入口。"""
    key = name.strip().lower()
    if key in {"baseline", "p", "pickplace"}:
        return PickPlacePolicy(drop_xy)
    if key == "pid":
        return FuzzyPIDPolicy(drop_xy, enable_fuzzy=False, **kwargs)
    if key in {"fuzzy", "fuzzy_pid", "fuzzypid"}:
        return FuzzyPIDPolicy(drop_xy, enable_fuzzy=True, **kwargs)
    raise ValueError(f"unknown policy: {name!r}, expected baseline / pid / fuzzy_pid")
