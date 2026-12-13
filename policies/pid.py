"""Incremental PID tracking layer for the outer end-effector loop.

The inner robosuite OSC_POSE controller is left untouched. This module only
replaces the constant-gain position mapping in ``PandaArm.to_action`` (which is
effectively a P controller with gain 1) by a tunable PID that outputs a
*desired velocity*, later converted into the next ``target_xyz``.

Control law (per axis)::

    u = Kp * e + Ki * integral(e) + Kd * de/dt      # desired velocity [m/s]
    target = eef + clip(u * dt, -max_step, +max_step)

``PIDController.compute`` returns ``u``; the policy converts it into the target.
"""

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from controllers.panda import ArmCommand
from policies.pickplace import PickPlacePolicy, PickPlaceTuning


@dataclass
class PIDGains:
    """Per-axis gains. ``e`` is in metres, ``u`` comes out in metres/second."""

    kp: float = 25.0
    ki: float = 3.0
    kd: float = 0.12


@dataclass
class PIDLimits:
    """Anti-windup and derivative filtering limits."""

    integral_max: float = 0.05      # 积分项限幅，单位 m*s，防止大误差时积分饱和
    integral_gate: float = 0.02     # 条件积分阈值：只有 ‖e‖ 小于该值才累积积分（m）
    integral_decay: float = 0.90    # 超出阈值时积分按每步该系数衰减，主动泄放 windup
    derivative_tau: float = 0.05    # 不完全微分一阶低通时间常数，抑制离散步进下的抖动
    max_speed: float = 1.00         # 期望速度上限 m/s，防止 OSC 输入打满
    gain_scale_min: float = 0.20    # 模糊整定的增益缩放下限
    gain_scale_max: float = 3.00    # 模糊整定的增益缩放上限


class PIDController:
    """Three-axis incremental PID with anti-windup and filtered derivative."""

    def __init__(self, gains: PIDGains | None = None, limits: PIDLimits | None = None):
        self.base_gains = gains or PIDGains()
        self.limits = limits or PIDLimits()
        # 实际生效的增益，可被模糊整定器在线改写
        self.gains = PIDGains(self.base_gains.kp, self.base_gains.ki, self.base_gains.kd)
        self._integral = np.zeros(3, dtype=float)
        self._prev_error = None
        self._d_filtered = np.zeros(3, dtype=float)
        self.last_terms = np.zeros((3, 3), dtype=float)  # [P, I, D] 每轴分量，调试用

    def reset(self):
        """Clear integrator and derivative memory. Call at the start of an episode."""
        self._integral[:] = 0.0
        self._prev_error = None
        self._d_filtered[:] = 0.0
        self.last_terms[:] = 0.0

    def set_gains(self, kp: float, ki: float, kd: float):
        """Overwrite active gains, clamping them into a sane range."""
        self.gains = PIDGains(
            kp=float(np.clip(kp, 1e-6, 1e3)),
            ki=float(np.clip(ki, 0.0, 1e3)),
            kd=float(np.clip(kd, 0.0, 1e3)),   # Kd 不允许为负，负值会拖慢响应
        )

    def compute(self, error: Sequence[float] | np.ndarray, dt: float) -> np.ndarray:
        """Return the desired velocity (m/s) for the given position error (m)."""
        e = np.asarray(error, dtype=float)
        if e.shape != (3,):
            raise ValueError("error must have three components")
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be positive")

        # 条件积分：只在误差进入阈值区间才累积，否则按步衰减。
        # 若在大误差阶段也积分，HOVER 追移动目标时会把积分顶满，
        # 一旦状态机切到 GRASP/LIFT 这类 target=eef 的保持态，残留积分会让末端持续漂移。
        if float(np.linalg.norm(e)) <= self.limits.integral_gate:
            self._integral = np.clip(
                self._integral + e * dt, -self.limits.integral_max, self.limits.integral_max
            )
        else:
            self._integral = self._integral * self.limits.integral_decay

        # 不完全微分：一阶低通滤波，避免离散步进把 de/dt 放大成尖峰
        if self._prev_error is None:
            raw_d = np.zeros(3, dtype=float)
        else:
            raw_d = (e - self._prev_error) / dt
        alpha = dt / (self.limits.derivative_tau + dt)
        self._d_filtered = self._d_filtered + alpha * (raw_d - self._d_filtered)
        self._prev_error = e.copy()

        p_term = self.gains.kp * e
        i_term = self.gains.ki * self._integral
        d_term = self.gains.kd * self._d_filtered

        u = p_term + i_term + d_term
        speed = float(np.linalg.norm(u))
        if speed > self.limits.max_speed:
            # 矢量方向限幅，保持三轴比例不变，避免走斜线时被单轴截断
            u = u * (self.limits.max_speed / speed)

        self.last_terms = np.stack([p_term, i_term, d_term])
        return u

    def target_from(self, eef_pos: Sequence[float] | np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
        """Convert the desired velocity into the next Cartesian target."""
        eef = np.asarray(eef_pos, dtype=float)
        step = u * dt
        max_step = self.limits.max_speed * dt
        return eef + np.clip(step, -max_step, max_step)


@dataclass
class TrackingDebug:
    """Per-step snapshot for plotting error curves and gain schedules."""

    error: np.ndarray = field(default_factory=lambda: np.zeros(3))
    error_norm: float = 0.0
    error_rate: float = 0.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    gains: PIDGains = field(default_factory=PIDGains)
    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    task_state: str = ""


class PIDPolicy(PickPlacePolicy):
    """Outer loop: keep the baseline task state machine, swap the P mapping for a PID.

    ``PickPlacePolicy``仍负责任务分解（HOVER/DESCEND/GRASP/...），本类只把
    "目标点 - 当前末端位置" 这段映射由增益 1 的纯比例，换成可调 PID。
    这样状态机时序不变，对比才公平。
    """

    def __init__(
        self,
        drop_xy,
        tuning: PickPlaceTuning | None = None,
        gains: PIDGains | None = None,
        limits: PIDLimits | None = None,
        control_dt: float = 0.05,
    ):
        super().__init__(drop_xy, tuning or PickPlaceTuning())
        self.control_dt = float(control_dt)
        self.pid = PIDController(gains, limits)
        self.debug = TrackingDebug()
        self._prev_error_norm = 0.0
        self._last_task_state = None

    def reset(self):
        """Clear controller memory between episodes."""
        self.pid.reset()
        self._prev_error_norm = 0.0
        self._last_task_state = None

    def _apply_gains(self, error_norm: float, error_rate: float):
        """Hook for subclasses (模糊整定) to rewrite gains each step."""
        return None

    def command(self, obs):
        base = super().command(obs)
        # 任务状态切换时清空控制器记忆：新阶段的目标点在空间上会跳变，
        # 旧阶段的积分与微分历史对新目标没有意义，留着只会让末端冲过头。
        if self.state != self._last_task_state:
            self.pid.reset()
            self._prev_error_norm = 0.0
            self._last_task_state = self.state

        eef = np.asarray(obs.arm.eef_pos, dtype=float)
        p_des = np.asarray(base.target_xyz, dtype=float)
        error = p_des - eef
        error_norm = float(np.linalg.norm(error))
        error_rate = (error_norm - self._prev_error_norm) / self.control_dt
        self._prev_error_norm = error_norm

        self._apply_gains(error_norm, error_rate)

        u = self.pid.compute(error, self.control_dt)
        target = self.pid.target_from(eef, u, self.control_dt)

        self.debug = TrackingDebug(
            error=error,
            error_norm=error_norm,
            error_rate=error_rate,
            velocity=u,
            gains=PIDGains(self.pid.gains.kp, self.pid.gains.ki, self.pid.gains.kd),
            target=target,
            task_state=self.state,
        )
        return ArmCommand(target, base.gripper)
