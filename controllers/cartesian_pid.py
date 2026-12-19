"""Outer-loop Cartesian position PID with an optional orientation controller."""

from dataclasses import replace
import math

import numpy as np
from robosuite.utils.transform_utils import mat2euler
from scipy.spatial.transform import Rotation


class CartesianPID:
    """PID tracking with the default gains and limits from PR #3.

    The keyword gains below let a policy override the PR #3 hover values while
    leaving every other policy on the class defaults.
    """

    kp = 25.0
    ki = 8.0
    kd = 0.12
    integral_gate = 0.02
    integral_max = 0.05
    integral_decay = 0.90
    derivative_tau = 0.05
    max_speed = 1.0

    def __init__(self, control_dt, *, kp=None, ki=None, kd=None, integral_gate=None, orientation_pid=None):
        if not math.isfinite(control_dt) or control_dt <= 0:
            raise ValueError("control_dt must be finite and positive")
        self.control_dt = control_dt
        self._orientation_pid = orientation_pid
        overrides = {"kp": kp, "ki": ki, "kd": kd, "integral_gate": integral_gate}
        for name, value in overrides.items():
            if value is None:
                continue
            floor_ok = value > 0.0 if name == "kp" else value >= 0.0
            if not math.isfinite(value) or not floor_ok:
                raise ValueError(
                    f"{name} must be finite and {'positive' if name == 'kp' else 'non-negative'}"
                )
            setattr(self, name, float(value))
        self._integral = np.zeros(3)
        self._filtered_derivative = np.zeros(3)
        self._previous_error = None

    def reset(self):
        self._integral.fill(0.0)
        self._filtered_derivative.fill(0.0)
        self._previous_error = None
        if self._orientation_pid is not None:
            self._orientation_pid.reset()

    def position_target(self, position, goal):
        position = np.asarray(position, dtype=float)
        error = np.asarray(goal, dtype=float) - position
        dt = self.control_dt
        if np.linalg.norm(error) <= self.integral_gate:
            self._integral = np.clip(
                self._integral + error * dt, -self.integral_max, self.integral_max,
            )
        else:
            self._integral *= self.integral_decay

        if self._previous_error is not None:
            derivative = (error - self._previous_error) / dt
            weight = dt / (self.derivative_tau + dt)
            self._filtered_derivative += weight * (derivative - self._filtered_derivative)
        self._previous_error = error.copy()

        velocity = self.kp * error + self.ki * self._integral + self.kd * self._filtered_derivative
        speed = np.linalg.norm(velocity)
        if speed > self.max_speed:
            velocity *= self.max_speed / speed
        max_step = self.max_speed * dt
        return position + np.clip(velocity * dt, -max_step, max_step)

    def pose_target(self, state, command):
        """Apply position PID and optionally reshape an explicit orientation target.

        The orientation controller accepts current and goal world-frame xyzw
        quaternions and dt in seconds, returns a world-frame xyzw quaternion,
        and exposes reset() for policy phase changes.
        """
        target_xyz = self.position_target(state.eef_pos, command.target_xyz)
        target_rpy = command.target_rpy
        if self._orientation_pid is not None and target_rpy is not None:
            goal_quat = Rotation.from_euler("xyz", target_rpy).as_quat()
            target_quat = self._orientation_pid.orientation_target(
                state.eef_quat.copy(), goal_quat, self.control_dt,
            )
            target_rpy = mat2euler(Rotation.from_quat(target_quat).as_matrix())
        return replace(command, target_xyz=target_xyz, target_rpy=target_rpy)
