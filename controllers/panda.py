"""Panda state and end-effector commands for the robosuite OSC controller."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class ArmCommand:
    """World-frame target position in metres and gripper input in [-1, 1]."""

    target_xyz: Sequence[float] | np.ndarray
    gripper: float


@dataclass(frozen=True)
class ArmState:
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    gripper_qpos: np.ndarray


class PandaArm:
    def __init__(self, env, robot_index=0):
        self._env = env
        self.robot_index = int(robot_index)
        if not 0 <= self.robot_index < len(env.robots):
            raise IndexError("robot_index is out of range")
        self._robot = env.robots[self.robot_index]
        self._prefix = self._robot.robot_model.naming_prefix
        self.action_start = sum(robot.action_dim for robot in env.robots[:self.robot_index])
        self.action_dim = self._robot.action_dim
        self.action_slice = slice(self.action_start, self.action_start + self.action_dim)

    def read(self, obs):
        prefix = self._prefix
        return ArmState(
            eef_pos=obs[prefix + "eef_pos"].copy(),
            eef_quat=obs[prefix + "eef_quat"].copy(),
            joint_pos=obs[prefix + "joint_pos"].copy(),
            joint_vel=obs[prefix + "joint_vel"].copy(),
            gripper_qpos=obs[prefix + "gripper_qpos"].copy(),
        )

    def to_action(self, command, state):
        controller = self._robot.composite_controller.part_controllers["right"]
        low, high = self._env.action_spec
        low, high = low[self.action_slice], high[self.action_slice]
        if (
            low.shape != (7,)
            or controller.name != "OSC_POSE"
            or controller.input_type != "delta"
        ):
            raise ValueError("PandaArm requires fixed-impedance delta OSC_POSE and a single gripper input")

        target = np.asarray(command.target_xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("target_xyz must contain three finite coordinates")
        if not np.isfinite(command.gripper) or not low[-1] <= command.gripper <= high[-1]:
            raise ValueError("gripper must be within the controller's action limits")

        delta = target - state.eef_pos
        if controller.input_ref_frame == "base":
            delta = controller.origin_ori.T @ delta

        output_min, output_max = controller.output_min[:3], controller.output_max[:3]
        fraction = (delta - output_min) / (output_max - output_min)
        action = np.zeros_like(low, dtype=float)
        action[:3] = np.clip(low[:3] + fraction * (high[:3] - low[:3]), low[:3], high[:3])
        action[-1] = command.gripper
        return action
