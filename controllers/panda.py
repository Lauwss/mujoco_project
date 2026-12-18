"""Panda state and end-effector commands for the robosuite OSC controller."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from robosuite.utils.transform_utils import mat2euler
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class ArmCommand:
    """World-frame position in metres, optional RPY in radians, and gripper input in [-1, 1]."""

    target_xyz: Sequence[float] | np.ndarray
    gripper: float
    target_rpy: Sequence[float] | np.ndarray | None = None


@dataclass(frozen=True)
class ArmState:
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    gripper_qpos: np.ndarray

    @property
    def eef_rpy(self):
        """Return world-frame roll, pitch, and yaw in radians."""
        return mat2euler(Rotation.from_quat(self.eef_quat).as_matrix())


class PandaArm:
    def __init__(self, env):
        self._env = env

    def read(self, obs):
        return ArmState(
            eef_pos=obs["robot0_eef_pos"].copy(),
            eef_quat=obs["robot0_eef_quat"].copy(),
            joint_pos=obs["robot0_joint_pos"].copy(),
            joint_vel=obs["robot0_joint_vel"].copy(),
            gripper_qpos=obs["robot0_gripper_qpos"].copy(),
        )

    def to_action(self, command, state):
        controller = self._env.robots[0].composite_controller.part_controllers["right"]
        low, high = self._env.action_spec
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
        if command.target_rpy is not None:
            if not controller.use_ori:
                raise ValueError("target_rpy requires orientation tracking")
            target_rpy = np.asarray(command.target_rpy, dtype=float)
            if target_rpy.shape != (3,) or not np.isfinite(target_rpy).all():
                raise ValueError("target_rpy must contain three finite angles in radians")
            target_rotation = Rotation.from_euler("xyz", target_rpy)
            reference_rotation = Rotation.from_quat(state.eef_quat)
            if controller.input_ref_frame == "base":
                world_to_base = Rotation.from_matrix(controller.origin_ori.T)
                target_rotation = world_to_base * target_rotation
                reference_rotation = world_to_base * reference_rotation
            if controller._goal_update_mode == "desired" and controller.goal_ori is not None:
                reference_rotation = Rotation.from_matrix(controller.goal_ori)
            rotation_delta = (target_rotation * reference_rotation.inv()).as_rotvec()
            ori_min, ori_max = controller.output_min[3:6], controller.output_max[3:6]
            ori_fraction = (rotation_delta - ori_min) / (ori_max - ori_min)
            action[3:6] = np.clip(
                low[3:6] + ori_fraction * (high[3:6] - low[3:6]), low[3:6], high[3:6]
            )
        action[-1] = command.gripper
        return action
