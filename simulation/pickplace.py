"""Observe and control a Panda pick-and-place simulation."""

from dataclasses import dataclass

import numpy as np

from controllers.panda import ArmState, PandaArm


@dataclass(frozen=True)
class PickPlaceObservation:
    time: float
    arm: ArmState
    can_pos: np.ndarray | None
    can_quat: np.ndarray | None
    can_visible: bool | None
    belt_speed: float | None
    grasp_confirmed: bool | None
    images: dict[str, np.ndarray]


class PickPlaceSimulation:
    def __init__(self, env):
        self.env = env
        self.arm = PandaArm(env)
        self.observation = None
        self.last_action = None

    @property
    def drop_xy(self):
        return self.env.target_bin_placements[self.env.object_id, :2].copy()

    def _sample(self, obs, info):
        can_pos, can_quat = obs.get("Can_pos"), obs.get("Can_quat")
        grasp_confirmed = None
        if can_pos is not None:
            grasp_confirmed = bool(self.gripper_contacts()[1])
        self.observation = PickPlaceObservation(
            time=self.env.cur_time,
            arm=self.arm.read(obs),
            can_pos=can_pos.copy() if can_pos is not None else None,
            can_quat=can_quat.copy() if can_quat is not None else None,
            can_visible=info.get("conveyor_can_visible", True) if can_pos is not None else None,
            belt_speed=info.get("belt_speed", getattr(self.env, "belt_speed", None)),
            grasp_confirmed=grasp_confirmed,
            images={name: value for name, value in obs.items() if name.endswith("_image")},
        )
        return self.observation

    def reset(self):
        self.last_action = None
        return self._sample(self.env.reset(), {})

    def step(self, command):
        if self.observation is None:
            raise RuntimeError("Call reset() before step()")
        action = self.arm.to_action(command, self.observation.arm)
        self.last_action = action.copy()
        obs, reward, done, info = self.env.step(action)
        return self._sample(obs, info), reward, done, info

    def gripper_contacts(self):
        """Return any gripper contact and simultaneous contact of both fingerpads."""
        can = self.env.objects[self.env.object_id]
        gripper = self.env.robots[0].gripper["right"]
        return self.env.check_contact(gripper, can), self.env._check_grasp(gripper, can)

    def succeeded(self):
        return bool(self.env._check_success())
