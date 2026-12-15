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
    images: dict[str, np.ndarray]


class PickPlaceSimulation:
    def __init__(self, env):
        self.env = env
        self.arms = [PandaArm(env, index) for index in range(len(env.robots))]
        self.arm = self.arms[0]
        self.single_arm = len(self.arms) == 1
        names = None if self.single_arm else getattr(env, "can_names", None)
        if names is None:
            names = (env.objects[env.object_id].name,) if self.single_arm else tuple(
                obj.name for obj in env.objects[:len(self.arms)]
            )
        self.can_names = tuple(names)
        if len(self.can_names) != len(self.arms):
            raise ValueError("one can observation is required for each robot")
        self.observation = None
        self.observations = None
        self.last_action = None

    @property
    def drop_xy(self):
        return self.drop_xys[0]

    @property
    def drop_xys(self):
        if self.single_arm:
            return [self.env.target_bin_placements[self.env.object_id, :2].copy()]
        return [self.env.target_bin_placements[index, :2].copy() for index in range(len(self.arms))]

    def _visibility(self, info):
        visible = info.get("conveyor_can_visible")
        if visible is None:
            conveyor = getattr(self.env, "conveyor", None)
            if conveyor is not None and hasattr(conveyor, "visible_flags"):
                visible = conveyor.visible_flags()
            else:
                visible = True
        if isinstance(visible, (tuple, list, np.ndarray)):
            return [bool(value) for value in visible]
        return [bool(visible)] * len(self.arms)

    def _sample(self, obs, info):
        visible = self._visibility(info)
        observations = []
        for index, (arm, name) in enumerate(zip(self.arms, self.can_names)):
            can_pos, can_quat = obs.get(name + "_pos"), obs.get(name + "_quat")
            observations.append(PickPlaceObservation(
                time=self.env.cur_time,
                arm=arm.read(obs),
                can_pos=can_pos.copy() if can_pos is not None else None,
                can_quat=can_quat.copy() if can_quat is not None else None,
                can_visible=visible[index] if can_pos is not None else None,
                belt_speed=info.get("belt_speed", getattr(self.env, "belt_speed", None)),
                images={image_name: value for image_name, value in obs.items() if image_name.endswith("_image")},
            ))
        self.observations = tuple(observations)
        self.observation = observations[0]
        return self.observation if self.single_arm else self.observations

    def reset(self):
        self.last_action = None
        return self._sample(self.env.reset(), {})

    def step(self, command):
        if self.observation is None:
            raise RuntimeError("Call reset() before step()")
        if self.single_arm:
            action = self.arm.to_action(command, self.observation.arm)
            self.last_action = action.copy()
            obs, reward, done, info = self.env.step(action)
            return self._sample(obs, info), reward, done, info

        if not isinstance(command, (list, tuple)):
            raise ValueError("multi-arm step requires one command per arm")
        commands = list(command)
        if len(commands) != len(self.arms):
            raise ValueError("multi-arm step requires one command per arm")
        low, high = self.env.action_spec
        action = np.zeros_like(low, dtype=float)
        for arm, arm_command, before in zip(self.arms, commands, self.observations):
            action[arm.action_slice] = arm.to_action(arm_command, before.arm)
        self.last_action = action.copy()
        obs, reward, done, info = self.env.step(action)
        return self._sample(obs, info), reward, done, info

    def gripper_contacts(self, arm_index=0):
        """Return any gripper contact and simultaneous contact of both fingerpads."""
        name = self.can_names[arm_index]
        can = next(obj for obj in self.env.objects if obj.name == name)
        gripper = self.env.robots[arm_index].gripper["right"]
        return self.env.check_contact(gripper, can), self.env._check_grasp(gripper, can)

    def succeeded(self):
        return bool(self.env._check_success())
