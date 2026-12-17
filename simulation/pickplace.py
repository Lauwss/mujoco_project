"""Observe and control a Panda pick-and-place simulation."""

from dataclasses import dataclass

import mujoco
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
        obs = self.env.reset()
        self._setup_contact_geoms()
        self._previous_grasping = (False,) * len(self.arms)
        return self._sample(obs, {})

    def _setup_contact_geoms(self):
        """Map collision geometry to arms, cans, grasp surfaces, and fixtures."""
        model = self.env.sim.model
        body_owners = {
            model.body_name2id(robot.robot_model.root_body): index
            for index, robot in enumerate(self.env.robots)
        }
        for body in range(1, model.nbody):
            if body not in body_owners and model.body_parentid[body] in body_owners:
                body_owners[body] = body_owners[model.body_parentid[body]]
        self._arm_geoms = {
            geom: body_owners[body]
            for geom, body in enumerate(model.geom_bodyid)
            if body in body_owners
        }
        self._can_geoms = {
            geom: index
            for index, name in enumerate(self.can_names)
            for geom in self.env.obj_geom_id[name]
        }
        self._finger_geoms = {
            model.geom_name2id(name)
            for robot in self.env.robots
            for group in ("left_finger", "right_finger", "left_fingerpad", "right_fingerpad")
            for name in robot.gripper["right"].important_geoms[group]
        }

        self._fixture_geoms = set()
        for geom, body in enumerate(model.geom_bodyid):
            name = mujoco.mj_id2name(model._model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            bin_wall = (
                model.body_id2name(body) in {"bin1", "bin2", "bin3"}
                and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
                and model.geom_pos[geom, 2] > 0
            )
            sortbox_wall = name.startswith("sortbox_") and not name.endswith("_bottom")
            if bin_wall or sortbox_wall or name.startswith(("rail_", "frame_rail_", "basket_wall_")):
                self._fixture_geoms.add(geom)

    def _record_unexpected_contacts(self, grasping, collided):
        """Accumulate arm indices with a non-grasp contact at this physics step."""
        data = self.env.sim.data
        for index in range(data.ncon):
            contact = data.contact[index]
            if contact.dist > 0:
                continue
            first, second = contact.geom1, contact.geom2
            if first not in self._arm_geoms:
                first, second = second, first
            if first not in self._arm_geoms:
                continue
            arm = self._arm_geoms[first]
            if second in self._arm_geoms:
                other = self._arm_geoms[second]
                if other != arm:
                    collided.update((arm, other))
            elif second in self._fixture_geoms:
                collided.add(arm)
            elif second in self._can_geoms:
                if self._can_geoms[second] != arm or not grasping[arm] or first not in self._finger_geoms:
                    collided.add(arm)

    def step(self, command, *, grasping=None):
        """Advance one control step. Optional grasping flags enable contact reporting."""
        if self.observation is None:
            raise RuntimeError("Call reset() before step()")
        if self.single_arm:
            action = self.arm.to_action(command, self.observation.arm)
        else:
            if not isinstance(command, (list, tuple)) or len(command) != len(self.arms):
                raise ValueError("multi-arm step requires one command per arm")
            low, _ = self.env.action_spec
            action = np.zeros_like(low, dtype=float)
            for arm, arm_command, before in zip(self.arms, command, self.observations):
                action[arm.action_slice] = arm.to_action(arm_command, before.arm)
        self.last_action = action.copy()

        if grasping is None:
            self._previous_grasping = (False,) * len(self.arms)
            obs, reward, done, info = self.env.step(action)
        else:
            grasping = tuple(grasping)
            if len(grasping) != len(self.arms):
                raise ValueError("grasping requires one flag per arm")
            collided = set()
            pre_action = self.env._pre_action
            had_instance_hook = "_pre_action" in vars(self.env)

            def record_then_act(action, policy_step=False):
                # The first contact sample precedes the new control command.
                flags = self._previous_grasping if policy_step else grasping
                self._record_unexpected_contacts(flags, collided)
                pre_action(action, policy_step)

            self.env._pre_action = record_then_act
            try:
                obs, reward, done, info = self.env.step(action)
                self._record_unexpected_contacts(grasping, collided)
            finally:
                if had_instance_hook:
                    self.env._pre_action = pre_action
                else:
                    del self.env._pre_action
            self._previous_grasping = grasping
            info["unexpected_collision_indices"] = tuple(sorted(collided))

        return self._sample(obs, info), reward, done, info

    def gripper_contacts(self, arm_index=0):
        """Return any gripper contact and simultaneous contact of both fingerpads."""
        name = self.can_names[arm_index]
        can = next(obj for obj in self.env.objects if obj.name == name)
        gripper = self.env.robots[arm_index].gripper["right"]
        return self.env.check_contact(gripper, can), self.env._check_grasp(gripper, can)

    def succeeded(self):
        return bool(self.env._check_success())
