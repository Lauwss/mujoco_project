"""Observe and control a Panda pick-and-place simulation."""

from dataclasses import dataclass
from functools import partial
from typing import Callable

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
    palm_clearance_at: Callable[[np.ndarray], float] | None = None
    finger_contact: bool | None = None
    both_fingerpads_in_contact: bool | None = None
    item_id: int | None = None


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
        self._stream = getattr(getattr(env, "config", None), "speed_profile", None) is not None
        if not self._stream and len(self.can_names) != len(self.arms):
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
        return [bool(visible)] * len(self.can_names)

    def candidates(self):
        """Snapshot each active item in world coordinates without changing its binding."""
        conveyor = self.env.conveyor
        on_belt = self._last_sample[1].get("conveyor_can_on_belt", ())
        return tuple(
            dict(item_id=item, arm=arm, position=conveyor.can_position(slot),
                 on_belt=on_belt[slot], locked=item in self._target_ids)
            for item, slot, arm in conveyor.active_items()
        )

    def bind_targets(self, ids):
        """Validate the whole assignment before exposing any new target to a policy."""
        if not self._stream or self.observation is None:
            raise RuntimeError("bind_targets requires a reset stream simulation")
        ids = tuple(ids)
        if len(ids) != len(self.arms):
            raise ValueError("expected one optional item ID per arm")
        active = {item: (slot, arm) for item, slot, arm in self.env.conveyor.active_items()}
        slots = []
        for arm, item in enumerate(ids):
            if item is None:
                slots.append(None)
            elif item not in active or active[item][1] != arm:
                raise ValueError("target ID must be active and assigned to its own arm")
            else:
                slots.append(active[item][0])
        self._target_ids = ids
        self._target_slots = tuple(slots)
        return self._sample(*self._last_sample)

    def _sample(self, obs, info):
        if self._stream:
            self._last_sample = (obs, info)
        visible = self._visibility(info)
        model = self.env.sim.model._model
        data = self.env.sim.data._data
        finger_contacts = set()
        for contact in data.contact[:data.ncon]:
            can_geom, finger_geom = contact.geom1, contact.geom2
            if can_geom in self._finger_geoms:
                can_geom, finger_geom = finger_geom, can_geom
            slot = self._can_geoms.get(can_geom)
            arm = self._arm_geoms.get(finger_geom)
            if slot is not None and finger_geom in self._finger_geoms and arm is not None:
                if self._target_slots[arm] == slot:
                    finger_contacts.add(arm)

        observations = []
        for index, (arm, slot) in enumerate(zip(self.arms, self._target_slots)):
            can_pos = can_quat = None
            if slot is not None:
                name = self.can_names[slot]
                can_pos, can_quat = obs.get(name + "_pos"), obs.get(name + "_quat")
            finger_contact = index in finger_contacts if can_pos is not None else None
            both_fingerpads = self.gripper_contacts(index)[1] if finger_contact else finger_contact
            geom_ids = self._palm_can_geoms.get((index, slot))
            clearance = None
            if geom_ids is not None and can_pos is not None and visible[slot]:
                clearance = partial(
                    self._palm_clearance_at, model, self._clearance_data, geom_ids,
                    data.geom_xpos[geom_ids], data.geom_xmat[geom_ids],
                )
            observations.append(PickPlaceObservation(
                time=self.env.cur_time,
                arm=arm.read(obs),
                can_pos=can_pos.copy() if can_pos is not None else None,
                can_quat=can_quat.copy() if can_quat is not None else None,
                can_visible=visible[slot] if can_pos is not None else None,
                belt_speed=info.get("belt_speed", getattr(self.env, "belt_speed", None)),
                images={image_name: value for image_name, value in obs.items() if image_name.endswith("_image")},
                palm_clearance_at=clearance,
                finger_contact=finger_contact,
                both_fingerpads_in_contact=both_fingerpads,
                item_id=self._target_ids[index],
            ))
        self.observations = tuple(observations)
        self.observation = observations[0]
        return self.observation if self.single_arm else self.observations

    def reset(self):
        self.last_action = None
        obs = self.env.reset()
        self._target_ids = (None,) * len(self.arms)
        self._target_slots = self._target_ids if self._stream else tuple(range(len(self.arms)))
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
        self._clearance_data = mujoco.MjData(model._model)
        self._palm_can_geoms = {}
        for index, robot in enumerate(self.env.robots):
            palm_name = next((name for name in robot.gripper["right"].contact_geoms if name.endswith("hand_collision")), None)
            for slot, name in enumerate(self.can_names):
                can_ids = self.env.obj_geom_id[name]
                if palm_name is None or len(can_ids) == 0:
                    if self._stream:
                        raise ValueError(f"missing palm or can collision geometry for arm {index}, slot {slot}")
                    continue
                self._palm_can_geoms[index, slot] = np.array([model.geom_name2id(palm_name), *can_ids])

        self._fixture_geoms = set(getattr(self.env, "stored_can_geom_ids", ()))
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

    @staticmethod
    def _palm_clearance_at(model, probe, geom_ids, positions, rotations, relative_offset):
        """Measure signed palm-to-can distance in metres at a relative world XYZ translation."""
        palm_id, *can_ids = geom_ids
        probe.geom_xpos[geom_ids] = positions
        probe.geom_xmat[geom_ids] = rotations
        probe.geom_xpos[palm_id] += relative_offset
        return min(mujoco.mj_geomDistance(model, probe, palm_id, can_id, 1.0, None) for can_id in can_ids)

    def _record_unexpected_contacts(self, grasping, collided):
        """Allow fingers and pads to contact their own target regardless of grasp phase."""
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
                if self._can_geoms[second] != self._target_slots[arm] or first not in self._finger_geoms:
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

        if self._stream and grasping is None:
            grasping = (False,) * len(self.arms)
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
        slot = self._target_slots[arm_index]
        if slot is None:
            return False, False
        name = self.can_names[slot]
        can = next(obj for obj in self.env.objects if obj.name == name)
        gripper = self.env.robots[arm_index].gripper["right"]
        return self.env.check_contact(gripper, can), self.env._check_grasp(gripper, can)

    def succeeded(self):
        return bool(self.env._check_success())
