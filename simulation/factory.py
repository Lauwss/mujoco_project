"""Connect a factory scene and conveyor to robosuite's simulation loop."""

from dataclasses import replace
import math

import numpy as np
from robosuite.environments.manipulation.pick_place import PickPlace, PickPlaceCan
from robosuite.models.objects import CanObject
from robosuite.utils.placement_samplers import SequentialCompositeSampler

from envs.factory_scene import (
    STATION_TABLE_XS,
    STATION_TABLE_Y,
    STATION_XML_PATH,
    load_factory_model,
    station_arm_positions,
)
from simulation.conveyor import CAN_HALF_HEIGHT, HIDE_POS, UPRIGHT, Conveyor
from simulation.factory_config import FactoryConfig


MULTI_CAN_NAMES = ("Can", "Can1", "Can2")
STATION_MATERIALS = ("plastic_blue", "plastic_green", "plastic_orange")
STATION_BIN_CENTERS = tuple(
    (x + 0.14, STATION_TABLE_Y, 0.766) for x in STATION_TABLE_XS
)


class FactoryLinePickPlace(PickPlaceCan):
    """Single-can task with the factory scene and its scripted conveyor."""

    def __init__(self, belt_speed=None, feed_delay_steps=None, *, config=None, **kwargs):
        config = config or FactoryConfig()
        overrides = {}
        if belt_speed is not None:
            overrides["belt_speed"] = belt_speed
        if "control_freq" in kwargs:
            overrides["control_freq"] = kwargs["control_freq"]
        config = replace(config, **overrides)
        overrides = {}
        if feed_delay_steps is not None:
            if not math.isfinite(feed_delay_steps) or int(feed_delay_steps) != feed_delay_steps or feed_delay_steps < 0:
                raise ValueError("feed_delay_steps must be a nonnegative integer")
            overrides["feed_delay_seconds"] = feed_delay_steps / config.control_freq
        self.config = replace(config, **overrides)
        kwargs.setdefault("robots", self.config.robot)
        kwargs.setdefault("control_freq", self.config.control_freq)
        delay_steps = math.ceil(self.config.feed_delay_seconds * self.config.control_freq - 1e-10)
        self.conveyor = Conveyor(self.config.belt_speed, delay_steps)
        super().__init__(**kwargs)

    @property
    def belt_speed(self):
        return self.conveyor.belt_speed

    @property
    def miss_count(self):
        return self.conveyor.miss_count

    def _load_model(self):
        load_factory_model(self)

    def _reset_internal(self):
        super()._reset_internal()
        self.conveyor.reset(self)

    def _pre_action(self, action, policy_step=False):
        self.conveyor.before_substep(self.model_timestep)
        super()._pre_action(action, policy_step)

    def _post_action(self, action):
        events = self.conveyor.after_control_step()
        if "conveyor_miss" in events or "conveyor_fed" in events or events.get("slot_changed"):
            # robosuite sampled before the conveyor relocated the can.
            self._obs_cache.clear()
            self._update_observables(force=True)
        reward, done, info = super()._post_action(action)
        info.update(events)
        return reward, done, info


class MultiArmFactoryPickPlace(FactoryLinePickPlace):
    """Three-arm pipeline running the existing pick-place policy per arm."""

    can_names = MULTI_CAN_NAMES
    target_bin_centers = STATION_BIN_CENTERS
    success_z_limits = (0.79, 0.93)
    mixed_lying_z_limits = (0.775, 0.95)
    mixed_bin_capacity = 2
    mixed_drop_slot_offsets = ((0.0, -0.052), (0.0, 0.052))
    standby_height = 1.15
    bin_capacity = 4

    def __init__(
        self, belt_speed=None, feed_delay_steps=None, *, config=None, scene="pipeline",
        posture_mode="upright", cans_per_color=1, plan=None, **kwargs,
    ):
        if scene != "pipeline":
            raise ValueError("multi-arm factory requires the pipeline scene")
        if isinstance(cans_per_color, bool) or not isinstance(cans_per_color, (int, np.integer)) or cans_per_color < 1:
            raise ValueError("cans_per_color must be a positive integer")
        cans_per_color = int(cans_per_color)
        arm_count = len(STATION_MATERIALS)
        self.cans_per_color = cans_per_color
        config = config or FactoryConfig()
        overrides = {}
        if belt_speed is not None:
            overrides["belt_speed"] = belt_speed
        if "control_freq" in kwargs:
            overrides["control_freq"] = kwargs["control_freq"]
        config = replace(config, **overrides)
        overrides = {}
        if feed_delay_steps is not None:
            if not math.isfinite(feed_delay_steps) or int(feed_delay_steps) != feed_delay_steps or feed_delay_steps < 0:
                raise ValueError("feed_delay_steps must be a nonnegative integer")
            overrides["feed_delay_seconds"] = feed_delay_steps / config.control_freq
        self.config = replace(config, **overrides)
        self.scene = scene
        self.posture_mode = posture_mode
        self.arena_xml_path = STATION_XML_PATH
        self.arm_base_positions = tuple(station_arm_positions())
        self.streaming = self.config.speed_profile is not None
        arm_count = len(self.arm_base_positions)
        self.arm_count = arm_count
        if self.streaming:
            if belt_speed is not None or feed_delay_steps is not None:
                raise ValueError("streaming speed and load are defined by the plan")
            if posture_mode != "upright":
                raise ValueError("streaming pipeline supports upright posture only")
            if cans_per_color != 1:
                raise ValueError("streaming pipeline uses config.pool_size instead of cans_per_color")
            self.can_names = tuple(f"StreamCan{i}" for i in range(arm_count * self.config.pool_size))
            # The belt joint is driven after _pre_action and needs a full contact solve.
            kwargs["lite_physics"] = False
        else:
            self.can_names = ("Can",) + tuple(
                f"Can{index}" for index in range(1, arm_count * cans_per_color)
            )
        self.can_color_indices = tuple(index % arm_count for index in range(len(self.can_names)))
        self.arm_first_cans = tuple(
            next(index for index, color in enumerate(self.can_color_indices) if color == arm)
            for arm in range(arm_count)
        )
        self.slot_arms = self.can_color_indices
        # Centerline grasp targets verified at these offsets from each arm.
        self.pickup_ranges = tuple((x - 0.15, x - 0.05) for x, _, _ in self.arm_base_positions)

        robots = kwargs.pop("robots", [self.config.robot] * arm_count)
        if isinstance(robots, str):
            robots = [robots] * arm_count
        robots = list(robots)
        if len(robots) != arm_count:
            raise ValueError("multi-arm factory requires one robot per station")
        control_freq = kwargs.pop("control_freq", self.config.control_freq)
        delay_steps = math.ceil(self.config.feed_delay_seconds * control_freq - 1e-10)
        self.conveyor = Conveyor(
            self.config.belt_speed,
            delay_steps,
            can_names=self.can_names,
            inlet_site="pipeline_feed",
            posture_mode=posture_mode,
            can_colors=self.can_color_indices if (not self.streaming and cans_per_color > 1) else None,
            recycle_missed=(not self.streaming and cans_per_color > 1),
            config=self.config,
            plan=plan,
        )
        kwargs.setdefault("ignore_done", True)
        # PickPlaceCan forces one active Can out of robosuite's four standard
        # objects. Call PickPlace directly for the explicitly named cans.
        PickPlace.__init__(
            self,
            robots=robots,
            single_object_mode=0,
            object_type=None,
            control_freq=control_freq,
            **kwargs,
        )

    def _construct_objects(self):
        self.objects = [CanObject(name=name) for name in self.can_names]
        self.stored_cans = [
            CanObject(name=f"StoredCan{arm}_{slot}")
            for arm in range(self.arm_count) for slot in range(self.bin_capacity)
        ]
        for index, can in enumerate(self.objects):
            material = STATION_MATERIALS[self.slot_arms[index]]
            for geom in can.get_obj().iter("geom"):
                if geom.get("name") in can.visual_geoms:
                    geom.set("material", material)
        for arm, material in enumerate(STATION_MATERIALS):
            first = arm * self.bin_capacity
            for obj in self.stored_cans[first:first + self.bin_capacity]:
                for geom in obj.get_obj().iter("geom"):
                    if geom.get("name") in obj.visual_geoms:
                        geom.set("material", material)

    def _get_placement_initializer(self):
        if not self.streaming:
            return super()._get_placement_initializer()
        # Conveyor.reset parks each slot separately. The parent bin sampler cannot fit the pool.
        self.placement_initializer = SequentialCompositeSampler(name="StreamSlots")

    def _setup_references(self):
        super()._setup_references()
        self.target_bin_placements = np.asarray(self.target_bin_centers, dtype=float)
        self.sim.forward()
        model, data = self.sim.model, self.sim.data
        self.stored_can_geom_ids = {
            model.geom_name2id(name) for can in self.stored_cans for name in can.contact_geoms
        }
        bounds = []
        for index in range(self.arm_count):
            prefix = f"sortbox_{index}_1"
            low_walls = [model.geom_name2id(f"{prefix}_{axis}-1") for axis in ("x", "y")]
            high_walls = [model.geom_name2id(f"{prefix}_{axis}1") for axis in ("x", "y")]
            axes = [0, 1]
            lower = data.geom_xpos[low_walls, axes] + model.geom_size[low_walls, axes]
            upper = data.geom_xpos[high_walls, axes] - model.geom_size[high_walls, axes]
            bounds.append((lower, upper))
        self._target_bin_xy_bounds = np.asarray(bounds)

    def _reset_internal(self):
        super()._reset_internal()
        self._bin_counts = [0] * self.arm_count
        for index in range(self.arm_count):
            self._clear_bin(index)

    def _clear_bin(self, index):
        first = index * self.bin_capacity
        for slot, can in enumerate(self.stored_cans[first:first + self.bin_capacity]):
            joint = can.joints[0]
            parking = np.asarray(HIDE_POS) + [0.2 * slot, 0.2 * (index + 1), 0.0]
            self.sim.data.set_joint_qpos(joint, np.r_[parking, UPRIGHT])
            self.sim.data.set_joint_qvel(joint, np.zeros(6))
        self._bin_counts[index] = 0
        self.sim.forward()

    # Leave room for lateral tracking error when the gripper releases the can.
    drop_wall_margin = 0.018

    def sample_drop_xy(self, index, *, rng=None):
        """Prefer open space and stop once a candidate has 30 mm of clearance."""
        capacity = self.mixed_bin_capacity if self.posture_mode == "mixed" else self.bin_capacity
        if self._bin_counts[index] == capacity:
            self._clear_bin(index)
        if self.posture_mode == "mixed":
            return self._sample_mixed_drop_xy(index, rng=rng)

        radius = self.objects[self.arm_first_cans[index]].horizontal_radius
        lower, upper = self._target_bin_xy_bounds[index]
        lower, upper = lower + radius + self.drop_wall_margin, upper - radius - self.drop_wall_margin
        center = self.target_bin_placements[index, :2]
        # Include staggered slots between the grid points.
        gx = np.linspace(lower[0], upper[0], 5)
        gy = np.linspace(lower[1], upper[1], 7)
        grid = np.array([[x, y] for x in gx for y in gy], dtype=float)
        slots = center + np.array([[0.0, -0.050], [0.0, 0.050], [-0.012, -0.078], [0.012, 0.078]])
        candidates = np.vstack([slots, grid])
        first = index * self.bin_capacity
        stored = self.stored_cans[first:first + self._bin_counts[index]]
        occupied = np.asarray([self.sim.data.body_xpos[self.sim.model.body_name2id(can.root_body), :2] for can in stored])
        best_xy, best_clear = None, -1.0
        rng = np.random if rng is None else rng
        for point in rng.permutation(candidates):
            xy = np.clip(point + rng.uniform([-0.002, -0.004], [0.002, 0.004]), lower, upper)
            if not stored:
                return xy
            clear = float(np.min(np.linalg.norm(occupied - xy, axis=1)))
            if clear >= 2 * radius + 0.030:
                return xy
            if clear > best_clear:
                best_xy, best_clear = xy, clear
        return best_xy if best_clear >= 2 * radius else None

    def _sample_mixed_drop_xy(self, index, *, rng=None):
        lower, upper = self._target_bin_xy_bounds[index]
        margin = 0.006
        # Lying cans keep their grasp orientation, so reserve a circle that
        # contains either horizontal axis direction.
        footprint_radius = CAN_HALF_HEIGHT
        low = lower + footprint_radius + margin
        high = upper - footprint_radius - margin
        center = self.target_bin_placements[index, :2]
        slots = center + np.asarray(self.mixed_drop_slot_offsets)
        first = index * self.bin_capacity
        stored = self.stored_cans[first:first + self._bin_counts[index]]
        occupied = np.asarray([
            self.sim.data.body_xpos[self.sim.model.body_name2id(can.root_body), :2] for can in stored
        ])
        rng = np.random if rng is None else rng
        gap = 0.008
        for attempt in range(2):
            for candidates in (slots[rng.permutation(len(slots))], rng.uniform(low, high, size=(32, 2))):
                for point in candidates:
                    xy = np.clip(point + rng.uniform([-0.002, -0.002], [0.002, 0.002]), low, high)
                    if not len(occupied) or np.all(np.linalg.norm(occupied - xy, axis=1) >= 2 * footprint_radius + gap):
                        return xy
            if attempt == 0 and self._bin_counts[index] > 0:
                self._clear_bin(index)
                occupied = np.empty((0, 2))
            else:
                break
        return None

    def complete_item(self, index, *, placed, refeed=False, item_id=None, can_index=None):
        """Transfer a landed can to storage and retire the active conveyor item."""
        slot = index
        if self.streaming:
            slot = self.conveyor.item_slots.get(item_id)
            if slot is None or self.slot_arms[slot] != index or refeed:
                raise ValueError("invalid, stale or mismatched stream item")
        elif can_index is not None:
            slot = can_index
        if placed:
            archive = self.stored_cans[index * self.bin_capacity + self._bin_counts[index]]
            source, target = self.objects[slot].joints[0], archive.joints[0]
            self.sim.data.set_joint_qpos(target, self.sim.data.get_joint_qpos(source).copy())
            self.sim.data.set_joint_qvel(target, self.sim.data.get_joint_qvel(source).copy())
            self._bin_counts[index] += 1
        self.conveyor.retire_can(slot, refeed=refeed, item_id=item_id)

    def landed_bin(self, item_id):
        """Return the actual bin occupied by a released item, independent of grasp history."""
        slot = self.conveyor.item_slots.get(item_id)
        if slot is None:
            return None
        can = self.objects[slot]
        position = self.sim.data.body_xpos[self.obj_body_id[can.name]]
        if not self.success_z_limits[0] <= position[2] <= self.success_z_limits[1]:
            return None
        for index, (lower, upper) in enumerate(self._target_bin_xy_bounds):
            if (np.all((lower < position[:2]) & (position[:2] < upper))
                    and self.check_contact(can, f"sortbox_{index}_1_bottom")
                    and not any(self.check_contact(robot.gripper["right"], can) for robot in self.robots)):
                return index
        return None

    def _arm_success(self, index, *, item_id=None, can_index=None):
        if self.streaming:
            slot = self.conveyor.item_slots.get(item_id)
            return slot is not None and self.slot_arms[slot] == index and self.landed_bin(item_id) == index
        if can_index is None:
            can_index = index
        name = self.can_names[can_index]
        position = self.sim.data.body_xpos[self.obj_body_id[name]]
        lower, upper = self._target_bin_xy_bounds[index]
        can = self.objects[can_index]
        gripper = self.robots[index].gripper["right"]
        z_limits = self.success_z_limits
        if self.posture_mode == "mixed" and self.conveyor.posture(can_index) != "upright":
            z_limits = self.mixed_lying_z_limits
        return bool(
            np.all((lower < position[:2]) & (position[:2] < upper))
            and z_limits[0] <= position[2] <= z_limits[1]
            and self.check_contact(can, f"sortbox_{index}_1_bottom")
            and not self.check_contact(gripper, can)
        )

    def _check_success(self):
        if self.streaming:
            self.objects_in_bins.fill(0)
            successes = [False] * self.arm_count
            for item_id, slot, arm in self.conveyor.active_items():
                if self.landed_bin(item_id) == arm:
                    self.objects_in_bins[slot] = 1
                    successes[arm] = True
            self.arm_successes = tuple(successes)
            return all(successes)
        successes = [self._arm_success(index) for index in range(self.arm_count)]
        self.objects_in_bins[:] = 0
        self.objects_in_bins[:len(successes)] = [int(value) for value in successes]
        self.arm_successes = tuple(successes)
        return all(successes)
