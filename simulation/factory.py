"""Connect a factory scene and conveyor to robosuite's simulation loop."""

from dataclasses import replace
import math

import numpy as np
from robosuite.environments.manipulation.pick_place import PickPlace, PickPlaceCan
from robosuite.models.objects import CanObject

from envs.factory_scene import (
    STATION_TABLE_XS,
    STATION_TABLE_Y,
    STATION_XML_PATH,
    load_factory_model,
    station_arm_positions,
)
from simulation.conveyor import Conveyor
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
        if "conveyor_miss" in events or "conveyor_fed" in events:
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
    standby_height = 1.15

    def __init__(self, belt_speed=None, feed_delay_steps=None, *, config=None, scene="pipeline", **kwargs):
        if scene != "pipeline":
            raise ValueError("multi-arm factory requires the pipeline scene")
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
        self.arena_xml_path = STATION_XML_PATH
        self.arm_base_positions = tuple(station_arm_positions())
        # Centerline grasp targets verified at these offsets from each arm.
        self.pickup_ranges = tuple((x - 0.15, x - 0.05) for x, _, _ in self.arm_base_positions)

        robots = kwargs.pop("robots", [self.config.robot] * len(self.can_names))
        if isinstance(robots, str):
            robots = [robots] * len(self.can_names)
        robots = list(robots)
        if len(robots) != len(self.can_names):
            raise ValueError("multi-arm factory requires one robot per can")
        control_freq = kwargs.pop("control_freq", self.config.control_freq)
        delay_steps = math.ceil(self.config.feed_delay_seconds * control_freq - 1e-10)
        self.conveyor = Conveyor(
            self.config.belt_speed,
            delay_steps,
            can_names=self.can_names,
            inlet_site="pipeline_feed",
        )
        kwargs.setdefault("ignore_done", True)
        # PickPlaceCan forces one active Can out of robosuite's four standard
        # objects. Call PickPlace directly for three explicitly named cans.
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
        for can, material in zip(self.objects, STATION_MATERIALS):
            for geom in can.get_obj().iter("geom"):
                if geom.get("name") in can.visual_geoms:
                    geom.set("material", material)

    def _setup_references(self):
        super()._setup_references()
        self.target_bin_placements = np.asarray(self.target_bin_centers, dtype=float)
        self.sim.forward()
        model, data = self.sim.model, self.sim.data
        bounds = []
        for index in range(len(self.can_names)):
            prefix = f"sortbox_{index}_1"
            low_walls = [model.geom_name2id(f"{prefix}_{axis}-1") for axis in ("x", "y")]
            high_walls = [model.geom_name2id(f"{prefix}_{axis}1") for axis in ("x", "y")]
            axes = [0, 1]
            lower = data.geom_xpos[low_walls, axes] + model.geom_size[low_walls, axes]
            upper = data.geom_xpos[high_walls, axes] - model.geom_size[high_walls, axes]
            bounds.append((lower, upper))
        self._target_bin_xy_bounds = np.asarray(bounds)

    def _arm_success(self, index):
        name = self.can_names[index]
        position = self.sim.data.body_xpos[self.obj_body_id[name]]
        lower, upper = self._target_bin_xy_bounds[index]
        return bool(
            np.all((lower < position[:2]) & (position[:2] < upper))
            and self.success_z_limits[0] <= position[2] <= self.success_z_limits[1]
        )

    def _check_success(self):
        successes = [self._arm_success(index) for index in range(len(self.can_names))]
        self.objects_in_bins[:] = [int(value) for value in successes]
        self.arm_successes = tuple(successes)
        return all(successes)
