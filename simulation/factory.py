"""Connect a factory scene and conveyor to robosuite's simulation loop."""

from dataclasses import replace
import math

from robosuite.environments.manipulation.pick_place import PickPlaceCan

from envs.factory_scene import load_factory_model
from simulation.conveyor import Conveyor
from simulation.factory_config import FactoryConfig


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
