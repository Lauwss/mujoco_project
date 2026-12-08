"""Baseline pick-and-place policy based on the current can position."""

from dataclasses import dataclass

import numpy as np

from controllers.panda import ArmCommand


@dataclass(frozen=True)
class PickPlaceTuning:
    hover_timeout: int = 120
    grasp_steps: int = 36
    track_can_on_lift: bool = True
    move_height: float = 1.06
    place_height: float = 0.95
    release_height: float = 0.965


class PickPlacePolicy:
    def __init__(self, drop_xy, tuning=PickPlaceTuning()):
        self.drop_xy = np.asarray(drop_xy)
        self.tuning = tuning
        self._state = "HOVER"
        self._state_steps = 0

    @property
    def state(self):
        return self._state

    def _enter(self, state):
        self._state = state
        self._state_steps = 0

    def command(self, obs):
        eef = obs.arm.eef_pos
        can = obs.can_pos
        if can is None:
            raise ValueError("PickPlacePolicy requires the Can_pos object observation")

        if not obs.can_visible:
            self._enter("HOVER")
            return ArmCommand(eef, gripper=-1.0)

        self._state_steps += 1
        gripper = -1.0
        if self._state == "HOVER":
            target = np.array([can[0], can[1], can[2] + 0.13])
            if np.linalg.norm(target - eef) < 0.02 or self._state_steps > self.tuning.hover_timeout:
                self._enter("DESCEND")
        elif self._state == "DESCEND":
            target = np.array([can[0], can[1], can[2] - 0.005])
            if np.linalg.norm(target - eef) < 0.012 or self._state_steps > 100:
                self._enter("GRASP")
        elif self._state == "GRASP":
            target = eef
            gripper = 1.0
            if self._state_steps >= self.tuning.grasp_steps:
                self._enter("LIFT")
        elif self._state == "LIFT":
            lift_xy = can[:2] if self.tuning.track_can_on_lift else eef[:2]
            target = [*lift_xy, 1.08]
            gripper = 1.0
            if eef[2] > 1.06 or self._state_steps > 100:
                self._enter("MOVE")
        elif self._state == "MOVE":
            target = [*self.drop_xy, self.tuning.move_height]
            gripper = 1.0
            if np.linalg.norm(self.drop_xy - eef[:2]) < 0.025 or self._state_steps > 150:
                self._enter("PLACE")
        elif self._state == "PLACE":
            target = [*self.drop_xy, self.tuning.place_height]
            gripper = 1.0
            if eef[2] < self.tuning.release_height or self._state_steps > 100:
                self._enter("RELEASE")
        elif self._state == "RELEASE":
            target = eef
            if self._state_steps > 30:
                self._enter("DONE")
        else:
            target = [eef[0], eef[1], 1.05] if eef[2] < 1.045 else eef

        return ArmCommand(target, gripper)
