"""Pick-and-place policies based on the current can position."""

from dataclasses import dataclass
from typing import Sequence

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
    hover_offset: float = 0.13
    hover_tolerance: float = 0.02
    grasp_offset: float = -0.005
    grasp_tolerance: float = 0.012
    approach_timeout: int = 100
    target_rpy: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class PickPlaceDecision:
    """Task target and transition chosen for the most recent control step."""

    state: str
    next_state: str
    goal_xyz: Sequence[float] | np.ndarray
    reason: str | None = None
    goal_rpy: tuple[float, float, float] | None = None


class PickPlacePolicy:
    _first_state = "HOVER"
    _track_state = "DESCEND"

    def __init__(self, drop_xy, tuning=PickPlaceTuning()):
        self.drop_xy = np.asarray(drop_xy)
        self.tuning = tuning
        self._state = self._first_state
        self._state_steps = 0
        self.last_decision = None

    @property
    def state(self):
        return self._state

    @property
    def approach_timed_out(self):
        decision = self.last_decision
        return decision is not None and decision.state == self._track_state and decision.reason == "timeout"

    def _enter(self, state):
        self._state = state
        self._state_steps = 0

    def _tracking_target(self, can):
        return can + [0.0, 0.0, self.tuning.grasp_offset]

    def _advance_when_ready(self, next_state, reached, timeout):
        if reached or self._state_steps > timeout:
            self._enter(next_state)
            return "target_reached" if reached else "timeout"
        return None

    def command(self, obs):
        state = self._state
        eef = obs.arm.eef_pos
        can = obs.can_pos
        if can is None:
            raise ValueError("PickPlacePolicy requires the Can_pos object observation")

        if not obs.can_visible:
            self._enter(self._first_state)
            self.last_decision = PickPlaceDecision(state, self._state, eef, "awaiting_feed")
            return ArmCommand(eef, gripper=-1.0)

        self._state_steps += 1
        gripper = -1.0
        reason = None
        if state == "HOVER":
            target = can + [0.0, 0.0, self.tuning.hover_offset]
            reached = np.linalg.norm(target - eef) < self.tuning.hover_tolerance
            reason = self._advance_when_ready(self._track_state, reached, self.tuning.hover_timeout)
        elif state == self._track_state:
            target = self._tracking_target(can)
            reached = np.linalg.norm(target - eef) < self.tuning.grasp_tolerance
            reason = self._advance_when_ready("GRASP", reached, self.tuning.approach_timeout)
        elif state == "GRASP":
            target = eef
            gripper = 1.0
            if self._state_steps >= self.tuning.grasp_steps:
                self._enter("LIFT")
                reason = "grasp_window_elapsed"
        elif state == "LIFT":
            lift_xy = can[:2] if self.tuning.track_can_on_lift else eef[:2]
            target = [*lift_xy, 1.08]
            gripper = 1.0
            reason = self._advance_when_ready("MOVE", eef[2] > 1.06, 100)
        elif state == "MOVE":
            target = [*self.drop_xy, self.tuning.move_height]
            gripper = 1.0
            reached = np.linalg.norm(self.drop_xy - eef[:2]) < 0.025
            reason = self._advance_when_ready("PLACE", reached, 150)
        elif state == "PLACE":
            target = [*self.drop_xy, self.tuning.place_height]
            gripper = 1.0
            reason = self._advance_when_ready("RELEASE", eef[2] < self.tuning.release_height, 100)
        elif state == "RELEASE":
            target = eef
            if self._state_steps > 30:
                self._enter("DONE")
                reason = "release_window_elapsed"
        else:
            target = [eef[0], eef[1], 1.05] if eef[2] < 1.045 else eef

        target_rpy = self.tuning.target_rpy
        self.last_decision = PickPlaceDecision(state, self._state, target, reason, target_rpy)
        return ArmCommand(target, gripper, target_rpy=target_rpy)


class DirectTrackPolicy(PickPlacePolicy):
    """Track the can's observed center until the grasp stage."""

    _first_state = _track_state = "TRACK"

    def _tracking_target(self, can):
        return can
