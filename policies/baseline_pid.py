"""Baseline pick-and-place state machine with Cartesian PID tracking."""

from controllers.cartesian_pid import CartesianPID
from controllers.panda import ArmCommand
from policies.pickplace import PickPlacePolicy, PickPlaceTuning


class BaselinePIDPolicy(PickPlacePolicy):
    """Apply the PR #3 PID to the position command of every baseline phase."""

    def __init__(self, drop_xy, tuning=PickPlaceTuning(), *, control_dt=0.05):
        super().__init__(drop_xy, tuning)
        self.pid = CartesianPID(control_dt)
        self._last_task_state = None

    def command(self, obs):
        command = super().command(obs)
        if self.state != self._last_task_state:
            self.pid.reset()
            self._last_task_state = self.state

        target = self.pid.position_target(obs.arm.eef_pos, command.target_xyz)
        return ArmCommand(target, command.gripper)
