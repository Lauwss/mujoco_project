"""Cartesian PID tracking before the direct policy closes the gripper."""

from controllers.cartesian_pid import CartesianPID
from controllers.panda import ArmCommand
from policies.pickplace import DirectTrackPolicy, PickPlaceTuning


class DirectTrackPIDPolicy(DirectTrackPolicy):
    """Use the PR #3 tracking gains and limits during TRACK."""

    def __init__(self, drop_xy, tuning=PickPlaceTuning(), *, control_dt=0.05):
        super().__init__(drop_xy, tuning)
        self.pid = CartesianPID(control_dt)

    def command(self, obs):
        tracking = self.state == self._track_state and obs.can_visible
        command = super().command(obs)
        if not tracking:
            self.pid.reset()
            return command

        # The inherited policy tests the distance to the can's true position.
        # Only the open-gripper position command passes through PID.
        target = self.pid.position_target(obs.arm.eef_pos, command.target_xyz)
        return ArmCommand(target, command.gripper)
