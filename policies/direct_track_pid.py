"""Cartesian PID tracking before the direct policy closes the gripper."""

from controllers.cartesian_pid import CartesianPID
from policies.pickplace import DirectTrackPolicy, PickPlaceTuning


class DirectTrackPIDPolicy(DirectTrackPolicy):
    """Use the PR #3 tracking gains and limits during TRACK."""

    def __init__(self, drop_xy, tuning=PickPlaceTuning(), *, control_dt=0.05, orientation_pid=None):
        super().__init__(drop_xy, tuning)
        self.pid = CartesianPID(control_dt, orientation_pid=orientation_pid)

    def command(self, obs):
        tracking = self.state == self._track_state and obs.can_visible
        command = super().command(obs)
        if not tracking:
            self.pid.reset()
            return command

        # The inherited policy tests the distance to the can's true position.
        return self.pid.pose_target(obs.arm, command)
