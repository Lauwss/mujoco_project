"""Position-driven conveyor and can feed cycle."""

import numpy as np


CAN_HALF_HEIGHT = 0.041
HIDE_POS = (10.0, 10.0, 10.0)
UPRIGHT = (1.0, 0.0, 0.0, 0.0)


class Conveyor:
    def __init__(self, belt_speed, feed_delay_steps):
        self.belt_speed = float(belt_speed)
        self.feed_delay_steps = int(feed_delay_steps)
        if not np.isfinite(self.belt_speed) or self.belt_speed < 0:
            raise ValueError("belt_speed must be finite and nonnegative")
        if self.feed_delay_steps < 0:
            raise ValueError("feed_delay_steps must be nonnegative")
        self.miss_count = 0
        self._hidden_steps = 0

    def reset(self, env):
        self._sim = env.sim
        model = self._sim.model
        can = next(obj for obj in env.objects if obj.name == "Can")
        self._can_body = env.obj_body_id["Can"]
        self._can_geom_ids = set(env.obj_geom_id["Can"])
        self._gripper_geom_ids = {
            model.geom_name2id(name) for name in env.robots[0].gripper["right"].contact_geoms
        }
        self._qpos = slice(*model.get_joint_qpos_addr(can.joints[0]))
        self._qvel = slice(*model.get_joint_qvel_addr(can.joints[0]))

        self._sim.forward()
        belt_id = model.geom_name2id("belt_surface")
        feed_id = model.site_name2id("conveyor_feed")
        center = self._sim.data.geom_xpos[belt_id]
        size = model.geom_size[belt_id]
        self._belt_x = center[0]
        self._belt_half_width = size[0]
        self._can_line_z = center[2] + size[2] + CAN_HALF_HEIGHT
        self._feed_pos = self._sim.data.site_xpos[feed_id].copy()
        self.miss_count = 0
        self._hidden_steps = 0
        self._relocate_can(self._feed_pos)

    def can_position(self):
        return self._sim.data.body_xpos[self._can_body].copy()

    def _write_pose(self, position):
        pose = self._sim.data.qpos[self._qpos]
        pose[:3] = position
        pose[3:] = UPRIGHT
        self._sim.data.qvel[self._qvel] = 0.0

    def _relocate_can(self, position):
        self._write_pose(position)
        self._sim.forward()

    def _on_belt(self):
        x, _, z = self.can_position()
        return (
            abs(x - self._belt_x) < self._belt_half_width + 0.02
            and abs(z - self._can_line_z) < 0.03
        )

    def _gripper_contact(self):
        data = self._sim.data
        can, grip = self._can_geom_ids, self._gripper_geom_ids
        return any(
            (contact.geom1 in can and contact.geom2 in grip)
            or (contact.geom2 in can and contact.geom1 in grip)
            for contact in (data.contact[i] for i in range(data.ncon))
        )

    def _can_move_with_belt(self):
        return self._on_belt() and not self._gripper_contact()

    def before_substep(self, timestep):
        if self._hidden_steps > 0:
            self._write_pose(HIDE_POS)
        elif self.belt_speed > 0 and self._can_move_with_belt():
            pose = self._sim.data.qpos[self._qpos]
            pose[1] += self.belt_speed * timestep
            pose[3:] = UPRIGHT
            # Prevent the integrator from adding linear motion to the belt motion.
            self._sim.data.qvel[self._qvel][:3] = 0.0

    def after_control_step(self):
        info = {"belt_speed": self.belt_speed}
        if self._hidden_steps > 0:
            self._hidden_steps -= 1
            if self._hidden_steps == 0:
                self._relocate_can(self._feed_pos)
                info["conveyor_fed"] = True
        else:
            _, y, z = self.can_position()
            if z < 0.75 or y > 1.05:
                self.miss_count += 1
                self._hidden_steps = self.feed_delay_steps
                info["conveyor_miss"] = True
                if self._hidden_steps:
                    self._relocate_can(HIDE_POS)
                else:
                    self._relocate_can(self._feed_pos)
                    info["conveyor_fed"] = True

        info["conveyor_can_visible"] = self._hidden_steps == 0
        info["conveyor_can_on_belt"] = self._can_move_with_belt()
        return info
