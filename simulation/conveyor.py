"""Position-driven conveyor and can feed cycle."""

from collections import deque

import numpy as np


CAN_HALF_HEIGHT = 0.041
HIDE_POS = (10.0, 10.0, 10.0)
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
INLET_CAPTURE_DISTANCE = 0.05
INLET_CLEARANCE = 0.16
INLET_TRANSIT_SECONDS = 2.0
CAN_SPACING_MARGIN = 0.02


class Conveyor:
    def __init__(self, belt_speed, feed_delay_steps, *, can_names=None, feed_positions=None, inlet_site=None):
        self.belt_speed = float(belt_speed)
        self.feed_delay_steps = int(feed_delay_steps)
        if not np.isfinite(self.belt_speed) or self.belt_speed < 0:
            raise ValueError("belt_speed must be finite and nonnegative")
        if self.feed_delay_steps < 0:
            raise ValueError("feed_delay_steps must be nonnegative")
        self.can_names = None if can_names is None else tuple(can_names)
        if feed_positions is not None:
            feed_positions = tuple(np.asarray(p, dtype=float) for p in feed_positions)
        if inlet_site is not None and feed_positions is not None:
            raise ValueError("choose a shared inlet or per-can feed positions")
        self._feed_positions = feed_positions
        self._inlet_site = inlet_site
        self.miss_count = 0
        self._hidden_steps = 0
        self._cans = []
        self._names = ()

    def reset(self, env):
        self._sim = env.sim
        model = self._sim.model
        names = ("Can",) if self.can_names is None else self.can_names
        self._names = names
        can_objects = {obj.name: obj for obj in env.objects}
        missing = [name for name in names if name not in can_objects]
        if missing:
            raise ValueError(f"conveyor can objects not found: {missing}")
        if self._feed_positions is not None and len(self._feed_positions) != len(names):
            raise ValueError("feed_positions must have one entry per can")

        gripper_ids = {
            model.geom_name2id(name)
            for robot in env.robots
            for name in robot.gripper["right"].contact_geoms
        }

        self._sim.forward()
        belt_id = model.geom_name2id("belt_surface")
        self._belt_center = np.asarray(self._sim.data.geom_xpos[belt_id], dtype=float).copy()
        self._belt_size = np.asarray(model.geom_size[belt_id], dtype=float).copy()
        self._flow_axis = 1 if self._belt_size[1] >= self._belt_size[0] else 0
        self._width_axis = 1 - self._flow_axis
        self._can_line_z = self._belt_center[2] + self._belt_size[2] + CAN_HALF_HEIGHT
        self._belt_start = self._belt_center[self._flow_axis] - self._belt_size[self._flow_axis]
        self._belt_end = self._belt_center[self._flow_axis] + self._belt_size[self._flow_axis] + 0.1
        feed_site = None
        if self._feed_positions is None:
            feed_id = model.site_name2id(self._inlet_site or "conveyor_feed")
            feed_site = np.asarray(self._sim.data.site_xpos[feed_id], dtype=float).copy()

        self.miss_count = 0
        self._hidden_steps = 0
        self._cans = []
        for index, name in enumerate(names):
            can = can_objects[name]
            feed_pos = feed_site.copy() if self._feed_positions is None else self._feed_positions[index].copy()
            state = {
                "name": name,
                "body_id": env.obj_body_id[name],
                "geom_ids": set(env.obj_geom_id[name]),
                "qpos": slice(*model.get_joint_qpos_addr(can.joints[0])),
                "qvel": slice(*model.get_joint_qvel_addr(can.joints[0])),
                "hidden_steps": int(self._inlet_site is not None),
                "feed_pos": feed_pos,
                "entered_belt": self._inlet_site is None,
                "radius": can.horizontal_radius if self._inlet_site is not None else 0.0,
            }
            self._cans.append(state)
            self._relocate_can(state, HIDE_POS if self._inlet_site is not None else feed_pos)

        if self._inlet_site is not None:
            self._inlet_queue = deque(range(len(self._cans)))
            self._last_fed_index = None
            self._feed_wait_steps = 0
            self._feed_from_inlet()

        # Keep the original single-can attributes for callers that inspect them.
        first = self._cans[0]
        self._can_body = first["body_id"]
        self._can_geom_ids = first["geom_ids"]
        self._qpos = first["qpos"]
        self._qvel = first["qvel"]
        self._feed_pos = first["feed_pos"].copy()
        self._gripper_geom_ids = gripper_ids

    def can_position(self, index=0):
        return self._sim.data.body_xpos[self._cans[index]["body_id"]].copy()

    def visible_flags(self):
        return tuple(state["hidden_steps"] == 0 for state in self._cans)

    def on_belt_flags(self):
        return tuple(self._can_move_with_belt(state) for state in self._cans)

    def transport_deadlines(self, pickup_starts, control_timestep, max_work_steps):
        """Return each inlet-to-pickup deadline in seconds since reset."""
        feed_interval = self.feed_delay_steps * control_timestep
        if self.belt_speed == 0:
            return tuple(2 * INLET_TRANSIT_SECONDS + index * feed_interval for index, _ in enumerate(pickup_starts))
        capture = self._belt_start + INLET_CAPTURE_DISTANCE
        clearance_seconds = (INLET_CLEARANCE - INLET_CAPTURE_DISTANCE) / self.belt_speed
        feed_interval = max(feed_interval, INLET_TRANSIT_SECONDS + clearance_seconds)
        work_window = max_work_steps * control_timestep
        return tuple(
            index * (feed_interval + work_window) + 2 * INLET_TRANSIT_SECONDS
            + (start - capture) / self.belt_speed
            for index, start in enumerate(pickup_starts)
        )

    def _feed_from_inlet(self):
        """Release the next can at the top of the chute when the entrance is clear."""
        if not self._inlet_queue or self._feed_wait_steps > 0:
            return None
        if self._last_fed_index is not None:
            previous = self._cans[self._last_fed_index]
            previous_position = self._sim.data.body_xpos[previous["body_id"], self._flow_axis]
            if not previous["hidden_steps"] and (
                not previous["entered_belt"] or previous_position < self._belt_start + INLET_CLEARANCE
            ):
                return None
        index = self._inlet_queue.popleft()
        state = self._cans[index]
        self._relocate_can(state, state["feed_pos"])
        state["hidden_steps"] = 0
        self._last_fed_index = index
        self._feed_wait_steps = self.feed_delay_steps
        return index

    def retire_can(self, index, *, refeed):
        """Remove a finished pipeline item and optionally queue the next item of its colour."""
        state = self._cans[index]
        if index in self._inlet_queue:
            self._inlet_queue.remove(index)
        state["hidden_steps"] = 1
        state["entered_belt"] = False
        self._relocate_can(state, HIDE_POS)
        if refeed:
            self._inlet_queue.append(index)

    def _write_pose(self, state, position):
        pose = self._sim.data.qpos[state["qpos"]]
        pose[:3] = position
        pose[3:] = UPRIGHT
        self._sim.data.qvel[state["qvel"]] = 0.0

    def _relocate_can(self, state, position):
        self._write_pose(state, position)
        self._sim.forward()

    def _on_belt(self, state):
        position = self._sim.data.body_xpos[state["body_id"]]
        width_margin = self._belt_size[self._width_axis] + 0.02
        return (
            state["entered_belt"]
            and abs(position[self._width_axis] - self._belt_center[self._width_axis]) < width_margin
            and abs(position[2] - self._can_line_z) < 0.03
        )

    def _gripper_contact(self, state):
        data = self._sim.data
        can, grip = state["geom_ids"], self._gripper_geom_ids
        return any(
            (contact.geom1 in can and contact.geom2 in grip)
            or (contact.geom2 in can and contact.geom1 in grip)
            for contact in (data.contact[i] for i in range(data.ncon))
        )

    def _can_move_with_belt(self, state):
        return self._on_belt(state) and not self._gripper_contact(state)

    def before_substep(self, timestep):
        leading = None
        cans = self._cans
        if self._inlet_site is not None:
            # Reused bodies can enter the belt in a different order than their model indices.
            positions = self._sim.data.body_xpos
            cans = sorted(cans, key=lambda state: positions[state["body_id"], self._flow_axis], reverse=True)
        for state in cans:
            if state["hidden_steps"] > 0:
                self._write_pose(state, HIDE_POS)
            elif not state["entered_belt"]:
                position = self._chute_exit_pose(state)
                if position is not None:
                    self._write_pose(state, position)
                    state["entered_belt"] = True
            elif self._on_belt(state):
                pose = self._sim.data.qpos[state["qpos"]]
                if self.belt_speed > 0 and not self._gripper_contact(state):
                    advance = self.belt_speed * timestep
                    if leading is not None:
                        lead_x, radius = leading
                        spacing = radius + state["radius"] + CAN_SPACING_MARGIN
                        advance = min(advance, max(0.0, lead_x - spacing - pose[self._flow_axis]))
                    pose[self._flow_axis] += advance
                    pose[3:] = UPRIGHT
                    # Prevent the integrator from adding linear motion to the belt motion.
                    self._sim.data.qvel[state["qvel"]][:3] = 0.0
                if self._inlet_site is not None and (
                    abs(pose[self._width_axis] - self._belt_center[self._width_axis]) <= 2 * state["radius"]
                ):
                    leading = (pose[self._flow_axis], state["radius"])

    def _chute_exit_pose(self, state):
        """Return the upright centerline pose after a sliding can reaches the belt."""
        position = self._sim.data.qpos[state["qpos"]][:3].copy()
        if position[self._flow_axis] < self._belt_start + INLET_CAPTURE_DISTANCE:
            return None
        if abs(position[self._width_axis] - self._belt_center[self._width_axis]) >= 0.03:
            return None
        if abs(position[2] - self._can_line_z) >= 0.03:
            return None
        position[self._width_axis] = self._belt_center[self._width_axis]
        position[2] = self._can_line_z
        return position

    def after_control_step(self):
        info = {"belt_speed": self.belt_speed}
        visible = []
        on_belt = []
        for index, state in enumerate(self._cans):
            if state["hidden_steps"] > 0:
                if self._inlet_site is None:
                    state["hidden_steps"] -= 1
                    if state["hidden_steps"] == 0:
                        self._relocate_can(state, state["feed_pos"])
                        info["conveyor_fed"] = True
            else:
                position = self._sim.data.body_xpos[state["body_id"]]
                if position[2] < 0.75 or position[self._flow_axis] > self._belt_end:
                    self.miss_count += 1
                    state["hidden_steps"] = 1 if self._inlet_site is not None else self.feed_delay_steps
                    info["conveyor_miss"] = True
                    info.setdefault("conveyor_miss_indices", []).append(index)
                    if state["hidden_steps"]:
                        self._relocate_can(state, HIDE_POS)
                    else:
                        self._relocate_can(state, state["feed_pos"])
                        info["conveyor_fed"] = True
            visible.append(state["hidden_steps"] == 0)
            on_belt.append(self._can_move_with_belt(state))

        if self._inlet_site is not None:
            self._feed_wait_steps = max(0, self._feed_wait_steps - 1)
            fed = self._feed_from_inlet()
            if fed is not None:
                visible[fed] = True
                info["conveyor_fed"] = True

        if len(self._cans) == 1:
            info["conveyor_can_visible"] = visible[0]
            info["conveyor_can_on_belt"] = on_belt[0]
            self._hidden_steps = self._cans[0]["hidden_steps"]
        else:
            info["conveyor_can_visible"] = tuple(visible)
            info["conveyor_can_on_belt"] = tuple(on_belt)
        return info
