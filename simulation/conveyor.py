"""Legacy feed cycle and independent continuous pipeline delivery."""

from bisect import bisect_right
from collections import deque
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


CAN_HALF_HEIGHT = 0.041
CAN_RADIUS = 0.0252
HIDE_POS = (10.0, 10.0, 10.0)
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
INLET_CAPTURE_DISTANCE = 0.05
INLET_CLEARANCE = 0.16
MIXED_INLET_CLEARANCE = 0.38
MIXED_MULTI_INLET_CLEARANCE = 0.44
INLET_TRANSIT_SECONDS = 2.0
CAN_SPACING_MARGIN = 0.02
POSTURE_MODES = ("upright", "mixed")
MIXED_POSTURES = ("upright", "lying_along", "lying_across")
MIXED_ENTRY_WIDTH_TOLERANCE = 0.06
MIXED_ENTRY_HEIGHT_TOLERANCE = 0.035
UPRIGHT_TILT_LIMIT_DEGREES = 20.0
LYING_TILT_LIMIT_DEGREES = 70.0
# Positions along the existing inlet chute, measured in metres from the
# chute-floor geom centre. Releasing near the belt exit keeps the physical
# landing stable in the requested posture.
MIXED_CHUTE_RELEASE = {
    "upright": (0.52, 0.0),
    "lying_along": (0.48, 0.0),
    "lying_across": (0.40, 0.0),
}


class Conveyor:
    def __init__(
        self, belt_speed, feed_delay_steps, *, can_names=None, feed_positions=None,
        inlet_site=None, posture_mode="upright", can_colors=None, recycle_missed=False,
        config=None, plan=None,
    ):
        self.config = config
        self.plan = plan
        self.streaming = config is not None and config.speed_profile is not None
        if self.streaming != (plan is not None):
            raise ValueError("a stream profile and plan must be supplied together")
        self.item_slots = {}
        if self.streaming:
            expected = config.planned_count(config.warmup, warmup=True) + config.planned_count(config.duration)
            if (plan.get("seed") != config.seed or len(plan.get("requests", ())) != expected
                    or "requests" not in plan or bool(plan.get("segments")) != (config.speed_profile == "V7")):
                raise ValueError("plan does not match the pipeline config")
            last_time = 0.0
            for item_id, request in enumerate(plan["requests"], 1):
                t = request.get("time", 0)
                if (request.get("item_id") != item_id or request.get("arm") not in range(3)
                        or not last_time < t <= config.warmup + config.duration
                        or request.get("step") != np.ceil(t * config.control_freq - 1e-9)):
                    raise ValueError("invalid or unordered feed request")
                last_time = t
        self.belt_speed = float(belt_speed)
        self.feed_delay_steps = int(feed_delay_steps)
        if not np.isfinite(self.belt_speed) or self.belt_speed < 0:
            raise ValueError("belt_speed must be finite and nonnegative")
        if self.feed_delay_steps < 0:
            raise ValueError("feed_delay_steps must be nonnegative")
        if posture_mode not in POSTURE_MODES:
            raise ValueError(f"posture_mode must be one of {POSTURE_MODES}")
        if posture_mode == "mixed" and inlet_site is None:
            raise ValueError("mixed postures require an inlet site")
        self.posture_mode = posture_mode
        self.can_names = None if can_names is None else tuple(can_names)
        self._can_colors = None if can_colors is None else tuple(int(color) for color in can_colors)
        if self._can_colors is not None and self.can_names is not None and len(self._can_colors) != len(self.can_names):
            raise ValueError("can_colors must have one entry per can")
        self._recycle_missed = bool(recycle_missed)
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
        self._posture_queue = deque()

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
        self._belt_geom_id = belt_id
        if self.streaming:
            self._belt_id = belt_id
            self._release_probe = mujoco.MjData(model._model)
            self._belt_qpos = model.get_joint_qpos_addr("belt_slide")
            self._belt_qvel = model.get_joint_qvel_addr("belt_slide")
            self._belt_actuator = mujoco.mj_name2id(
                model._model, mujoco.mjtObj.mjOBJ_ACTUATOR, "belt_drive"
            )
            if self._belt_actuator < 0:
                raise ValueError("streaming conveyor requires belt_drive actuator")
            self._time_origin = self._sim.data.time
            self._pickup_ranges = env.pickup_ranges
            self._motion_events = []
            self._cursor = self._step = 0
            self._slot_changed = False
            self.item_slots.clear()
            self.target_speed = self.belt_speed = self._target_speed(0.0)
            self._sim.data.qpos[self._belt_qpos] = 0.0
            self._sim.data.qvel[self._belt_qvel] = self.belt_speed
            self._sim.data.ctrl[self._belt_actuator] = self.belt_speed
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
        self._chute_frame = self._read_chute_frame(model, env) if self.posture_mode == "mixed" else None

        self.miss_count = 0
        self._hidden_steps = 0
        self._cans = []
        self._posture_queue = deque()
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
                "posture": None,
                "release_quat": UPRIGHT,
                "carry_quat": None,
                "carry_flow": None,
                "carry_width": None,
            }
            self._cans.append(state)
            if self.streaming:
                state.update(
                    slot=index, arm=env.slot_arms[index], item_id=None, settled=False, exited=False,
                    parking=np.asarray(HIDE_POS) + [0.2 * index, 0.0, 0.0],
                )
                self._park_slot(state)
            else:
                self._relocate_can(state, HIDE_POS if self._inlet_site is not None else feed_pos)

        if self.streaming:
            self._sim.forward()
        elif self._inlet_site is not None:
            self._inlet_queue = deque(range(len(self._cans)))
            self._color_queues = None
            self._color_rotation = None
            if self._can_colors is not None:
                self._color_queues = {color: deque() for color in sorted(set(self._can_colors))}
                for index, color in enumerate(self._can_colors):
                    self._color_queues[color].append(index)
                self._color_rotation = deque(sorted(self._color_queues))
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

    def posture(self, index=0):
        """Classify one can from its current simulated orientation."""
        state = self._cans[index]
        if state["hidden_steps"] > 0 or not state["entered_belt"]:
            return "unsettled"
        tilt = self._can_tilt_degrees(state)
        if tilt <= UPRIGHT_TILT_LIMIT_DEGREES:
            return "upright"
        if tilt >= LYING_TILT_LIMIT_DEGREES:
            return "lying"
        return "tilted"

    @staticmethod
    def _read_chute_frame(model, env):
        geom_id = model.geom_name2id("chute_floor")
        center = np.asarray(env.sim.data.geom_xpos[geom_id], dtype=float).copy()
        rotation = np.asarray(env.sim.data.geom_xmat[geom_id], dtype=float).reshape(3, 3).copy()
        half_size = np.asarray(model.geom_size[geom_id], dtype=float).copy()
        return center, rotation, half_size

    def _next_mixed_posture(self):
        if not self._posture_queue:
            order = np.random.permutation(len(MIXED_POSTURES))
            self._posture_queue.extend(MIXED_POSTURES[int(i)] for i in order)
        return self._posture_queue.popleft()

    def _mixed_release_pose(self, posture):
        """Place the can on the existing chute in its release posture."""
        center, rotation, half_size = self._chute_frame
        along, width_offset = MIXED_CHUTE_RELEASE[posture]
        normal = rotation[:, 2]
        if posture == "upright":
            offset = CAN_HALF_HEIGHT
            release = Rotation.from_euler("x", 180.0, degrees=True)
        elif posture == "lying_along":
            offset = CAN_RADIUS
            if self._flow_axis == 0:
                release = Rotation.from_euler("y", 90.0, degrees=True)
            else:
                release = Rotation.from_euler("x", -90.0, degrees=True)
        else:
            offset = CAN_RADIUS
            if self._flow_axis == 0:
                release = Rotation.from_euler("x", -90.0, degrees=True)
            else:
                release = Rotation.from_euler("y", 90.0, degrees=True)
        position = center + rotation @ np.array([along, width_offset, 0.0])
        position[2] += half_size[2] * rotation[2, 2]
        position = position + normal * offset
        quat = release.as_quat()  # scipy returns (x, y, z, w)
        return position, np.array([quat[3], quat[0], quat[1], quat[2]])

    def _can_tilt_degrees(self, state):
        quat_wxyz = self._sim.data.body_xquat[state["body_id"]]
        rotation = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        axis_z = rotation.as_matrix()[2, 2]
        return float(np.degrees(np.arccos(np.clip(abs(axis_z), 0.0, 1.0))))

    def _can_contact_belt(self, state):
        data = self._sim.data
        can, belt = state["geom_ids"], self._belt_geom_id
        return any(
            (contact.geom1 in can and contact.geom2 == belt)
            or (contact.geom2 in can and contact.geom1 == belt)
            for contact in (data.contact[i] for i in range(data.ncon))
        )

    def _can_flow_extent(self, state):
        """Half extent of the can along the belt flow direction in metres."""
        quat_wxyz = self._sim.data.body_xquat[state["body_id"]]
        rotation = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        axis_projection = abs(rotation.as_matrix()[self._flow_axis, 2])
        radius = state["radius"] if state["radius"] > 0.0 else CAN_RADIUS
        return radius * np.sqrt(max(0.0, 1.0 - axis_projection ** 2)) + CAN_HALF_HEIGHT * axis_projection

    def _mixed_target_matches(self, state, quat_wxyz):
        rotation = Rotation.from_quat([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]])
        axis = rotation.as_matrix()[:, 2]
        target = state["posture"]
        vertical_limit = np.sin(np.radians(UPRIGHT_TILT_LIMIT_DEGREES))
        horizontal = abs(axis[2]) <= vertical_limit
        if target == "upright":
            return abs(axis[2]) >= np.cos(np.radians(UPRIGHT_TILT_LIMIT_DEGREES))
        if target == "lying_along":
            return horizontal and abs(axis[self._flow_axis]) >= np.cos(np.radians(UPRIGHT_TILT_LIMIT_DEGREES))
        if target == "lying_across":
            return horizontal and abs(axis[self._width_axis]) >= np.cos(np.radians(UPRIGHT_TILT_LIMIT_DEGREES))
        return False

    def _mixed_entry_ready(self, state):
        data = self._sim.data
        position = data.body_xpos[state["body_id"]]
        quat_wxyz = data.body_xquat[state["body_id"]]
        velocity = data.qvel[state["qvel"]]
        return (
            position[self._flow_axis] >= self._belt_start
            and abs(position[self._width_axis] - self._belt_center[self._width_axis]) <= MIXED_ENTRY_WIDTH_TOLERANCE
            and abs(position[2] - self._can_line_z) <= MIXED_ENTRY_HEIGHT_TOLERANCE
            and self._can_contact_belt(state)
            and self._mixed_target_matches(state, quat_wxyz)
            and np.linalg.norm(velocity[:3]) < 0.2
            and np.linalg.norm(velocity[3:]) < 2.0
        )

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
        clearance = self._inlet_clearance()
        clearance_seconds = (clearance - INLET_CAPTURE_DISTANCE) / self.belt_speed
        feed_interval = max(feed_interval, INLET_TRANSIT_SECONDS + clearance_seconds)
        work_window = max_work_steps * control_timestep
        return tuple(
            index * (feed_interval + work_window) + 2 * INLET_TRANSIT_SECONDS
            + (start - capture) / self.belt_speed
            for index, start in enumerate(pickup_starts)
        )

    def _has_queued_cans(self):
        if self._can_colors is None:
            return bool(self._inlet_queue)
        return any(self._color_queues.values())

    def _pop_queued_can(self):
        if self._can_colors is None:
            return self._inlet_queue.popleft()
        for _ in range(len(self._color_rotation)):
            color = self._color_rotation.popleft()
            self._color_rotation.append(color)
            queue = self._color_queues.get(color)
            if queue:
                return queue.popleft()
        raise IndexError("inlet queue is empty")

    def _remove_queued_can(self, index):
        if self._can_colors is None:
            if index in self._inlet_queue:
                self._inlet_queue.remove(index)
            return
        queue = self._color_queues.get(self._can_colors[index])
        if queue is not None and index in queue:
            queue.remove(index)

    def _queue_can(self, index):
        if self._can_colors is None:
            self._inlet_queue.append(index)
            return
        self._color_queues[self._can_colors[index]].append(index)

    def _inlet_clearance(self):
        if self.posture_mode != "mixed":
            return INLET_CLEARANCE
        if self._can_colors is not None:
            return MIXED_MULTI_INLET_CLEARANCE
        return MIXED_INLET_CLEARANCE

    def _feed_from_inlet(self, request=None):
        """Release the next can at the top of the chute when the entrance is clear."""
        if self.streaming:
            item_id, arm = request["item_id"], request["arm"]
            event = dict(event="pool_full", time=self._step / self.config.control_freq,
                         item_id=item_id, arm=arm, slot=None)
            state = next((s for s in self._cans if s["arm"] == arm and s["hidden_steps"]), None)
            if state is None:
                return event
            sample = self._sample_release(self.plan["seed"], item_id, self.config.disturbance)
            if not self._release_can(state, sample):
                event["event"] = "blocked"
                return event
            state.update(item_id=item_id, settled=False, exited=False, hidden_steps=0)
            self.item_slots[item_id] = state["slot"]
            self._slot_changed = True
            event.update(event="released", slot=state["slot"], qpos=sample[0].tolist(), qvel=sample[1].tolist())
            return event
        if not self._has_queued_cans() or self._feed_wait_steps > 0:
            return None
        if self._last_fed_index is not None:
            previous = self._cans[self._last_fed_index]
            previous_position = self._sim.data.body_xpos[previous["body_id"], self._flow_axis]
            clearance = self._inlet_clearance()
            if not previous["hidden_steps"] and (
                not previous["entered_belt"] or previous_position < self._belt_start + clearance
            ):
                return None
        index = self._pop_queued_can()
        state = self._cans[index]
        if self.posture_mode == "mixed":
            posture = self._next_mixed_posture()
            position, quat = self._mixed_release_pose(posture)
            state["posture"] = posture
            state["release_quat"] = quat
            state["carry_quat"] = None
            state["carry_flow"] = None
            state["carry_width"] = None
            self._relocate_can(state, position, quat)
        else:
            self._relocate_can(state, state["feed_pos"])
        state["hidden_steps"] = 0
        self._last_fed_index = index
        self._feed_wait_steps = self.feed_delay_steps
        return index

    def active_items(self):
        """Return an immutable snapshot of unresolved item bindings."""
        return tuple((item_id, slot, self._cans[slot]["arm"]) for item_id, slot in self.item_slots.items())

    def _park_slot(self, state):
        """Hold an unused body away from the scene and neighbouring slots."""
        self._write_pose(state, state["parking"])

    def retire_can(self, index, *, refeed, item_id=None):
        """Remove a finished pipeline item and optionally queue the next item of its colour."""
        state = self._cans[index]
        if self.streaming:
            if refeed or self.item_slots.get(item_id) != index:
                raise ValueError("invalid or stale retirement request")
            del self.item_slots[item_id]
            state["settled"] = True
            # A missed item still occupies space on the line until it physically exits.
            pos = self._sim.data.body_xpos[state["body_id"]]
            offset = abs(pos[self._width_axis] - self._belt_center[self._width_axis])
            in_line = offset <= self._belt_size[self._width_axis] + state["radius"]
            if (state["exited"] or not in_line) and not self._gripper_contact(state):
                state.update(hidden_steps=1, item_id=None, entered_belt=False)
                self._park_slot(state)
                self._sim.forward()
                self._slot_changed = True
            return
        self._remove_queued_can(index)
        state["hidden_steps"] = 1
        state["entered_belt"] = False
        state["posture"] = None
        state["carry_quat"] = None
        state["carry_flow"] = None
        state["carry_width"] = None
        self._relocate_can(state, HIDE_POS)
        if refeed:
            self._queue_can(index)

    def _write_pose(self, state, position, quat=UPRIGHT):
        pose = self._sim.data.qpos[state["qpos"]]
        pose[:3] = position
        pose[3:] = quat
        self._sim.data.qvel[state["qvel"]] = 0.0

    def _relocate_can(self, state, position, quat=UPRIGHT):
        self._write_pose(state, position, quat)
        self._sim.forward()

    def _target_speed(self, t_s):
        """Look up the commanded belt speed at a time since reset (seconds)."""
        config = self.config
        if not 0 <= t_s <= config.warmup + config.duration + config.drain + 1e-9:
            raise ValueError("time outside the conveyor plan")
        profile = config.speed_profile
        if profile == "V5":
            return (0.2, 0.6)[int(t_s // 3) % 2]
        if profile == "V6":
            return 0.4 + 0.2 * math.sin(math.tau * t_s / 6)
        if profile == "V7":
            segments = self.plan["segments"]
            index = bisect_right(segments, (t_s, math.inf)) - 1
            if index < 0:
                raise ValueError("missing random speed at start of plan")
            return segments[index][1]
        return {"V1": 0.1, "V2": 0.2, "V3": 0.4, "V4": 0.8}[profile]

    def _sample_release(self, seed, plan_id, level):
        """Return a free joint pose (world XYZ, WXYZ) and velocity for one plan ID."""
        offset, tilt, lateral, spin = {
            "D0": (0, 0, 0, 0),
            "D1": (0.02, 5, 0.02, 0.5),
            "D2": (0.05, 20, 0.05, 2.0),
            "D3": (0.10, 45, 0.15, 5.0),
        }[level]
        rng = np.random.default_rng([seed, plan_id, 2])
        pose = np.empty(7)
        pose[:3] = self._cans[0]["feed_pos"]
        pose[1] += rng.uniform(-offset, offset)
        # Extrinsic X then Y rotation, q = q_y * q_x.
        x, y = np.deg2rad(rng.uniform(-tilt, tilt, 2)) / 2
        cx, cy, sx, sy = math.cos(x), math.cos(y), math.sin(x), math.sin(y)
        pose[3:] = (cy * cx, cy * sx, sy * cx, -sy * sx)
        velocity = np.zeros(6)
        velocity[1] = rng.uniform(-lateral, lateral)
        axis = rng.normal(size=3)
        velocity[3:] = axis * (rng.uniform(0, spin) / np.linalg.norm(axis))
        return pose, velocity

    def _release_can(self, state, sample):
        """Test a release in scratch data before committing to the simulated world."""
        pose, velocity = sample
        model = self._sim.model._model
        data = self._sim.data
        probe = self._release_probe
        probe.qpos[:] = data.qpos
        probe.qpos[state["qpos"]] = pose
        mujoco.mj_fwdPosition(model, probe)
        ids = state["geom_ids"]
        for contact in probe.contact:
            if contact.dist <= 0 and (contact.geom1 in ids or contact.geom2 in ids):
                return False
        data.qpos[state["qpos"]] = pose
        data.qvel[state["qvel"]] = velocity
        state.update(entered_belt=False, arrived=False, passed=False)
        self._sim.forward()
        return True

    def _sample_motion(self):
        """Latch first contact and station crossings, even between control frames."""
        data = self._sim.data
        for state in self._cans:
            if state["hidden_steps"] or state["settled"]:
                continue
            events = []
            if not state["entered_belt"] and self._on_belt(state):
                state["entered_belt"] = True
                events.append("belt")
            start, end = self._pickup_ranges[state["arm"]]
            x = data.qpos[state["qpos"].start]
            if not state["arrived"] and x >= start:
                state["arrived"] = True
                events.append("arrival")
            if not state["passed"] and x > end:
                state["passed"] = True
                events.append("passed")
            for event in events:
                self._motion_events.append({
                    "event": event, "item_id": state["item_id"], "slot": state["slot"],
                    "arm": state["arm"], "time": round(data.time - self._time_origin, 10),
                    "qpos": data.qpos[state["qpos"]].tolist(), "qvel": data.qvel[state["qvel"]].tolist(),
                })

    def _on_belt(self, state):
        if self.config is not None and self.config.speed_profile is not None:
            if state["hidden_steps"]:
                return False
            ids = state["geom_ids"]
            return any(
                contact.dist <= 0 and (
                    (contact.geom1 == self._belt_id and contact.geom2 in ids)
                    or (contact.geom2 == self._belt_id and contact.geom1 in ids)
                )
                for contact in self._sim.data.contact
            )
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
        if self.config is not None and self.config.speed_profile is not None:
            data = self._sim.data
            self._sample_motion()
            t_s = round(data.time - self._time_origin, 10)
            self.target_speed = self._target_speed(t_s)
            if self.config.speed_profile == "V7":
                limit = self.config.a_max * timestep
                self.belt_speed += min(limit, max(-limit, self.target_speed - self.belt_speed))
            else:
                self.belt_speed = self.target_speed
            # A conveyor has a fixed footprint and a moving contact surface.
            # The actuator drives the slide; keep that unbounded coordinate at
            # its origin so this belt patch stays within the conveyor frame.
            data.ctrl[self._belt_actuator] = self.belt_speed
            data.qpos[self._belt_qpos] = 0.0
            for state in self._cans:
                if state["hidden_steps"]:
                    self._park_slot(state)
            return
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
                if self.posture_mode == "mixed":
                    if self._mixed_entry_ready(state):
                        pose = self._sim.data.qpos[state["qpos"]]
                        capture = self._belt_start + INLET_CAPTURE_DISTANCE
                        if pose[self._flow_axis] < capture:
                            # Move the landed can onto the belt past the chute lip so
                            # it is carried by the belt instead of catching on the edge.
                            pose[self._flow_axis] = capture
                            self._sim.data.qvel[state["qvel"]] = 0.0
                        state["carry_quat"] = np.asarray(pose[3:], dtype=float).copy()
                        state["carry_flow"] = float(pose[self._flow_axis])
                        state["carry_width"] = float(pose[self._width_axis])
                        state["entered_belt"] = True
                else:
                    position = self._chute_exit_pose(state)
                    if position is not None:
                        self._write_pose(state, position)
                        state["entered_belt"] = True
            elif self._on_belt(state):
                pose = self._sim.data.qpos[state["qpos"]]
                extent = self._can_flow_extent(state) if self.posture_mode == "mixed" else state["radius"]
                gripper_contact = self._gripper_contact(state)
                if self.posture_mode == "mixed" and gripper_contact:
                    # A grasped can follows the arm instead of the belt.
                    state["carry_flow"] = None
                    state["carry_width"] = None
                if self.belt_speed > 0 and not gripper_contact:
                    advance = self.belt_speed * timestep
                    if self.posture_mode == "mixed":
                        if state.get("carry_flow") is None:
                            state["carry_flow"] = float(pose[self._flow_axis])
                            state["carry_width"] = float(pose[self._width_axis])
                        if leading is not None:
                            lead_x, lead_extent = leading
                            spacing = lead_extent + extent + CAN_SPACING_MARGIN
                            advance = min(advance, max(0.0, lead_x - spacing - state["carry_flow"]))
                        state["carry_flow"] += advance
                        pose[self._flow_axis] = state["carry_flow"]
                        if state.get("carry_width") is not None:
                            pose[self._width_axis] = state["carry_width"]
                        if state.get("posture") == "lying_along" and state.get("carry_quat") is not None:
                            # Hold the settled posture while the belt carries an
                            # along-flow lying can, suppressing pitch rocking caused
                            # by single-point contact on its end.
                            pose[3:] = state["carry_quat"]
                        self._sim.data.qvel[state["qvel"]][:] = 0.0
                    else:
                        if leading is not None:
                            lead_x, lead_extent = leading
                            spacing = lead_extent + state["radius"] + CAN_SPACING_MARGIN
                            advance = min(advance, max(0.0, lead_x - spacing - pose[self._flow_axis]))
                        pose[self._flow_axis] += advance
                        pose[3:] = UPRIGHT
                        # Prevent the integrator from adding linear motion to the belt motion.
                        self._sim.data.qvel[state["qvel"]][:3] = 0.0
                if self._inlet_site is not None and (
                    abs(pose[self._width_axis] - self._belt_center[self._width_axis]) <= 2 * state["radius"]
                ):
                    leading = (pose[self._flow_axis], extent)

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
        if self.streaming:
            self._step += 1
            self._sim.forward()
            self._sample_motion()
            events, self._motion_events = self._motion_events, []
            # Keep the final pose available to the evaluator. It explicitly settles
            # unresolved IDs after sampling last-frame contacts and collision flags.
            retiring = []
            for state in self._cans:
                if state["hidden_steps"]:
                    continue
                pos = self._sim.data.body_xpos[state["body_id"]]
                if not state["exited"] and (pos[2] < 0.75 or pos[self._flow_axis] > self._belt_end):
                    state["exited"] = True
                    events.append(dict(event="exit", time=self._step / self.config.control_freq,
                                       item_id=state["item_id"], arm=state["arm"], slot=state["slot"]))
                if state["settled"]:
                    # A failed pick may still be touching a finger at settlement.
                    # Recheck once it has been released outside the conveyor.
                    offset = abs(pos[self._width_axis] - self._belt_center[self._width_axis])
                    off_line = offset > self._belt_size[self._width_axis] + state["radius"]
                    if (state["exited"] or off_line) and not self._gripper_contact(state):
                        retiring.append(state)
            requests = self.plan["requests"]
            while self._cursor < len(requests) and requests[self._cursor]["step"] <= self._step:
                events.append(self._feed_from_inlet(requests[self._cursor]))
                self._cursor += 1
            for state in retiring:
                state.update(hidden_steps=1, item_id=None, entered_belt=False)
                self._park_slot(state)
            if retiring:
                self._slot_changed = True
                self._sim.forward()
            info = {
                "item_events": events, "slot_changed": self._slot_changed,
                "target_speed": self.target_speed, "belt_speed": self.belt_speed,
                "conveyor_can_visible": self.visible_flags(),
                "conveyor_can_on_belt": tuple(self._on_belt(state) for state in self._cans),
            }
            self._slot_changed = False
            return info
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
                        if self._recycle_missed and self._inlet_site is not None:
                            state["entered_belt"] = False
                            state["posture"] = None
                            state["carry_quat"] = None
                            state["carry_flow"] = None
                            state["carry_width"] = None
                            self._remove_queued_can(index)
                            self._queue_can(index)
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
