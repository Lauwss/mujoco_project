"""Pick-and-place policies based on the current can position."""

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from controllers.cartesian_pid import CartesianPID
from controllers.panda import ArmCommand


@dataclass(frozen=True)
class GraspObjectGeometry:
    """Upright cylinder dimensions and graspable band relative to its origin, in metres."""

    radius: float = 0.0252
    bottom: float = -0.041
    top: float = 0.041
    grasp_height: tuple[float, float] = (-0.025, 0.035)
    side_contact_half_width: float = 0.008


@dataclass(frozen=True)
class GraspGripperGeometry:
    """Panda collision geometry in the grip_site frame, measured in metres."""

    # Outward-rounded bounds of the robosuite Panda hand collision mesh.
    palm_min: tuple[float, float, float] = (-0.1005, -0.0317, -0.123)
    palm_max: tuple[float, float, float] = (0.104, 0.0317, -0.031)
    pad_z: float = -0.0036
    pad_inner_at_zero: float = 0.0005
    pad_half_width: float = 0.008
    minimum_pad_overlap: float = 0.004
    jaw_clearance: float = 0.001
    palm_clearance: float = 0.001


@dataclass(frozen=True)
class GraspCheck:
    """Offsets and signed clearances in metres, with unitless window ratios."""

    should_close: bool
    height: float
    closing_offset: float
    pad_width_offset: float
    palm_clearance: float
    predicted_palm_clearance: float
    height_ratio: float
    closing_ratio: float | None
    pad_width_ratio: float | None
    minimum_grip_z: float


def _palm_clearance(lower, upper, radius, bottom, top):
    """Signed separating clearance between a box and an upright cylinder."""
    xy_gap = np.maximum(lower[:2], -upper[:2])
    horizontal = np.linalg.norm(np.maximum(xy_gap, 0.0)) + min(max(xy_gap), 0.0) - radius
    vertical = max(lower[2] - top, bottom - upper[2])
    return float(max(horizontal, vertical))


def _palm_sweep(clearance_at, start_clearance, delta, margin):
    """Return a clearance lower bound and the safe fraction of a straight translation."""
    length = np.linalg.norm(delta)
    if length == 0.0:
        return start_clearance, float(start_clearance >= margin)
    samples = int(np.ceil(length / 0.002))
    spacing = length / samples
    previous = minimum = start_clearance
    safe_samples = 0.0
    for index in range(1, samples + 1):
        current = clearance_at(delta * (index / samples))
        # Distance can decrease by at most the distance travelled from either endpoint.
        segment_minimum = min(previous, current, (previous + current - spacing) / 2.0)
        minimum = min(minimum, segment_minimum)
        if safe_samples == index - 1 and previous >= margin:
            safe_samples += 1.0 if segment_minimum >= margin else min(1.0, (previous - margin) / spacing)
        previous = current
    return float(minimum), float(safe_samples / samples)


def evaluate_grasp_closure(
    object_geometry: GraspObjectGeometry,
    object_center_xyz: Sequence[float],
    gripper_geometry: GraspGripperGeometry,
    panda_pose: Sequence[float],
    *,
    finger_qpos: Sequence[float],
    relative_stop_delta_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    palm_clearance_at: Callable[[np.ndarray], float] | None = None,
) -> GraspCheck:
    """Check an upright object's grasp window and the palm sweep during stopping.

    The Panda pose is world XYZ followed by the grip_site XYZW quaternion.
    The stop delta is the predicted palm displacement relative to the object,
    in world metres, over the stopping horizon with orientation held fixed.
    An optional distance query measures signed clearance at such a displacement.
    """
    obj, gripper = object_geometry, gripper_geometry
    center = np.asarray(object_center_xyz, dtype=float)
    pose = np.asarray(panda_pose, dtype=float)
    fingers = np.asarray(finger_qpos, dtype=float)
    stop_delta = np.asarray(relative_stop_delta_xyz, dtype=float)
    if center.shape != (3,) or pose.shape != (7,) or fingers.shape != (2,) or stop_delta.shape != (3,):
        raise ValueError("grasp check requires XYZ, XYZ/XYZW, two finger positions, and XYZ stop displacement")
    if not np.isfinite(np.r_[center, pose, fingers, stop_delta]).all():
        raise ValueError("grasp check inputs must be finite")
    height_min, height_max = obj.grasp_height
    if not obj.bottom <= height_min < height_max <= obj.top or not obj.radius > 0.0:
        raise ValueError("grasp geometry requires a positive radius and a grasp band inside the object")
    rotation = Rotation.from_quat(pose[3:]).as_matrix()
    grip_from_object = pose[:3] - center
    object_mid_height = (obj.bottom + obj.top) / 2.0
    local_center = rotation.T @ (np.array([0.0, 0.0, object_mid_height]) - grip_from_object)
    left = gripper.pad_inner_at_zero - fingers[0]
    right = -gripper.pad_inner_at_zero - fingers[1]
    jaw_center = (left + right) / 2.0
    closing_offset = local_center[0] - jaw_center
    pad_width_offset = local_center[1]
    height = grip_from_object[2] + rotation[2, 0] * jaw_center + rotation[2, 2] * gripper.pad_z

    object_half_height = (obj.top - obj.bottom) / 2.0
    opening_half_extent = (
        obj.radius * np.linalg.norm(rotation[:2, 0]) + object_half_height * abs(rotation[2, 0])
    )
    closing_margin = (right - left) / 2.0 - opening_half_extent - gripper.jaw_clearance
    width_margin = gripper.pad_half_width + obj.side_contact_half_width - gripper.minimum_pad_overlap
    height_ratio = abs(2.0 * height - height_min - height_max) / (height_max - height_min)
    closing_ratio = abs(closing_offset) / closing_margin if closing_margin > 0.0 else None
    can_overlap = gripper.minimum_pad_overlap <= 2.0 * min(gripper.pad_half_width, obj.side_contact_half_width)
    width_ratio = abs(pad_width_offset) / width_margin if can_overlap and width_margin > 0.0 else None

    if palm_clearance_at is None:
        palm_min, palm_max = np.asarray(gripper.palm_min), np.asarray(gripper.palm_max)
        palm_center = rotation @ ((palm_min + palm_max) / 2.0)
        palm_half_extent = np.abs(rotation) @ ((palm_max - palm_min) / 2.0)
        lower = grip_from_object + palm_center - palm_half_extent
        upper = grip_from_object + palm_center + palm_half_extent
        clearance = _palm_clearance(lower, upper, obj.radius, obj.bottom, obj.top)
        predicted = _palm_clearance(
            lower + np.minimum(stop_delta, 0.0), upper + np.maximum(stop_delta, 0.0),
            obj.radius, obj.bottom, obj.top,
        )
        minimum_grip_z = center[2] + obj.top + gripper.palm_clearance - (
            palm_center[2] - palm_half_extent[2]
        )
    else:
        clearance = palm_clearance_at(np.zeros(3))
        predicted, _ = _palm_sweep(palm_clearance_at, clearance, stop_delta, gripper.palm_clearance)
        # From the measured distance alone, this much vertical travel is safe.
        minimum_grip_z = pose[2] + gripper.palm_clearance - clearance
    return GraspCheck(
        should_close=bool(
            closing_ratio is not None and width_ratio is not None
            and max(height_ratio, closing_ratio, width_ratio) <= 1.0
            and predicted >= gripper.palm_clearance
        ),
        height=float(height), closing_offset=float(closing_offset), pad_width_offset=float(pad_width_offset),
        palm_clearance=clearance, predicted_palm_clearance=predicted,
        height_ratio=float(height_ratio), closing_ratio=None if closing_ratio is None else float(closing_ratio),
        pad_width_ratio=None if width_ratio is None else float(width_ratio), minimum_grip_z=float(minimum_grip_z),
    )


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
    approach_timeout: int = 100
    # 世界坐标系抓取姿态目标（roll, pitch, yaw，弧度）。None 表示不启用姿态通道，
    # OSC 保持零旋转增量，夹爪姿态只由接触反力决定（会一直被顶斜/朝下）。
    target_rpy: tuple[float, float, float] | None = None
    # 基类默认 0：HOVER/DESCEND 路线不需要横向闸门。direct 路线在
    # ``DirectTrackPolicy.default_tuning()`` 里显式打开，作为“已对齐”的判定线，
    # 由该策略的斜向锥改写为连续降高，不做高度冻结。
    lateral_gate: float = 0.0
    horizontal_lookahead_seconds: float = 0.20
    grasp_stop_seconds: float = 0.10
    grasp_object: GraspObjectGeometry = GraspObjectGeometry()
    grasp_gripper: GraspGripperGeometry = GraspGripperGeometry()
    grasp_contact_steps: int = 3


@dataclass(frozen=True)
class PickPlaceDecision:
    """Task target and transition chosen for the most recent control step."""

    state: str
    next_state: str
    goal_xyz: Sequence[float] | np.ndarray
    reason: str | None = None
    goal_rpy: tuple[float, float, float] | None = None
    grasp_check: GraspCheck | None = None


class PickPlacePolicy:
    _first_state = "HOVER"
    _track_state = "DESCEND"

    def __init__(self, drop_xy, tuning=PickPlaceTuning()):
        self.drop_xy = np.asarray(drop_xy)
        self.tuning = tuning
        self._state = self._first_state
        self._state_steps = 0
        self._grasp_contact_steps = 0
        self._previous_can_sample = None
        self._previous_grasp_sample = None
        self._grip_z_floor = None
        self._grasp_observation = None
        self._approach_steps_before_grasp = 0
        self.last_decision = None

    @property
    def state(self):
        return self._state

    @property
    def approach_timed_out(self):
        decision = self.last_decision
        return (
            decision is not None and decision.state in (self._track_state, "GRASP")
            and decision.next_state == self._track_state and decision.reason == "timeout"
        )

    def _enter(self, state):
        self._state = state
        self._state_steps = 0
        self._grasp_contact_steps = 0

    def _tracking_target(self, can):
        return can + [0.0, 0.0, self.tuning.grasp_offset]

    def _apply_lateral_gate(self, target, eef):
        """Hold the descent height until the horizontal offset is inside the gate."""
        gate = self.tuning.lateral_gate
        if gate <= 0.0:
            return np.asarray(target, dtype=float), False
        target = np.asarray(target, dtype=float)
        drift = float(np.linalg.norm(target[:2] - np.asarray(eef)[:2]))
        if drift <= gate:
            return target, False
        hold_z = max(float(eef[2]), float(target[2]))
        return np.array([target[0], target[1], hold_z]), True

    def _horizontal_tracking_offset(self, obs):
        """Estimate the can's world XY displacement over the lookahead time."""
        previous = self._previous_can_sample
        can_xy = obs.can_pos[:2]
        self._previous_can_sample = (obs.time, can_xy.copy())
        if previous is None:
            return None
        previous_time, previous_xy = previous
        elapsed = obs.time - previous_time
        if elapsed <= 0.0:
            return None
        velocity_xy = (can_xy - previous_xy) / elapsed
        return velocity_xy * self.tuning.horizontal_lookahead_seconds

    def _advance_when_ready(self, next_state, reached, timeout):
        if reached or self._state_steps > timeout:
            self._enter(next_state)
            return "target_reached" if reached else "timeout"
        return None

    def _check_grasp(self, obs):
        relative = obs.arm.eef_pos - obs.can_pos
        previous = self._previous_grasp_sample
        self._previous_grasp_sample = (obs.time, relative)
        delta = np.zeros(3)
        has_motion_sample = previous is not None and obs.time > previous[0]
        if has_motion_sample:
            delta = (relative - previous[1]) * (self.tuning.grasp_stop_seconds / (obs.time - previous[0]))
        result = evaluate_grasp_closure(
            self.tuning.grasp_object, obs.can_pos, self.tuning.grasp_gripper,
            np.r_[obs.arm.eef_pos, obs.arm.eef_quat], finger_qpos=obs.arm.gripper_qpos,
            relative_stop_delta_xyz=delta, palm_clearance_at=getattr(obs, "palm_clearance_at", None),
        )
        return result if has_motion_sample else replace(result, should_close=False)

    def _limit_grasp_descent(self, command):
        """Limit the final Cartesian target using the current palm geometry."""
        obs = self._grasp_observation
        floor = self._grip_z_floor
        if obs is not None and command.gripper < 0.0:
            # Aim just inside the top of the grasp band while the fingers are open.
            low, high = self.tuning.grasp_object.grasp_height
            entry_height = high - 0.05 * (high - low)
            entry_z = obs.arm.eef_pos[2] + entry_height - self.last_decision.grasp_check.height
            floor = entry_z if floor is None else max(floor, entry_z)
        if floor is not None and command.target_xyz[2] < floor:
            target = np.array(command.target_xyz, dtype=float, copy=True)
            target[2] = floor
            command = replace(command, target_xyz=target)

        if obs is None or command.target_xyz[2] >= obs.arm.eef_pos[2]:
            return command
        eef = obs.arm.eef_pos
        delta = np.asarray(command.target_xyz) - eef
        clearance = self.last_decision.grasp_check.palm_clearance
        margin = self.tuning.grasp_gripper.palm_clearance
        _, safe_fraction = _palm_sweep(obs.palm_clearance_at, clearance, delta, margin)
        if safe_fraction == 1.0:
            return command

        # Keep pursuing the can horizontally while limiting the descent.
        clipped_delta = delta * safe_fraction
        adjusted_delta = np.array([*delta[:2], clipped_delta[2]])
        _, adjusted_fraction = _palm_sweep(obs.palm_clearance_at, clearance, adjusted_delta, margin)
        if adjusted_fraction == 1.0:
            return replace(command, target_xyz=eef + adjusted_delta)
        return replace(command, target_xyz=eef + clipped_delta)

    def command(self, obs):
        state = self._state
        eef = obs.arm.eef_pos
        can = obs.can_pos
        if can is None:
            raise ValueError("PickPlacePolicy requires the Can_pos object observation")

        self._grip_z_floor = None
        self._grasp_observation = None
        if not obs.can_visible:
            self._enter(self._first_state)
            self._previous_can_sample = None
            self._previous_grasp_sample = None
            self.last_decision = PickPlaceDecision(state, self._state, eef, "awaiting_feed")
            return ArmCommand(eef, gripper=-1.0)

        self._state_steps += 1
        gripper = -1.0
        reason = None
        grasp_check = None
        follow_can_during_closure = False
        if state == "HOVER":
            target = can + [0.0, 0.0, self.tuning.hover_offset]
            reached = np.linalg.norm(target - eef) < self.tuning.hover_tolerance
            reason = self._advance_when_ready(self._track_state, reached, self.tuning.hover_timeout)
        elif state in (self._track_state, "GRASP"):
            grasp_check = self._check_grasp(obs)
            if state == self._track_state:
                # 横向闸门 / 斜向接近锥：基类 gate=0 原样返回，direct 路线在此改写高度。
                target, gated = self._apply_lateral_gate(self._tracking_target(can), eef)
                if gated:
                    reason = "awaiting_alignment"
            else:
                target = eef
            if getattr(obs, "palm_clearance_at", None) is None:
                self._grip_z_floor = grasp_check.minimum_grip_z
            else:
                self._grasp_observation = obs
            margin = self.tuning.grasp_gripper.palm_clearance
            if grasp_check.predicted_palm_clearance < margin:
                recovery_z = eef[2] + margin - grasp_check.predicted_palm_clearance
                self._grip_z_floor = max(self._grip_z_floor, recovery_z) if self._grip_z_floor is not None else recovery_z
                reason = "palm_clearance"
                if state == "GRASP":
                    self._enter(self._track_state)
                    self._state_steps = self._approach_steps_before_grasp
            elif state == "GRASP":
                gripper = 1.0
                both_fingerpads = getattr(obs, "both_fingerpads_in_contact", None)
                self._grasp_contact_steps = self._grasp_contact_steps + 1 if both_fingerpads else 0
                if both_fingerpads and self._grasp_contact_steps >= self.tuning.grasp_contact_steps:
                    self._enter("LIFT")
                    reason = "grasp_contact_confirmed"
                elif self._state_steps >= self.tuning.grasp_steps:
                    self._enter("LIFT")
                    reason = "grasp_window_elapsed"
            elif grasp_check.should_close:
                self._approach_steps_before_grasp = self._state_steps
                self._enter("GRASP")
                self._state_steps = 1
                gripper = 1.0
                reason = "grasp_ready"
            if self._state == self._track_state and self._state_steps > self.tuning.approach_timeout:
                reason = "timeout"
            follow_can_during_closure = gripper > 0.0 and getattr(obs, "finger_contact", None) is False
            if follow_can_during_closure:
                target = np.array([*can[:2], eef[2]])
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
        self.last_decision = PickPlaceDecision(state, self._state, target, reason, target_rpy, grasp_check)
        if reason == "grasp_ready" and not follow_can_during_closure:
            target = eef
        sample_can_motion = state in ("HOVER", "DESCEND") or self._grasp_observation is not None
        if sample_can_motion and self.tuning.horizontal_lookahead_seconds > 0.0:
            offset_xy = self._horizontal_tracking_offset(obs)
            if offset_xy is not None and ((state == "DESCEND" and gripper < 0) or follow_can_during_closure):
                target = target + [*offset_xy, 0.0]
        return self._limit_grasp_descent(ArmCommand(target, gripper, target_rpy=target_rpy))


class DirectTrackPolicy(PickPlacePolicy):
    """组长的直接抓取：跳过 HOVER，从 TRACK 直接斜向扑向罐子并夹住。

    与 ``PickPlacePolicy`` 的 HOVER→DESCEND 两段式不同，这里没有高度冻结：
    TRACK 期间水平与垂直由同一条命令同时推进，末端走的是斜线；指端进入
    夹持窗口后立刻闭合，不再等满固定 GRASP 窗口。

    三点让“斜线扑进去”真的夹得住（原版“z 直接指罐心”实测三档带速全
    approach_timeout，最小 3D 余量 21~37 mm，永远进不了 12 mm 窗口）：
    1. 抓取点抬到罐肩（``grasp_z_offset``），指垫掠过罐肩而不是正面顶罐壁；
    2. 高度随横向偏差连续下降（``slope``），偏差越大越保持高位，但不冻结；
    3. 带速前馈把跟踪点前移到拦截位置，消掉横向跟随滞后。
    """

    _first_state = _track_state = "TRACK"

    # 斜向锥：允许高度 = 抓取高度 + slope * 横向偏差（限幅 cone_height_max）。
    # 两件事一起改才能消掉“顶翻”：
    # 1) slope 太小（原 0.15/0.20）时，横向偏差 45 mm 只抬高 7~9 mm，指体碰撞体在
    #    罐肩上缘（末端高出罐心约 44 mm）侧撞罐壁，最深嵌入 4.6~5.0 mm，罐子被顶到
    #    11~14° 后才落进爪间，仿真里就是“被顶了个跟头再被抓住”。
    # 2) slope 直接放大到 1.5 会让远端抬高 200 mm，末端先抬到 1.11 m 再扑下来，
    #    视觉上变成“抬起来悬着”。所以用 cone_height_max 把抬升量限死在 90 mm：
    #    偏差大于 60 mm 时高度已饱和，末端不高于起始高度，只有末段才急降抓取。
    # 实测 3 档带速 18/18 成功，闭合前倾角 2~6°，穿透 ≤1.5 mm（原 12°、-4.9 mm）。
    slope_by_belt_speed = {0.02: 1.5, 0.05: 1.5, 0.10: 1.5}
    slope_default = 1.5
    cone_height_max = 0.09

    # 夹罐肩：闭合点抬到罐心上方 15 mm。
    grasp_z_offset = 0.015

    # 带速前馈：跟踪点沿罐子速度前移 lead 秒，形成拦截点。
    feedforward_lead = 0.06
    velocity_alpha = 0.4

    # OSC 位置环滞后补偿（direct 路线不收敛到固定悬停点，积分必须放闸）。
    pid_gains = {"kp": 40.0, "ki": 50.0, "kd": 0.12, "integral_gate": 0.05}

    @classmethod
    def default_tuning(cls):
        return replace(
            PickPlaceTuning(),
            grasp_contact_steps=6,
            # 本策略用 feedforward_lead 做拦截点前移，基类的 0.20 s 前瞻会二次超前。
            horizontal_lookahead_seconds=0.0,
        )

    def __init__(self, drop_xy, tuning=None, *, control_dt=0.05, orientation_pid=None):
        if tuning is None:
            tuning = self.default_tuning()
        super().__init__(drop_xy, tuning)
        self.pid = CartesianPID(control_dt, **self.pid_gains, orientation_pid=orientation_pid)
        self._slope = self.slope_default
        self._can_prev = None
        self._time_prev = None
        self._can_velocity = np.zeros(2)

    def _update_can_velocity(self, obs):
        if obs.can_pos is None:
            return
        can = np.asarray(obs.can_pos, dtype=float)
        if self._can_prev is not None:
            dt = max(float(obs.time) - float(self._time_prev), 1e-6)
            raw = (can[:2] - self._can_prev) / dt
            self._can_velocity = (
                1.0 - self.velocity_alpha
            ) * self._can_velocity + self.velocity_alpha * raw
        self._can_prev = can[:2].copy()
        self._time_prev = float(obs.time)

    def _tracking_target(self, can):
        """拦截点：罐子当前位置 + 前馈超前量，高度落在罐肩。"""
        can = np.asarray(can, dtype=float)
        aim = can[:2] + self._can_velocity * self.feedforward_lead
        return np.array([aim[0], aim[1], can[2] + self.grasp_z_offset])

    def _apply_lateral_gate(self, target, eef):
        """斜向接近锥：高度随横向偏差连续下降，不做高度冻结。"""
        target = np.asarray(target, dtype=float)
        drift = float(np.linalg.norm(target[:2] - np.asarray(eef, dtype=float)[:2]))
        cone_z = float(target[2]) + min(self._slope * drift, self.cone_height_max)
        return np.array([target[0], target[1], cone_z]), drift > self.tuning.lateral_gate

    def command(self, obs):
        tracking = self.state == self._track_state and obs.can_visible
        if tracking:
            belt = round(float(obs.belt_speed), 3)
            self._slope = self.slope_by_belt_speed.get(belt, self.slope_default)
            self._update_can_velocity(obs)
        command = super().command(obs)
        if not tracking:
            self.pid.reset()
            return command
        return self._limit_grasp_descent(self.pid.pose_target(obs.arm, command))

