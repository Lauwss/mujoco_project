"""Grasp checks and pick-and-place policies for upright and lying cans."""

from dataclasses import dataclass, replace
from typing import Callable, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from policies.pickplace import (
    GraspCheck,
    GraspGripperGeometry,
    PickPlacePolicy,
    PickPlaceTuning,
    _palm_sweep,
)


UPRIGHT_TILT_LIMIT_DEGREES = 20.0
LYING_TILT_LIMIT_DEGREES = 70.0


@dataclass(frozen=True)
class LyingGraspGeometry:
    """Horizontal cylinder dimensions, in metres relative to its centre."""

    radius: float = 0.0252
    half_length: float = 0.0407
    grasp_height: tuple[float, float] = (-0.018, 0.018)
    axis_tolerance: float = 0.0367


def can_tilt_degrees(can_quat) -> float:
    """Angle between the can's local z axis and world vertical, in degrees."""
    rotation = Rotation.from_quat(np.asarray(can_quat, dtype=float))
    return float(np.degrees(np.arccos(np.clip(abs(rotation.as_matrix()[2, 2]), 0.0, 1.0))))


def classify_posture(can_quat, *, upright_limit=UPRIGHT_TILT_LIMIT_DEGREES, lying_limit=LYING_TILT_LIMIT_DEGREES):
    """Return ``upright``, ``lying`` or ``tilted`` for an xyzw can quaternion."""
    tilt = can_tilt_degrees(can_quat)
    if tilt <= upright_limit:
        return "upright"
    if tilt >= lying_limit:
        return "lying"
    return "tilted"


def _lying_palm_clearance(lower, upper, radius, half_length, axis, relative_offset=(0.0, 0.0, 0.0)):
    """Signed clearance between an axis-aligned box and a horizontal cylinder.

    Bounds are relative to the can centre in world axes. The cylinder is
    approximated by a capsule along the can axis, which is conservative.
    """
    offset = np.asarray(relative_offset, dtype=float)
    box_lower = np.asarray(lower, dtype=float) + offset
    box_upper = np.asarray(upper, dtype=float) + offset
    direction = np.asarray(axis, dtype=float)
    direction = direction / np.linalg.norm(direction)
    minimum = np.inf
    for fraction in np.linspace(-1.0, 1.0, 17):
        point = half_length * fraction * direction
        gap = np.maximum(np.maximum(box_lower - point, point - box_upper), 0.0)
        minimum = min(minimum, float(np.linalg.norm(gap)))
    return minimum - radius


def evaluate_lying_grasp_closure(
    object_geometry: LyingGraspGeometry,
    object_center_xyz: Sequence[float],
    object_quat_xyzw: Sequence[float],
    gripper_geometry: GraspGripperGeometry,
    panda_pose: Sequence[float],
    *,
    finger_qpos: Sequence[float],
    relative_stop_delta_xyz: Sequence[float] = (0.0, 0.0, 0.0),
    palm_clearance_at: Callable[[np.ndarray], float] | None = None,
) -> GraspCheck:
    """Check a top-down grasp window for a lying cylinder.

    ``panda_pose`` is world XYZ followed by the grip_site XYZW quaternion and
    ``object_quat_xyzw`` is the can's XYZW quaternion. Lengths are metres.
    """
    obj, gripper = object_geometry, gripper_geometry
    center = np.asarray(object_center_xyz, dtype=float)
    pose = np.asarray(panda_pose, dtype=float)
    fingers = np.asarray(finger_qpos, dtype=float)
    stop_delta = np.asarray(relative_stop_delta_xyz, dtype=float)
    can_quat = np.asarray(object_quat_xyzw, dtype=float)
    if center.shape != (3,) or pose.shape != (7,) or fingers.shape != (2,) or stop_delta.shape != (3,) or can_quat.shape != (4,):
        raise ValueError("lying grasp check requires XYZ, XYZ/XYZW, can XYZW, two finger positions, and XYZ stop displacement")
    if not np.isfinite(np.r_[center, pose, fingers, stop_delta, can_quat]).all():
        raise ValueError("lying grasp check inputs must be finite")
    height_min, height_max = obj.grasp_height
    if not obj.radius > 0.0 or not obj.half_length > obj.radius or not height_min < height_max:
        raise ValueError("lying grasp geometry requires a positive cylinder and a valid height band")

    rotation = Rotation.from_quat(pose[3:]).as_matrix()
    can_rotation = Rotation.from_quat(can_quat).as_matrix()
    axis = can_rotation[:, 2]
    horizontal = np.array([axis[0], axis[1], 0.0])
    horizontal_norm = np.linalg.norm(horizontal)
    if horizontal_norm < 0.5:
        raise ValueError("lying grasp check requires a horizontal can axis")
    axis_horizontal = horizontal / horizontal_norm

    local_center = rotation.T @ (center - pose[:3])
    left = gripper.pad_inner_at_zero - fingers[0]
    right = -gripper.pad_inner_at_zero - fingers[1]
    jaw_center = (left + right) / 2.0
    closing_offset = local_center[0] - jaw_center
    pad_width_offset = local_center[1]
    height = (pose[2] - center[2]) + rotation[2, 0] * jaw_center + rotation[2, 2] * gripper.pad_z

    closing_projection = abs(float(axis_horizontal @ rotation[:, 0]))
    opening_half_extent = (
        obj.radius * np.sqrt(max(0.0, 1.0 - closing_projection ** 2))
        + obj.half_length * closing_projection
    )
    closing_margin = (right - left) / 2.0 - opening_half_extent - gripper.jaw_clearance
    width_margin = obj.axis_tolerance
    height_ratio = abs(2.0 * height - height_min - height_max) / (height_max - height_min)
    closing_ratio = abs(closing_offset) / closing_margin if closing_margin > 0.0 else None
    width_ratio = abs(pad_width_offset) / width_margin if width_margin > 0.0 else None

    palm_min, palm_max = np.asarray(gripper.palm_min), np.asarray(gripper.palm_max)
    palm_center = rotation @ ((palm_min + palm_max) / 2.0)
    palm_half_extent = np.abs(rotation) @ ((palm_max - palm_min) / 2.0)
    grip_from_object = pose[:3] - center
    lower = grip_from_object + palm_center - palm_half_extent
    upper = grip_from_object + palm_center + palm_half_extent
    if palm_clearance_at is None:
        clearance = _lying_palm_clearance(lower, upper, obj.radius, obj.half_length, axis_horizontal)
        predicted, _ = _palm_sweep(
            lambda delta: _lying_palm_clearance(lower, upper, obj.radius, obj.half_length, axis_horizontal, delta),
            clearance, stop_delta, gripper.palm_clearance,
        )
        minimum_grip_z = center[2] + obj.radius + gripper.palm_clearance - (
            palm_center[2] - palm_half_extent[2]
        )
    else:
        clearance = palm_clearance_at(np.zeros(3))
        predicted, _ = _palm_sweep(palm_clearance_at, clearance, stop_delta, gripper.palm_clearance)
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


def _base_rotation(base_rpy):
    return Rotation.from_euler("xyz", base_rpy)


def _horizontal_angle(rotation_matrix):
    return float(np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0]))


def _rotate_towards_yaw(base_rpy, desired_angle):
    """Keep the base tilt and rotate about world z to the desired jaw angle."""
    base_rotation = _base_rotation(base_rpy)
    current = _horizontal_angle(base_rotation.as_matrix())
    delta = np.arctan2(np.sin(desired_angle - current), np.cos(desired_angle - current))
    target = Rotation.from_rotvec([0.0, 0.0, delta]) * base_rotation
    return tuple(float(value) for value in target.as_euler("xyz"))


def lying_grasp_yaw(base_rpy, can_quat):
    """Jaw closing direction perpendicular to the lying can's horizontal axis."""
    rotation = Rotation.from_quat(np.asarray(can_quat, dtype=float)).as_matrix()
    axis = rotation[:, 2]
    horizontal = np.array([axis[0], axis[1]])
    horizontal = horizontal / np.linalg.norm(horizontal)
    perpendicular = np.array([-horizontal[1], horizontal[0]])
    base_x = _base_rotation(base_rpy).as_matrix()[:, 0]
    base_direction = np.array([base_x[0], base_x[1]])
    base_direction = base_direction / np.linalg.norm(base_direction)
    angle_a = float(np.arctan2(perpendicular[1], perpendicular[0]))
    angle_b = float(np.arctan2(-perpendicular[1], -perpendicular[0]))
    base_angle = float(np.arctan2(base_direction[1], base_direction[0]))
    def distance(angle):
        return abs(np.arctan2(np.sin(angle - base_angle), np.cos(angle - base_angle)))
    if abs(distance(angle_a) - distance(angle_b)) < 0.2:
        return angle_a if abs(angle_a) <= abs(angle_b) else angle_b
    return angle_a if distance(angle_a) < distance(angle_b) else angle_b


def default_lying_tuning():
    return replace(PickPlaceTuning(), place_height=0.83, release_height=0.845)


def busy_mixed_upright_tuning():
    return replace(PickPlaceTuning(), move_height=1.16, hover_offset=0.18, hover_timeout=240, approach_timeout=180)


def busy_lying_tuning():
    return replace(
        PickPlaceTuning(), move_height=1.16, hover_offset=0.18,
        hover_timeout=240, approach_timeout=180, place_height=0.88, release_height=0.90,
    )


def busy_mixed_policy(drop_xy):
    return MixedPosturePolicy(
        drop_xy, tuning=busy_mixed_upright_tuning(), lying_tuning=busy_lying_tuning(),
    )


class LyingPickPlacePolicy(PickPlacePolicy):
    """Pick and place a lying can using a top-down grasp across its diameter."""

    def __init__(self, drop_xy, tuning=None, *, lying_geometry=LyingGraspGeometry(), base_rpy=None):
        super().__init__(drop_xy, default_lying_tuning() if tuning is None else tuning)
        self.lying_geometry = lying_geometry
        self.base_rpy = None if base_rpy is None else np.asarray(base_rpy, dtype=float)
        self._grasp_rpy = None

    def _target_rpy(self, obs):
        if self.base_rpy is None:
            self.base_rpy = np.asarray(obs.arm.eef_rpy, dtype=float).copy()
        if self.state in ("LIFT", "MOVE", "PLACE", "RELEASE", "DONE"):
            return tuple(self.base_rpy)
        if obs.can_quat is None:
            return self._grasp_rpy
        if self.state in ("HOVER", "DESCEND", "GRASP") or self._grasp_rpy is None:
            yaw = lying_grasp_yaw(self.base_rpy, obs.can_quat)
            self._grasp_rpy = _rotate_towards_yaw(self.base_rpy, yaw)
        return self._grasp_rpy

    def command(self, obs):
        target_rpy = self._target_rpy(obs)
        if target_rpy is not None:
            self.tuning = replace(self.tuning, target_rpy=target_rpy)
        return super().command(obs)

    def _tracking_target(self, can):
        low, high = self.lying_geometry.grasp_height
        offset = (low + high) / 2.0 + self.tuning.grasp_gripper.pad_z
        return can + [0.0, 0.0, offset]

    def _check_grasp(self, obs):
        relative = obs.arm.eef_pos - obs.can_pos
        previous = self._previous_grasp_sample
        self._previous_grasp_sample = (obs.time, relative)
        delta = np.zeros(3)
        has_motion_sample = previous is not None and obs.time > previous[0]
        if has_motion_sample:
            delta = (relative - previous[1]) * (self.tuning.grasp_stop_seconds / (obs.time - previous[0]))
        result = evaluate_lying_grasp_closure(
            self.lying_geometry, obs.can_pos, obs.can_quat, self.tuning.grasp_gripper,
            np.r_[obs.arm.eef_pos, obs.arm.eef_quat], finger_qpos=obs.arm.gripper_qpos,
            relative_stop_delta_xyz=delta, palm_clearance_at=getattr(obs, "palm_clearance_at", None),
        )
        return result if has_motion_sample else replace(result, should_close=False)

    def _limit_grasp_descent(self, command):
        obs = self._grasp_observation
        floor = self._grip_z_floor
        if obs is not None and command.gripper < 0.0:
            low, high = self.lying_geometry.grasp_height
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
        clipped_delta = delta * safe_fraction
        adjusted_delta = np.array([*delta[:2], clipped_delta[2]])
        _, adjusted_fraction = _palm_sweep(obs.palm_clearance_at, clearance, adjusted_delta, margin)
        if adjusted_fraction == 1.0:
            return replace(command, target_xyz=eef + adjusted_delta)
        return replace(command, target_xyz=eef + clipped_delta)


class MixedPosturePolicy:
    """Select an upright or lying grasp from the observed can orientation."""

    def __init__(self, drop_xy, tuning=PickPlaceTuning(), *, lying_tuning=None, lying_geometry=LyingGraspGeometry()):
        self._upright = PickPlacePolicy(drop_xy, tuning)
        self._lying = LyingPickPlacePolicy(
            drop_xy, default_lying_tuning() if lying_tuning is None else lying_tuning,
            lying_geometry=lying_geometry,
        )
        self._active = None
        self._kind = None
        self._base_rpy = None

    @property
    def state(self):
        return self._active.state if self._active is not None else self._upright.state

    @property
    def approach_timed_out(self):
        return self._active.approach_timed_out if self._active is not None else False

    @property
    def last_decision(self):
        return self._active.last_decision if self._active is not None else None

    def command(self, obs):
        if self._base_rpy is None:
            self._base_rpy = np.asarray(obs.arm.eef_rpy, dtype=float).copy()
            self._lying.base_rpy = self._base_rpy.copy()
        kind = classify_posture(obs.can_quat) if obs.can_quat is not None else "upright"
        if kind == "tilted":
            kind = "upright" if can_tilt_degrees(obs.can_quat) < 45.0 else "lying"
        target = self._upright if kind == "upright" else self._lying
        if target is not self._active:
            self._active = target
            self._kind = kind
        return self._active.command(obs)
