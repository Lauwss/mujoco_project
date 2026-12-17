"""Record and export the control steps of a single pick-and-place trial."""

import json
from pathlib import Path

import numpy as np

from scripts.benchmark import OUTCOME_LABELS, evaluate_trial, format_trial_result
from scripts.demo import RESULTS_DIR, make_demo_env


def millimeters(xyz):
    return (np.asarray(xyz, dtype=float) * 1000).round(3).tolist()


class ControlTrace:
    def __init__(self):
        self.steps = []
        self.initial_state = None
        self.grasp_tolerance_mm = None

    def record(self, before, after, policy, command):
        decision = policy.last_decision
        if self.initial_state is None:
            self.initial_state = np.r_[before.arm.joint_pos, before.arm.eef_quat, before.can_pos]
            self.grasp_tolerance_mm = round(policy.tuning.grasp_tolerance * 1000, 3)
        self.steps.append({
            "time": round(before.time, 6),
            "end": round(after.time, 6),
            "state": decision.state,
            "next": decision.next_state,
            "reason": decision.reason,
            "goal": millimeters(decision.goal_xyz),
            "command": millimeters(command.target_xyz),
            "before": millimeters(before.arm.eef_pos),
            "after": millimeters(after.arm.eef_pos),
            "goalRpy": None if decision.goal_rpy is None else np.asarray(decision.goal_rpy).tolist(),
            "commandRpy": None if command.target_rpy is None else np.asarray(command.target_rpy).tolist(),
            "beforeRpy": before.arm.eef_rpy.tolist(),
            "afterRpy": after.arm.eef_rpy.tolist(),
            "beforeQuat": before.arm.eef_quat.tolist(),
            "afterQuat": after.arm.eef_quat.tolist(),
            "object": millimeters(before.can_pos) if before.can_visible else None,
            "visible": bool(before.can_visible),
        })


def run_trace(scene, policies, *, belt_speed=None, seed=0, output=None):
    """Export one recorded episode per strategy from the same initialization."""
    env = make_demo_env(scene, hard_reset=False, belt_speed=belt_speed, multi_arm=False)
    try:
        traces = []
        initial_state = None
        for name, factory in policies:
            np.random.seed(seed)
            env.rng = np.random.default_rng(seed)
            recorder = ControlTrace()
            result = evaluate_trial(env, factory, on_step=recorder.record)
            print(f"{name} 回合结果 {format_trial_result(result)}")
            if initial_state is None:
                initial_state = recorder.initial_state
            elif not np.allclose(initial_state, recorder.initial_state, rtol=0.0, atol=1e-10):
                raise RuntimeError("策略回放的初始状态不一致")
            traces.append({
                "name": name,
                "success": result.outcome == "success",
                "outcome": OUTCOME_LABELS[result.outcome],
                "elapsed": round(result.seconds, 6),
                "graspTolerance": recorder.grasp_tolerance_mm,
                "steps": recorder.steps,
            })
        data = {
            "scene": scene,
            "seed": seed,
            "beltSpeed": getattr(env, "belt_speed", None),
            "hz": 1.0 / env.control_timestep,
            "poseFrame": "world",
            "orientationSite": "grip_site",
            "rpyUnit": "rad",
            "quaternionOrder": "xyzw",
            "runs": traces,
        }
    finally:
        env.close()

    names = "-vs-".join(name for name, _ in policies)
    destination = Path(output) if output else RESULTS_DIR / f"control-steps-{scene}-{names}.html"
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace("__TRACE_DATA__", payload.replace("<", "\\u003c")), encoding="utf-8")
    print(f"控制步回放已保存: {destination.resolve()}")
