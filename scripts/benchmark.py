"""Evaluate single-can sorting at the three factory belt speeds."""

from collections import Counter
from dataclasses import dataclass
from statistics import fmean

import numpy as np

from simulation.factory import FactoryLinePickPlace
from simulation.factory_config import BENCHMARK_BELT_SPEEDS, FactoryConfig
from simulation.pickplace import PickPlaceSimulation


@dataclass(frozen=True)
class TrialResult:
    outcome: str
    seconds: float


OUTCOME_LABELS = {
    "success": "投放成功",
    "approach_timeout": "接近超时",
    "grasp_timeout": "闭爪超时",
    "conveyor_miss": "罐头掉落或离开传送带",
    "placement_timeout": "松爪后未成功投放",
    "episode_timeout": "回合超时",
    "episode_ended": "仿真提前结束",
}


def evaluate_trial(env, policy_factory, *, max_steps=500, on_step=None):
    """Stop when the first can is placed or its attempt fails."""
    sim = PickPlaceSimulation(env)
    obs = sim.reset()
    start_time = obs.time
    policy = policy_factory(sim.drop_xy)
    gripper = env.robots[0].gripper
    can = env.objects[env.object_id]
    grasp_confirmed = False

    for _ in range(max_steps):
        before = obs
        state = policy.state
        command = policy.command(obs)
        if policy.approach_timed_out:
            return TrialResult("approach_timeout", obs.time - start_time)

        obs, _, done, info = sim.step(command)
        if on_step is not None:
            on_step(before, obs, policy, command)
        elapsed = obs.time - start_time
        if info.get("conveyor_miss"):
            return TrialResult("conveyor_miss", elapsed)
        if state == "GRASP" and policy.state == "LIFT":
            grasp_confirmed = env._check_grasp(gripper, can)
            if not grasp_confirmed:
                return TrialResult("grasp_timeout", elapsed)
        if grasp_confirmed and sim.succeeded():
            return TrialResult("success", elapsed)
        if policy.state == "DONE":
            return TrialResult("placement_timeout", elapsed)
        if done:
            return TrialResult("episode_ended", elapsed)

    return TrialResult("episode_timeout", obs.time - start_time)


def run_benchmark(policy_factory, episodes):
    for speed in BENCHMARK_BELT_SPEEDS:
        env = FactoryLinePickPlace(
            config=FactoryConfig(belt_speed=speed),
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
            ignore_done=True, hard_reset=False,
        )
        try:
            trials = []
            print(f"带速 {speed:.2f} m/s")
            for seed in range(episodes):
                # The environment and robot initialization use separate random generators.
                env.rng = np.random.default_rng(seed)
                np.random.seed(seed)
                result = evaluate_trial(env, policy_factory)
                trials.append(result)
                print(f"  回合 {seed + 1}/{episodes}  {OUTCOME_LABELS[result.outcome]}  {result.seconds:.2f} s")
        finally:
            env.close()

        counts = Counter(trial.outcome for trial in trials)
        total_time = sum(trial.seconds for trial in trials)
        successful_times = [trial.seconds for trial in trials if trial.outcome == "success"]
        mean_success = f"{fmean(successful_times):.2f} s" if successful_times else "—"
        print(f"  成功 {counts['success']}/{episodes} ({counts['success'] / episodes:.1%})")
        print("  " + "，".join(
            f"{label} {counts[outcome]}" for outcome, label in OUTCOME_LABELS.items()
            if outcome != "success"
        ))
        print(f"  总耗时 {total_time:.2f} s，成功回合平均耗时 {mean_success}")
