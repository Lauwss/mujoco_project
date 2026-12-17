"""Evaluate sorting trials and benchmark the single-can factory task."""

from collections import Counter
from dataclasses import dataclass
from statistics import fmean

import numpy as np

from controllers.panda import ArmCommand
from simulation.factory import FactoryLinePickPlace
from simulation.factory_config import BENCHMARK_BELT_SPEEDS, FactoryConfig
from simulation.pickplace import PickPlaceSimulation


@dataclass(frozen=True)
class TrialResult:
    outcome: str
    seconds: float
    arm_results: tuple["TrialResult", ...] = ()
    transport_seconds: float | None = None


OUTCOME_LABELS = {
    "success": "投放成功",
    "arm_failure": "投放失败",
    "unexpected_collision": "非抓取碰撞",
    "approach_timeout": "接近超时",
    "grasp_timeout": "闭爪超时",
    "transport_timeout": "输送超时",
    "conveyor_miss": "罐头掉落或离开传送带",
    "placement_timeout": "松爪后未成功投放",
    "episode_timeout": "回合超时",
    "episode_ended": "仿真提前结束",
}
GRASP_STATES = {"GRASP", "LIFT", "MOVE", "PLACE", "RELEASE"}


def format_trial_result(result):
    summary = f"{OUTCOME_LABELS[result.outcome]}（{result.seconds:.2f} s）"
    if not result.arm_results:
        return summary
    arms = "，".join(
        f"机械臂 {index} {OUTCOME_LABELS[arm.outcome]}"
        f"（等料 {arm.transport_seconds:.2f} s，作业 {arm.seconds:.2f} s）"
        for index, arm in enumerate(result.arm_results, start=1)
    )
    return f"整轮{summary}。{arms}"


def _arm_outcome_after_step(sim, index, policy, previous_state, grasp_confirmed, missed, done):
    if missed:
        return "conveyor_miss", grasp_confirmed
    if previous_state == "GRASP" and policy.state == "LIFT":
        _, grasp_confirmed = sim.gripper_contacts(index)
        if not grasp_confirmed:
            return "grasp_timeout", grasp_confirmed
    if grasp_confirmed:
        placed = sim.succeeded() if sim.single_arm else sim.env._arm_success(index)
        if placed:
            return "success", grasp_confirmed
    if policy.state == "DONE":
        return "placement_timeout", grasp_confirmed
    if done:
        return "episode_ended", grasp_confirmed
    return None, grasp_confirmed


def evaluate_trial(env, policy_factory, *, max_steps=500, on_step=None):
    """Record each arm's first outcome and time its work from pickup-zone entry."""
    sim = PickPlaceSimulation(env)
    sim.reset()
    start_time = sim.observation.time
    policies = tuple(policy_factory(drop_xy) for drop_xy in sim.drop_xys)
    arm_results = [None] * len(policies)
    grasp_confirmed = [False] * len(policies)
    pickup_ranges = None if sim.single_arm else env.pickup_ranges
    deadlines = None if pickup_ranges is None else env.conveyor.transport_deadlines(
        [start for start, _ in pickup_ranges], env.control_timestep, max_steps,
    )
    first_steps = [0 if sim.single_arm else None] * len(policies)
    first_times = [0.0 if sim.single_arm else None] * len(policies)
    standby_positions = [obs.arm.eef_pos.copy() for obs in sim.observations]
    step = 0
    elapsed = 0.0

    def finish(index, outcome):
        if sim.single_arm:
            arm_results[index] = TrialResult(outcome, elapsed)
            return
        start = first_times[index]
        transport = elapsed if start is None else start
        arm_results[index] = TrialResult(outcome, elapsed - transport, transport_seconds=transport)

    while True:
        before = sim.observations
        previous_states = tuple(policy.state for policy in policies)
        on_belt = None if sim.single_arm else env.conveyor.on_belt_flags()
        commands = []
        grasping = [False] * len(policies)
        for index, (policy, observation) in enumerate(zip(policies, before)):
            if arm_results[index] is None and first_steps[index] is None:
                start, end = pickup_ranges[index]
                if observation.can_visible and on_belt[index] and start <= observation.can_pos[0] <= end:
                    first_steps[index] = step
                    first_times[index] = elapsed
                elif elapsed >= deadlines[index]:
                    finish(index, "transport_timeout")
            if arm_results[index] is None:
                first_step = first_steps[index]
                if first_step is not None:
                    if step - first_step >= max_steps:
                        finish(index, "episode_timeout")
                    else:
                        command = policy.command(observation)
                        if not policy.approach_timed_out:
                            commands.append(command)
                            grasping[index] = previous_states[index] == "RELEASE" or (
                                command.gripper > 0.0
                                and (previous_states[index] in GRASP_STATES or policy.state == "GRASP")
                            )
                            continue
                        finish(index, "approach_timeout")
            target = observation.arm.eef_pos
            if not sim.single_arm and first_steps[index] is not None:
                # Clear the belt before returning to the side after a trial.
                if target[2] < env.standby_height - 0.02:
                    target = [*target[:2], env.standby_height]
                else:
                    target = [*standby_positions[index][:2], env.standby_height]
            commands.append(ArmCommand(target, gripper=-1.0))

        if all(result is not None for result in arm_results):
            break

        action = commands[0] if sim.single_arm else tuple(commands)
        after, _, done, info = sim.step(action, grasping=grasping)
        step += 1
        if on_step is not None:
            if sim.single_arm:
                on_step(before[0], after, policies[0], action)
            else:
                on_step(before, after, policies, action)
        elapsed = sim.observation.time - start_time
        if sim.single_arm:
            missed = (0,) if info.get("conveyor_miss") else ()
        else:
            missed = info.get("conveyor_miss_indices", ())
        collided = info["unexpected_collision_indices"]
        for index, policy in enumerate(policies):
            if arm_results[index] is not None:
                continue
            if index in collided:
                finish(index, "unexpected_collision")
                continue
            if first_steps[index] is None:
                if index in missed:
                    finish(index, "conveyor_miss")
                elif done:
                    finish(index, "episode_ended")
                continue
            outcome, grasp_confirmed[index] = _arm_outcome_after_step(
                sim, index, policy, previous_states[index], grasp_confirmed[index], index in missed, done,
            )
            if outcome is not None:
                finish(index, outcome)

        if all(result is not None for result in arm_results):
            break

    if sim.single_arm:
        return arm_results[0]
    results = tuple(arm_results)
    outcome = "success" if all(result.outcome == "success" for result in results) else "arm_failure"
    return TrialResult(outcome, elapsed, results)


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
            if outcome not in {"success", "arm_failure", "transport_timeout"}
        ))
        print(f"  总耗时 {total_time:.2f} s，成功回合平均耗时 {mean_success}")
