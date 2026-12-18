"""Evaluate sorting trials and benchmark the single-can factory task."""

from collections import Counter
from dataclasses import dataclass, replace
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
    item_outcomes: tuple[tuple[str, int], ...] = ()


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
    "bin_no_space": "箱内没有安全投放位置",
    "stopped": "演示已停止",
}
GRASP_STATES = {"GRASP", "LIFT", "MOVE", "PLACE", "RELEASE"}


def format_trial_result(result):
    summary = f"{OUTCOME_LABELS[result.outcome]}（{result.seconds:.2f} s）"
    if not result.arm_results:
        return summary
    if any(arm.item_outcomes for arm in result.arm_results):
        arms = []
        for index, arm in enumerate(result.arm_results, start=1):
            counts = dict(arm.item_outcomes)
            successes = counts.pop("success", 0)
            details = "、".join(f"{OUTCOME_LABELS[outcome]} {count} 件" for outcome, count in counts.items())
            label = f"机械臂 {index} 投放 {successes} 件"
            arms.append(f"{label}（{details}）" if details else label)
        return f"整轮{summary}。{'，'.join(arms)}"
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
    if grasp_confirmed and (sim.single_arm or previous_state == "RELEASE" or policy.state == "RELEASE"):
        placed = sim.succeeded() if sim.single_arm else sim.env._arm_success(index)
        if placed:
            return "success", grasp_confirmed
    if policy.state == "DONE":
        return "placement_timeout", grasp_confirmed
    if done:
        return "episode_ended", grasp_confirmed
    return None, grasp_confirmed


def evaluate_trial(env, policy_factory, *, max_steps=500, on_step=None, cycles=1, should_continue=None):
    """Record per-item outcomes, optionally keeping the pipeline running across items."""
    if cycles is not None and cycles < 1:
        raise ValueError("cycles must be positive or None for continuous pipeline operation")
    sim = PickPlaceSimulation(env)
    sim.reset()
    start_time = sim.observation.time
    if sim.single_arm and cycles != 1:
        raise ValueError("continuous operation requires pipeline")
    arm_count = len(sim.arms)
    drop_xys = sim.drop_xys if sim.single_arm else [env.sample_drop_xy(index) for index in range(arm_count)]
    policies = [policy_factory(drop_xy) for drop_xy in drop_xys]
    outcomes = [Counter() for _ in policies]
    completed = [0] * arm_count
    work_seconds = [0.0] * arm_count
    transport_seconds = [0.0] * arm_count
    queued_at = [0.0] * arm_count
    fed_at = [None] * arm_count
    grasp_confirmed = [False] * arm_count
    pickup_ranges = None if sim.single_arm else env.pickup_ranges
    deadlines = None if pickup_ranges is None else env.conveyor.transport_deadlines(
        [start for start, _ in pickup_ranges], env.control_timestep, max_steps,
    )
    first_steps = [0 if sim.single_arm else None] * len(policies)
    first_times = [0.0 if sim.single_arm else None] * len(policies)
    standby_positions = [obs.arm.eef_pos.copy() for obs in sim.observations]
    standby_orientations = [obs.arm.eef_rpy for obs in sim.observations] if not sim.single_arm else None
    pickup_orientations = [None] * arm_count
    cleared_belt = [False] * arm_count
    step = 0
    elapsed = 0.0
    stopped = False

    def pending(index):
        return cycles is None or completed[index] < cycles

    def finish(index, outcome):
        outcomes[index][outcome] += 1
        completed[index] += 1
        if sim.single_arm:
            work_seconds[index] = elapsed
            return
        start = first_times[index]
        start = elapsed if start is None else start
        work_seconds[index] += elapsed - start
        transport_seconds[index] += start - queued_at[index]
        env.complete_item(index, placed=outcome == "success", refeed=pending(index))
        first_steps[index] = first_times[index] = None
        grasp_confirmed[index] = False
        queued_at[index] = elapsed
        fed_at[index] = None
        cleared_belt[index] = False

    while any(pending(index) for index in range(arm_count)):
        if should_continue is not None and not should_continue():
            stopped = True
            break
        before = sim.observations
        previous_states = [policy.state for policy in policies]
        on_belt = None if sim.single_arm else env.conveyor.on_belt_flags()
        visible = None if sim.single_arm else env.conveyor.visible_flags()
        commands = []
        grasping = [False] * arm_count
        for index, (policy, observation) in enumerate(zip(policies, before)):
            finished = False
            if pending(index) and first_steps[index] is None:
                start, end = pickup_ranges[index]
                if visible[index] and fed_at[index] is None:
                    fed_at[index] = elapsed
                if observation.can_visible and on_belt[index] and start <= observation.can_pos[0] <= end:
                    first_steps[index] = step
                    first_times[index] = elapsed
                    if pickup_orientations[index] is None:
                        pickup_orientations[index] = observation.arm.eef_rpy
                    if completed[index]:
                        drop_xy = env.sample_drop_xy(index)
                        if drop_xy is None:
                            finish(index, "bin_no_space")
                            finished = True
                        else:
                            policy = policies[index] = policy_factory(drop_xy)
                            previous_states[index] = policy.state
                elif (
                    elapsed - fed_at[index] >= deadlines[index] if fed_at[index] is not None
                    else elapsed - queued_at[index] >= max(deadlines)
                ):
                    finish(index, "transport_timeout")
                    finished = True
            if pending(index) and not finished:
                first_step = first_steps[index]
                if first_step is not None:
                    if step - first_step >= max_steps:
                        finish(index, "episode_timeout")
                    else:
                        command = policy.command(observation)
                        if not policy.approach_timed_out:
                            if (
                                not sim.single_arm and completed[index] and command.target_rpy is None
                                and previous_states[index] in ("HOVER", "DESCEND", "TRACK", "GRASP")
                            ):
                                command = replace(command, target_rpy=pickup_orientations[index])
                            commands.append(command)
                            grasping[index] = previous_states[index] == "RELEASE" or (
                                command.gripper > 0.0
                                and (previous_states[index] in GRASP_STATES or policy.state == "GRASP")
                            )
                            continue
                        finish(index, "approach_timeout")
            target = observation.arm.eef_pos
            target_rpy = None
            if not sim.single_arm and completed[index]:
                # Clear the belt before restoring the pickup posture for the next item.
                cleared_belt[index] |= target[2] >= env.standby_height - 0.02
                if cleared_belt[index]:
                    target = standby_positions[index]
                    target_rpy = standby_orientations[index]
                else:
                    target = [*target[:2], env.standby_height]
            commands.append(ArmCommand(target, gripper=-1.0, target_rpy=target_rpy))

        if not any(pending(index) for index in range(arm_count)):
            break

        action = commands[0] if sim.single_arm else tuple(commands)
        after, _, done, info = sim.step(action, grasping=grasping)
        step += 1
        if on_step is not None:
            if sim.single_arm:
                on_step(before[0], after, policies[0], action)
            else:
                on_step(before, after, tuple(policies), action)
        elapsed = sim.observation.time - start_time
        if sim.single_arm:
            missed = (0,) if info.get("conveyor_miss") else ()
        else:
            missed = info.get("conveyor_miss_indices", ())
        collided = info["unexpected_collision_indices"]
        for index, policy in enumerate(policies):
            if not pending(index):
                continue
            if first_steps[index] is None:
                if index in missed:
                    finish(index, "conveyor_miss")
                elif done:
                    finish(index, "episode_ended")
                continue
            if index in collided:
                finish(index, "unexpected_collision")
                continue
            outcome, grasp_confirmed[index] = _arm_outcome_after_step(
                sim, index, policy, previous_states[index], grasp_confirmed[index], index in missed, done,
            )
            if outcome is not None:
                finish(index, outcome)

    if sim.single_arm:
        return TrialResult(next(iter(outcomes[0]), "stopped"), elapsed)
    results = []
    for index, counts in enumerate(outcomes):
        count = completed[index]
        outcome = next((reason for reason in counts if reason != "success"), "success") if count else "stopped"
        results.append(TrialResult(
            outcome, work_seconds[index] / max(1, count),
            transport_seconds=transport_seconds[index] / max(1, count),
            item_outcomes=tuple(counts.items()) if cycles != 1 else (),
        ))
    outcome = "stopped" if stopped else "success" if all(result.outcome == "success" for result in results) else "arm_failure"
    return TrialResult(outcome, elapsed, tuple(results))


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
