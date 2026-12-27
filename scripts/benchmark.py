"""Shared sorting trial evaluation and continuous pipeline benchmarks."""

from collections import Counter
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
from types import MappingProxyType

import numpy as np

from controllers.panda import ArmCommand
from policies.pickplace import select_target
from policies.posture_pickplace import can_tilt_degrees
from simulation.factory import FactoryLinePickPlace, MultiArmFactoryPickPlace
from simulation.factory_config import BENCHMARK_BELT_SPEEDS, FactoryConfig
from simulation.pickplace import PickPlaceSimulation


@dataclass(frozen=True)
class TrialResult:
    outcome: str
    seconds: float
    arm_results: tuple["TrialResult", ...] = ()
    transport_seconds: float | None = None
    item_outcomes: tuple[tuple[str, int], ...] = ()
    posture_outcomes: tuple[tuple[str, str], ...] = ()
    posture_tilts: tuple[float, ...] = ()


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
        text = f"整轮{summary}。{'，'.join(arms)}"
        if any(arm.posture_outcomes for arm in result.arm_results):
            posture_counts = Counter()
            posture_success = Counter()
            tilts = []
            for arm in result.arm_results:
                for posture, outcome in arm.posture_outcomes:
                    posture_counts[posture] += 1
                    if outcome == "success":
                        posture_success[posture] += 1
                tilts.extend(arm.posture_tilts)
            posture_text = "，".join(
                f"{POSTURE_LABELS.get(posture, posture)} 成功 {posture_success[posture]}/{count}"
                for posture, count in posture_counts.items()
            )
            if tilts:
                posture_text += f"；倾角 {min(tilts):.1f}°–{max(tilts):.1f}°"
            text += f"。姿态：{posture_text}"
        return text
    arms = "，".join(
        f"机械臂 {index} {OUTCOME_LABELS[arm.outcome]}"
        f"（等料 {arm.transport_seconds:.2f} s，作业 {arm.seconds:.2f} s）"
        for index, arm in enumerate(result.arm_results, start=1)
    )
    return f"整轮{summary}。{arms}"


def _arm_outcome_after_step(sim, index, policy, previous_state, grasp_confirmed, missed, done, *, item_id=None, can_index=None):
    if missed:
        return "conveyor_miss", grasp_confirmed
    if previous_state == "GRASP" and policy.state == "LIFT":
        _, grasp_confirmed = sim.gripper_contacts(index, can_index)
        if not grasp_confirmed:
            return "grasp_timeout", grasp_confirmed
    if grasp_confirmed and (sim.single_arm or previous_state == "RELEASE" or policy.state == "RELEASE"):
        if item_id is not None:
            actual_bin = sim.env.landed_bin(item_id)
            if actual_bin is not None:
                return ("success" if actual_bin == index else "wrong_bin"), grasp_confirmed
        else:
            placed = sim.succeeded() if sim.single_arm else sim.env._arm_success(index, can_index=can_index)
            if placed:
                return "success", grasp_confirmed
    if policy.state == "DONE":
        return "placement_timeout", grasp_confirmed
    if done:
        return "episode_ended", grasp_confirmed
    return None, grasp_confirmed


def evaluate_stream(env, policy_factory, *, config, max_steps=500, on_step=None, should_continue=None):
    """Evaluate independently scheduled items, then drain outstanding work by ID."""
    if config.speed_profile is None or len(env.robots) != 3 or max_steps < 1:
        raise ValueError("stream evaluation requires a pipeline profile, three arms and positive max_steps")
    sim = PickPlaceSimulation(env)
    home = [obs.arm for obs in sim.reset()]
    feed_steps = round((config.warmup + config.duration) * config.control_freq)
    end_step = feed_steps + round(config.drain * config.control_freq)
    targets = [None] * 3
    policies = [None] * 3
    started = [None] * 3
    confirmed = [False] * 3
    retracting = [False] * 3
    pending = {}
    arrived = set()
    seen = set()
    events, steps = [], []
    now = 0.0

    def finish(item_id, outcome):
        release = pending.pop(item_id)
        arm = release["arm"]
        event = dict(event="finished", time=now, item_id=item_id, arm=arm, slot=release["slot"], outcome=outcome)
        if outcome in ("success", "wrong_bin"):
            event["actual_bin"] = env.landed_bin(item_id)
        env.complete_item(arm, placed=outcome == "success", item_id=item_id, refeed=False)
        events.append(event)
        arrived.discard(item_id)
        seen.discard(item_id)
        # An unclaimed item can pass this station while the arm holds another one.
        if targets[arm] == item_id:
            targets[arm] = policies[arm] = started[arm] = None
            confirmed[arm] = False
            retracting[arm] = True

    for step in range(end_step):
        if should_continue is not None and not should_continue():
            return dict(valid=False, events=events, steps=steps, error="stopped")
        event_start = len(events)
        candidates = sim.candidates()
        for candidate in candidates:
            start, end = env.pickup_ranges[candidate["arm"]]
            if candidate["on_belt"] and start <= candidate["position"][0] <= end:
                seen.add(candidate["item_id"])
        for arm, obs in enumerate(sim.observations):
            if retracting[arm] and obs.arm.eef_pos[2] >= env.standby_height - 0.02:
                retracting[arm] = False
            if targets[arm] is not None or retracting[arm]:
                continue
            item = select_target(arm, candidates, env.pickup_ranges[arm])
            if item is None:
                continue
            rng = np.random.default_rng([config.seed, item, 3])
            drop_xy = env.sample_drop_xy(arm, rng=rng)
            if drop_xy is None:
                finish(item, "bin_no_space")
                continue
            targets[arm] = item
            started[arm] = step
            policies[arm] = policy_factory(drop_xy)
            events.append(dict(event="locked", time=now, item_id=item, arm=arm, slot=pending[item]["slot"]))

        before = sim.bind_targets(targets)
        previous = [policy.state if policy is not None else None for policy in policies]
        commands = []
        for arm, obs in enumerate(before):
            policy = policies[arm]
            if policy is not None:
                command = policy.command(obs)
                if not policy.approach_timed_out:
                    if command.target_rpy is None and previous[arm] in ("HOVER", "DESCEND", "TRACK", "GRASP"):
                        command = replace(command, target_rpy=home[arm].eef_rpy)
                    commands.append(command)
                    continue
            if retracting[arm] or policy is not None:
                commands.append(ArmCommand([*obs.arm.eef_pos[:2], env.standby_height], gripper=-1.0))
            else:
                commands.append(ArmCommand(home[arm].eef_pos, gripper=-1.0, target_rpy=home[arm].eef_rpy))

        try:
            _, _, done, info = sim.step(commands)
        except Exception as exc:
            return dict(valid=False, events=events, steps=steps, error=f"{type(exc).__name__}: {exc}")
        now = (step + 1) / config.control_freq
        steps.append(dict(time=now, busy=[item is not None for item in targets],
                          target_speed=info["target_speed"], belt_speed=info["belt_speed"]))
        events.extend(info["item_events"])
        if done:
            return dict(valid=False, events=events, steps=steps, error="episode_ended")

        passed, exited = set(), set()
        for event in info["item_events"]:
            item = event["item_id"]
            if event["event"] == "released":
                pending[item] = event
            elif item in pending:
                if event["event"] == "arrival":
                    arrived.add(item)
                elif event["event"] == "passed":
                    passed.add(item)
                elif event["event"] == "exit":
                    exited.add(item)

        # Decide all arms before retiring any body: retirement can refresh MuJoCo contacts.
        outcomes = {}
        for arm, item in enumerate(targets):
            if arm in info["unexpected_collision_indices"]:
                if item is None:
                    events.append(dict(event="idle_collision", time=now, arm=arm, item_id=None, slot=None))
                else:
                    outcomes[item] = "unexpected_collision"
            elif item is not None:
                policy = policies[arm]
                outcome, confirmed[arm] = _arm_outcome_after_step(
                    sim, arm, policy, previous[arm], confirmed[arm], item in exited, done, item_id=item,
                )
                if outcome is not None:
                    outcomes[item] = outcome
                elif policy.approach_timed_out:
                    outcomes[item] = "approach_timeout"
                elif step + 1 - started[arm] >= max_steps:
                    outcomes[item] = "episode_timeout"
        for item, release in pending.items():
            if item in targets:
                continue
            if item in exited:
                outcomes[item] = "conveyor_miss"
            elif item in passed:
                outcomes[item] = "missed_busy" if item in seen else "missed_no_frame"
            elif item not in arrived and now - release["time"] >= config.transport_timeout - 1e-9:
                outcomes[item] = "transport_timeout"
        for item, outcome in outcomes.items():
            finish(item, outcome)
        if step + 1 == end_step:
            for item in tuple(pending):
                finish(item, "drain_timeout")
        if on_step is not None:
            on_step(steps[-1], events[event_start:])
        if step + 1 >= feed_steps and not pending:
            break
    return dict(valid=True, events=events, steps=steps)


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
    posture_outcomes = [[] for _ in policies]
    posture_tilts = [[] for _ in policies]
    item_postures = [None] * arm_count
    item_tilts = [None] * arm_count
    item_can_indices = [None] * arm_count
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
        can_index = item_can_indices[index]
        if can_index is None:
            can_index = active_cans[index] if active_cans[index] is not None else index
        posture = None
        tilt = item_tilts[index]
        if getattr(env, "posture_mode", None) == "mixed":
            posture = item_postures[index] or env.conveyor.posture(can_index)
        start = first_times[index]
        start = elapsed if start is None else start
        work_seconds[index] += elapsed - start
        transport_seconds[index] += start - queued_at[index]
        env.complete_item(index, placed=outcome == "success", refeed=pending(index), can_index=can_index)
        if posture is not None:
            posture_outcomes[index].append((posture, outcome))
            if tilt is not None:
                posture_tilts[index].append(tilt)
        item_postures[index] = item_tilts[index] = None
        item_can_indices[index] = None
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
        active_cans = None if sim.single_arm else [sim.active_can_index(index) for index in range(arm_count)]
        on_belt_flags = None if sim.single_arm else env.conveyor.on_belt_flags()
        commands = []
        grasping = [False] * arm_count
        for index, (policy, observation) in enumerate(zip(policies, before)):
            finished = False
            if pending(index) and first_steps[index] is None:
                start, end = pickup_ranges[index]
                active_can = active_cans[index] if active_cans is not None else None
                active_on_belt = active_can is not None and on_belt_flags[active_can]
                if observation.can_visible and fed_at[index] is None:
                    fed_at[index] = elapsed
                if observation.can_visible and active_on_belt and start <= observation.can_pos[0] <= end:
                    first_steps[index] = step
                    first_times[index] = elapsed
                    item_can_indices[index] = active_can
                    if getattr(env, "posture_mode", None) == "mixed":
                        item_postures[index] = env.conveyor.posture(active_can)
                        item_tilts[index] = can_tilt_degrees(observation.can_quat)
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
                if getattr(env, "posture_mode", None) == "mixed":
                    # Return to the standby point first without rotating at the
                    # bin, then restore the pickup orientation there.
                    standby_target = standby_positions[index]
                    cleared_belt[index] |= float(np.linalg.norm(target - standby_target)) < 0.05
                    target = standby_target
                    if cleared_belt[index]:
                        target_rpy = standby_orientations[index]
                else:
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
            if active_cans is None:
                can_index = index
            else:
                can_index = item_can_indices[index] if item_can_indices[index] is not None else active_cans[index]
            item_missed = can_index in missed if can_index is not None else False
            if first_steps[index] is None:
                if item_missed:
                    finish(index, "conveyor_miss")
                elif done:
                    finish(index, "episode_ended")
                continue
            if index in collided:
                finish(index, "unexpected_collision")
                continue
            outcome, grasp_confirmed[index] = _arm_outcome_after_step(
                sim, index, policy, previous_states[index], grasp_confirmed[index], item_missed, done,
                can_index=can_index,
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
            posture_outcomes=tuple(posture_outcomes[index]),
            posture_tilts=tuple(posture_tilts[index]),
        ))
    outcome = "stopped" if stopped else "success" if all(result.outcome == "success" for result in results) else "arm_failure"
    return TrialResult(outcome, elapsed, tuple(results))


def build_plan(config, seed):
    """Create an immutable, policy-independent timeline of requests and speed changes."""
    if config.speed_profile is None or type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("a pipeline profile and unsigned 32-bit seed are required")
    speeds = np.random.default_rng([seed, 0])
    colours = np.random.default_rng([seed, 1])
    segments = []
    if config.speed_profile == "V7":
        start = 0.0
        while start < config.warmup + config.duration + config.drain:
            segments.append((start, speeds.uniform(0.2, 0.6)))
            start += speeds.uniform(1.0, 4.0)

    requests = []
    for warmup, offset, length in ((True, 0.0, config.warmup), (False, config.warmup, config.duration)):
        slope = 0.0 if warmup or config.load_end is None else (config.load_end - config.load) / length
        for k in range(1, config.planned_count(length, warmup=warmup) + 1):
            # Invert the integrated linear rate without subtracting near-equal roots.
            area = 60 * k / config.max_rate
            root = math.sqrt(max(0.0, config.load**2 + 2 * slope * area))
            elapsed = min(length, 2 * area / (config.load + root))
            time = offset + elapsed
            if len(requests) % 3 == 0:
                order = colours.permutation(3)
            requests.append(MappingProxyType({
                "item_id": len(requests) + 1, "arm": int(order[len(requests) % 3]),
                "time": time, "step": math.ceil(time * config.control_freq - 1e-9),
            }))
    return MappingProxyType({"seed": seed, "segments": tuple(segments), "requests": tuple(requests)})


def summarize_stream(records, config):
    """Score release cohorts separately from completions in the simulation window."""
    errors = [] if records["valid"] else [records.get("error", "simulation interrupted")]
    start = config.warmup
    stop = round(start + config.duration, 10)
    attempts, releases, finishes = {}, {}, {}
    arrivals = []
    for event in records["events"]:
        kind = event["event"]
        if kind == "arrival":
            arrivals.append(event)
        if kind not in ("released", "blocked", "pool_full", "finished"):
            continue
        item = event["item_id"]
        table = finishes if kind == "finished" else attempts
        if item in table:
            errors.append(f"duplicate {kind} for item {item}")
        table[item] = event
        if kind == "released":
            releases[item] = event
    if releases.keys() != finishes.keys():
        errors.append("released and finished item IDs differ")
    for item in releases.keys() & finishes.keys():
        release, finish = releases[item], finishes[item]
        if release["arm"] != finish["arm"] or release["slot"] != finish["slot"] or finish["time"] < release["time"]:
            errors.append(f"invalid terminal event for item {item}")

    counts = Counter(e["event"] for e in attempts.values() if start < e["time"] <= stop)
    planned = config.planned_count(config.duration)
    expected_total = planned + config.planned_count(start, warmup=True)
    if sum(counts.values()) != planned or attempts.keys() != set(range(1, expected_total + 1)):
        errors.append("feed attempts do not match the plan")
    cohort = [i for i, e in releases.items() if start < e["time"] <= stop and i in finishes]
    outcomes = Counter(finishes[i]["outcome"] for i in cohort)
    if len(cohort) != counts["released"]:
        errors.append("incomplete release cohort")
    # Project the cylinder's local Z onto world Z using the recorded WXYZ pose.
    # Keep overturned items in the denominator even when no attempt was made.
    arrival_poses = {e["item_id"]: e["qpos"] for e in arrivals if "qpos" in e}
    by_pose = {}
    for item in cohort:
        pose = arrival_poses.get(item)
        category = "no_arrival"
        if pose is not None:
            vertical = 1 - 2 * (pose[4] ** 2 + pose[5] ** 2)
            if abs(vertical) < math.sqrt(0.5):
                category = "sideways"
            else:
                category = "upright" if vertical > 0 else "inverted"
        by_pose.setdefault(category, Counter())[finishes[item]["outcome"]] += 1
    latency = [finishes[i]["time"] - releases[i]["time"] for i in cohort if finishes[i]["outcome"] == "success"]
    completed = sum(e["outcome"] == "success" and start < e["time"] <= stop for e in finishes.values())
    steps = [s for s in records["steps"] if start < s["time"] <= stop]
    if len(steps) != round(config.duration * config.control_freq):
        errors.append("incomplete measurement window")

    # Ten equal time bins for ramp diagnostics. Attribute missed arrivals to their
    # station arrival times, including those whose outcomes occur during drain.
    bins = []
    for index in range(10):
        left = round(start + index * config.duration / 10, 10)
        right = round(start + (index + 1) * config.duration / 10, 10)
        samples = [s for s in steps if left < s["time"] <= right]
        if not samples:
            continue
        stations = []
        for arm in range(3):
            ids = [e["item_id"] for e in arrivals if e["arm"] == arm and left < e["time"] <= right]
            missed = sum(finishes.get(i, {}).get("outcome") in ("missed_busy", "missed_no_frame") for i in ids)
            stations.append({
                "arm": arm, "arrivals": len(ids), "missed": missed,
                "miss_rate": missed / len(ids) if ids else None,
                "busy_fraction": fmean(s["busy"][arm] for s in samples),
            })
        bins.append({"start": left, "end": right, "stations": stations})
    return {
        "config": asdict(config), "valid": not errors, "errors": errors,
        "planned": planned, "released": counts["released"], "blocked": counts["blocked"],
        "pool_full": counts["pool_full"], "feed_per_min": 60 * counts["released"] / config.duration,
        "outcomes": dict(outcomes), "sort_rate": outcomes["success"] / len(cohort) if cohort else None,
        "by_arrival_pose": by_pose,
        "blocked_rate": counts["blocked"] / planned if planned else None,
        "pool_full_rate": counts["pool_full"] / planned if planned else None,
        "completed": completed, "throughput_per_min": 60 * completed / config.duration,
        "latency_median_s": float(np.median(latency)) if latency else None,
        "latency_p95_s": float(np.percentile(latency, 95)) if latency else None,
        "by_arm": [dict(Counter(finishes[i]["outcome"] for i in cohort if releases[i]["arm"] == arm))
                   for arm in range(3)],
        "mean_belt_speed": fmean(s["belt_speed"] for s in steps) if steps else None,
        "mean_target_speed": fmean(s["target_speed"] for s in steps) if steps else None,
        "arrival_bins": bins,
    }


def write_stream_results(path, plan, records, summary):
    """Create a unique local run directory. Never overwrite a previous run."""
    root = (Path(__file__).resolve().parents[1] / "results").resolve()
    destination = Path(path).resolve()
    if root not in destination.parents:
        raise ValueError("benchmark artifacts must stay under results/")
    destination.mkdir(parents=True, exist_ok=False)
    serial_plan = dict(plan, requests=[dict(request) for request in plan["requests"]])
    for name, data in (("plan", serial_plan), ("records", records), ("summary", summary)):
        with (destination / f"{name}.json").open("x", encoding="utf-8") as output:
            json.dump(data, output, ensure_ascii=False, allow_nan=False, indent=2 if name == "summary" else None)
    return destination


def run_benchmark(policy_factory, episodes, *, config=None):
    if config is not None and config.speed_profile is not None:
        if episodes < 1 or config.seed + episodes > 2**32:
            raise ValueError("invalid seed range")
        root = Path(__file__).resolve().parents[1]
        try:
            revision = subprocess.run(
                ["git", "describe", "--always", "--dirty", "--abbrev=40"],
                cwd=root, capture_output=True, text=True, check=False,
            ).stdout.strip()
        except FileNotFoundError:
            revision = "unknown"
        for seed in range(config.seed, config.seed + episodes):
            trial = replace(config, seed=seed)
            plan = build_plan(trial, seed)
            policy_name = policy_factory.__name__
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            path = root / "results" / f"pipeline-{trial.speed_profile}-{policy_name}-{seed}-{stamp}"
            print(f"{trial.speed_profile} {trial.disturbance}  seed={seed}  "
                  f"计划 {len(plan['requests'])} 件（含预热）", flush=True)
            np.random.seed(seed)
            env = MultiArmFactoryPickPlace(
                config=trial, plan=plan, has_renderer=False, has_offscreen_renderer=False,
                use_camera_obs=False, ignore_done=True, hard_reset=False,
            )
            try:
                env.rng = np.random.default_rng(seed)
                records = evaluate_stream(env, policy_factory, config=trial)
            finally:
                env.close()
            summary = summarize_stream(records, trial)
            summary.update(policy=policy_name, revision=revision or "unknown", protocol="pipeline-v1")
            destination = write_stream_results(path, plan, records, summary)
            print(f"结果已保存 {destination}")
            if not summary["valid"]:
                raise RuntimeError(f"本轮无效：{summary['errors']}")
            rate = summary["sort_rate"]
            label = "N/A" if rate is None else f"{rate:.1%}"
            print(f"计量期计划 {summary['planned']} 件，实放 {summary['released']} 件，"
                  f"入口阻塞 {summary['blocked']}，池满 {summary['pool_full']}，"
                  f"正确率 {label}，吞吐量 {summary['throughput_per_min']:.2f} 件/min")
            print("逐件结果", summary["outcomes"])
        return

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


POSTURE_LABELS = {
    "upright": "正立",
    "lying": "横放",
    "tilted": "倾斜",
    "unsettled": "未稳定",
}


def run_mixed_benchmark(policy_factory, episodes):
    """Evaluate the mixed-posture three-arm pipeline at all benchmark belt speeds."""
    for speed in BENCHMARK_BELT_SPEEDS:
        env = MultiArmFactoryPickPlace(
            config=FactoryConfig(belt_speed=speed),
            posture_mode="mixed",
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
            ignore_done=True, hard_reset=False,
        )
        try:
            trials = []
            print(f"带速 {speed:.2f} m/s")
            for seed in range(episodes):
                env.rng = np.random.default_rng(seed)
                np.random.seed(seed)
                result = evaluate_trial(env, policy_factory, cycles=3)
                trials.append(result)
                print(f"  回合 {seed + 1}/{episodes}  {format_trial_result(result)}")
        finally:
            env.close()

        item_counts = Counter()
        posture_counts = Counter()
        posture_success = Counter()
        for trial in trials:
            for arm in trial.arm_results:
                for posture, outcome in arm.posture_outcomes:
                    posture_counts[posture] += 1
                    item_counts[outcome] += 1
                    if outcome == "success":
                        posture_success[posture] += 1
        total_items = sum(posture_counts.values())
        successful_rounds = sum(trial.outcome == "success" for trial in trials)
        successful_times = [trial.seconds for trial in trials if trial.outcome == "success"]
        mean_success = f"{fmean(successful_times):.2f} s" if successful_times else "—"
        successes = item_counts["success"]
        print(f"  整轮成功 {successful_rounds}/{episodes}")
        print(f"  物件成功 {successes}/{total_items} ({successes / max(1, total_items):.1%})")
        print("  姿态: " + "，".join(
            f"{POSTURE_LABELS.get(posture, posture)} 成功 {posture_success[posture]}/{count}"
            for posture, count in posture_counts.items()
        ))
        failures = "，".join(
            f"{OUTCOME_LABELS.get(outcome, outcome)} {count}"
            for outcome, count in item_counts.items() if outcome != "success"
        )
        print(f"  失败: {failures or '无'}")
        print(f"  总耗时 {sum(trial.seconds for trial in trials):.2f} s，成功回合平均耗时 {mean_success}")
