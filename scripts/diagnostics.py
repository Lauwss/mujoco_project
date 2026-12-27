"""??????????????????"""

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import imageio
import numpy as np

from controllers.panda import ArmCommand, PandaArm
from policies.pickplace import PickPlacePolicy, PickPlaceTuning
from scripts.benchmark import format_trial_result
from scripts.demo import make_static_demo_env, run_episode
from simulation.factory import FactoryLinePickPlace
from simulation.factory_config import BENCHMARK_BELT_SPEEDS, FactoryConfig

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TASKS = ["PickPlaceCan", "NutAssemblySquare"]


def check_env():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 62)
    print("[1/4] 版本信息")
    print(f"  Python    : {sys.version.split()[0]}")
    import mujoco
    import robosuite

    print(f"  mujoco    : {mujoco.__version__}")
    print(f"  robosuite : {robosuite.__version__}")
    try:
        import torch

        print(f"  torch     : {torch.__version__}  (CUDA: {torch.cuda.is_available()})")
        if torch.cuda.is_available():
            print(f"  GPU       : {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("  torch     : 未安装（可选）")

    print("-" * 62)
    print("[2/4] 物理仿真自检（无渲染，两任务各跑 100 步小幅随机动作）")
    for task in TASKS:
        env = robosuite.make(
            task,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            ignore_done=True,
            control_freq=20,
        )
        obs = env.reset()
        low, high = env.action_spec
        t0 = time.time()
        for _ in range(100):
            env.step(np.random.uniform(low, high) * 0.3)
        dt = time.time() - t0
        print(
            f"  {task:<18s} obs_dim={len(obs):3d} "
            f"act_dim={env.action_spec[0].shape[0]} 100步耗时={dt:.2f}s  OK"
        )
        env.close()

    print("-" * 62)
    print("[3/4] 离屏渲染自检（截图保存到 results/）")
    import imageio

    for task in TASKS:
        env = robosuite.make(
            task,
            robots="Panda",
            has_renderer=False,
            has_offscreen_renderer=True,
            use_camera_obs=True,
            camera_names=["frontview", "birdview"],
            control_freq=20,
        )
        obs = env.reset()
        for _ in range(5):
            obs, _, _, _ = env.step(np.zeros(env.action_spec[0].shape[0]))
        for cam in ["frontview", "birdview"]:
            path = os.path.join(RESULTS_DIR, f"check_{task}_{cam}.png")
            imageio.imwrite(path, obs[cam + "_image"])
            print(f"  已保存 {path}")
        env.close()

    print("-" * 62)
    print("[4/4] 全部通过！")
    print("  接下来运行: python run.py demo --scene static")
    print("=" * 62)


def measure_speed(speed, steps=900):
    env = FactoryLinePickPlace(
        config=replace(FactoryConfig(), belt_speed=speed), hard_reset=False,
        has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False,
        ignore_done=True,
    )
    ys, zs, misses, feds = [], [], 0, 0
    timestep = env.control_timestep
    try:
        obs = env.reset()
        feed_pos = obs["Can_pos"]
        np.testing.assert_allclose(feed_pos, [-0.195, -0.88, 0.905])
        action = np.zeros_like(env.action_spec[0])
        action[-1] = -1.0
        for _ in range(steps):
            obs, _, _, info = env.step(action)
            pos = obs["Can_pos"]
            if info.get("conveyor_miss"):
                misses += 1
                np.testing.assert_allclose(pos, [10.0, 10.0, 10.0])
            if info.get("conveyor_fed"):
                feds += 1
                np.testing.assert_allclose(pos, feed_pos)
            if 0.881 < pos[2] < 0.921 and -0.95 < pos[1] < 0.9:
                ys.append(pos[1])
                zs.append(pos[2])
    finally:
        env.close()

    ys_arr, zs_arr = np.array(ys), np.array(zs)
    # ride: 逐步位移求和 / 骑行总时间 (剔除回收/进料传送跳变)
    dy = np.abs(np.diff(ys_arr))
    dy = dy[dy < 0.05]
    ride = dy.sum() / max(len(dy) * timestep, 1e-9)
    return ride, zs_arr.min(), zs_arr.max(), misses, feds


def verify(*, pipeline=False):
    if pipeline:
        from scripts.benchmark import build_plan
        from simulation.factory import MultiArmFactoryPickPlace

        config = FactoryConfig(speed_profile="V3", duration=6, drain=1, load=1, pool_size=2)
        for load, end, seconds, expected in ((0, None, 60, 0), (0.675, None, 60, 81), (0.1, 1, 180, 198)):
            test = replace(config, load=load, load_end=end, duration=seconds)
            requests = build_plan(test, test.seed)["requests"]
            np.testing.assert_equal(len(requests), expected)
            if requests:
                np.testing.assert_equal(requests[-1]["step"], seconds * test.control_freq)
        print("计划件数与末帧检查通过 (0, 81, 198)")

        env = MultiArmFactoryPickPlace(
            config=config, plan=build_plan(config, config.seed), has_renderer=False,
            has_offscreen_renderer=False, use_camera_obs=False, hard_reset=False,
        )
        try:
            belt = env.conveyor
            dt = env.model_timestep
            sim = env.sim
            for i, speed in enumerate((0.1, 0.2, 0.4, 0.8), 1):
                # Isolate surface traction from the impact at the bottom of the chute.
                belt.config = replace(config, speed_profile=f"V{i}")
                env.reset()
                state = belt._cans[0]
                pose, velocity = belt._sample_release(config.seed, 1, "D0")
                pose[:3] = (-2.5, 0, belt._can_line_z + 0.001)
                velocity[0] = 0.9 * speed
                np.testing.assert_equal(belt._release_can(state, (pose, velocity)), True)
                state.update(hidden_steps=0, item_id=1)
                for _ in range(round(0.25 / dt)):
                    belt.before_substep(dt)
                    sim.step()
                # A rocking cylinder has oscillatory instantaneous velocity.
                # Check net transport over the steady half-second.
                x0 = sim.data.qpos[state["qpos"].start]
                n = round(0.5 / dt)
                for _ in range(n):
                    belt.before_substep(dt)
                    sim.step()
                actual = (sim.data.qpos[state["qpos"].start] - x0) / (n * dt)
                np.testing.assert_allclose(actual, speed, atol=0.001, rtol=0.02)
                np.testing.assert_equal(state["entered_belt"], True)
                print(f"V{i} 目标 {speed:.2f} m/s，带上罐体 {actual:.4f} m/s")
            belt.config = replace(config, speed_profile="V5")
            np.testing.assert_allclose([belt._target_speed(t) for t in (3 - dt, 3, 6)], [0.2, 0.6, 0.2])
            belt.config = replace(config, speed_profile="V6")
            np.testing.assert_allclose([belt._target_speed(t) for t in (1.5, 4.5, 6)], [0.6, 0.2, 0.4])
            belt.config = replace(config, speed_profile="V7")
            belt.plan = build_plan(belt.config, config.seed)
            np.testing.assert_equal(belt.plan["segments"], build_plan(belt.config, config.seed)["segments"])
            env.reset()
            for start, target in belt.plan["segments"]:
                sim.data.time = belt._time_origin + start + dt
                previous = belt.belt_speed
                belt.before_substep(dt)
                np.testing.assert_allclose(belt.target_speed, target)
                np.testing.assert_allclose(belt.belt_speed, np.clip(target, previous - dt * config.a_max,
                                                                   previous + dt * config.a_max))
            print("V5 阶跃、V6 周期、V7 随机序列和限加速度检查通过")

            # Exercise real release, obstruction, contact and free-flight transitions.
            belt.config = config
            belt.plan = build_plan(config, config.seed)
            for level in ("D0", "D3"):
                env.reset()
                state = belt._cans[0]
                pose, velocity = belt._sample_release(config.seed, 1, level)
                if level == "D3":
                    pose[1] = 0.1
                np.testing.assert_equal(belt._release_can(state, (pose, velocity)), True)
                state.update(hidden_steps=0, item_id=1)
                np.testing.assert_equal(belt._release_can(belt._cans[1], (pose, velocity)), False)
                for _ in range(round(3 / dt)):
                    belt.before_substep(dt)
                    sim.step()
                    if state["entered_belt"]:
                        break
                np.testing.assert_equal(state["entered_belt"], True)
                # A lifted can with a horizontal axis must retain its pose and momentum.
                free_pose = sim.data.qpos[state["qpos"]]
                free_pose[:] = [-2, 0, 1.1, 2**-0.5, 0, 2**-0.5, 0]
                free_vel = sim.data.qvel[state["qvel"]]
                free_vel[:] = [0, 0.1, 0, 0, 0, 0]
                sim.forward()
                np.testing.assert_equal(belt._on_belt(state), False)
                belt.before_substep(dt)
                np.testing.assert_allclose(free_vel[:3], [0, 0.1, 0])
                np.testing.assert_allclose(free_pose[3:], [2**-0.5, 0, 2**-0.5, 0])
                print(f"{level} 释放、入口阻塞、首次上带及离带检查通过")
        except AssertionError as exc:
            print(f"三臂验收失败：{exc}")
            return 1
        finally:
            env.close()
        return 0

    print("=" * 66)
    print("工厂流水线环境验收 (罐头无干扰自由流过)")
    print("-" * 66)
    all_ok = True
    for speed in BENCHMARK_BELT_SPEEDS:
        ride, zmin, zmax, misses, feds = measure_speed(speed)
        speed_ok = abs(ride - speed) < speed * 0.02 + 0.001
        z_ok = (zmax - zmin) < 0.01
        cycle_ok = speed == 0.02 or (misses > 0 and feds > 0)
        ok = speed_ok and z_ok and cycle_ok
        all_ok &= ok
        print(f"带速 {speed:.2f} m/s: ride={ride:.4f} m/s  "
              f"z∈[{zmin:.3f},{zmax:.3f}] (波动{(zmax - zmin) * 1000:.1f}mm)  "
              f"miss={misses} feds={feds}  {'OK' if ok else 'FAIL'}")
    print("-" * 66)
    print("验收通过!" if all_ok else "存在 FAIL 项")
    return 0 if all_ok else 1


def diagnose():
    grasp_frames = []
    final_can = None

    def observe_step(step, before, after, previous_state, state):
        nonlocal final_can
        final_can = after.can_pos
        if previous_state == "GRASP" and len(grasp_frames) < 40:
            grasp_frames.append(before.images["frontview_image"])
        if state != previous_state:
            eef = after.arm.eef_pos
            gripper = after.arm.gripper_qpos
            xy_error = np.linalg.norm(eef[:2] - final_can[:2])
            print(
                f"t={step:3d} {previous_state:8s}->{state:8s} "
                f"eef={np.round(eef, 3)} can={np.round(final_can, 3)} "
                f"xy_err={xy_error:.3f} gq={np.round(gripper, 3)}"
            )

    env = make_static_demo_env(camera=True)
    try:
        tuning = PickPlaceTuning(
            hover_timeout=150,
            grasp_steps=46,
            track_can_on_lift=False,
            move_height=1.08,
            place_height=0.94,
            release_height=0.955,
        )
        policy = PickPlacePolicy(env.bin1_pos[:2], tuning)
        result, _ = run_episode(env, policy=policy, observe_step=observe_step)
        print(f"\n回合结果 {format_trial_result(result)}")
        if final_can is not None:
            print(f"罐头最终位置 {np.round(final_can, 3)}")
    finally:
        env.close()

    if grasp_frames:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        path = os.path.join(RESULTS_DIR, "grasp_moment.mp4")
        imageio.mimwrite(path, grasp_frames, fps=10, quality=8)
        print("GRASP 阶段视频已保存")


def drive_to(env, obs, target, max_steps=150, tol=0.01, hover_z=1.0):
    """两段式驱动: 先到目标上方悬停, 再垂直下探 (模拟真实抓取接近方式)"""
    arm = PandaArm(env)
    steps_used = 0

    target = np.asarray(target)
    hover = np.array([*target[:2], hover_z])
    for waypoint in (hover, target):
        command = ArmCommand(waypoint, gripper=0.0)
        for _ in range(max_steps):
            state = arm.read(obs)
            if np.linalg.norm(waypoint - state.eef_pos) < tol:
                break
            obs, *_ = env.step(arm.to_action(command, state))
            steps_used += 1

    return np.linalg.norm(target - obs["robot0_eef_pos"]), steps_used


def reachability():
    env = make_static_demo_env()

    # 传送带方案: 带 0.3m(x) x 0.24m(y), 中心 (-0.15, 0.30), 带面高 0.86
    # 罐头 z=0.86, 抓取 eef 目标高度 ~0.855
    belt_center = np.array([-0.15, 0.30])
    belt_half = np.array([0.15, 0.12])
    grab_z = 0.855

    # 传送带四角 + 中心 + 进料端最远点
    points = {
        "带中心": belt_center,
        "远端左角": belt_center + [-belt_half[0], belt_half[1]],
        "远端右角": belt_center + [belt_half[0], belt_half[1]],
        "近端左角": belt_center + [-belt_half[0], -belt_half[1]],
        "近端右角": belt_center + [belt_half[0], -belt_half[1]],
        "进料端(x-)": belt_center + [-belt_half[0], 0],
        "出料端(x+)": belt_center + [belt_half[0], 0],
    }

    print(f"{'位置':<14s} {'XY':<16s} {'最终误差(m)':<12s} {'步数':<6s} 结论")
    all_ok = True
    for name, xy in points.items():
        obs = env.reset()
        target = [xy[0], xy[1], grab_z]
        err, steps = drive_to(env, obs, target)
        base = np.array([-0.5, -0.1])
        dist = np.linalg.norm(xy - base)
        ok = err < 0.01
        all_ok &= ok
        print(f"{name:<14s} ({xy[0]:+.2f},{xy[1]:+.2f})   {err:.4f}        {steps:<6d} "
              f"{'OK' if ok else 'FAIL'}  (距基座 {dist:.2f}m)")
    env.close()
    print("-" * 70)
    print("全部可达 OK" if all_ok else "存在不可达点, 需调整传送带布置!")

