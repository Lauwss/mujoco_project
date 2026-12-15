"""静态和工厂分拣演示。"""

import sys
import time
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import imageio
import mujoco.viewer
import numpy as np
import robosuite as suite

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from policies.pickplace import PickPlacePolicy
from simulation.factory import FactoryLinePickPlace, MultiArmFactoryPickPlace
from simulation.factory_config import FactoryConfig
from simulation.pickplace import PickPlaceSimulation

RESULTS_DIR = PROJ_ROOT / "results"
IDLE_PACE = 0.03

def make_static_demo_env(*, camera=False, hard_reset=True):
    return suite.make(
        "PickPlaceCan",
        robots="Panda",
        has_renderer=False,
        has_offscreen_renderer=camera,
        use_camera_obs=camera,
        camera_names=["frontview"],
        ignore_done=True,
        control_freq=20,
        hard_reset=hard_reset,
    )


def make_demo_env(scene, *, camera=False, hard_reset=True, belt_speed=None, multi_arm=True):
    if scene == "static":
        if belt_speed is not None:
            raise ValueError("belt_speed applies only to the factory scene")
        return make_static_demo_env(camera=camera, hard_reset=hard_reset)
    if scene not in {"factory", "factory_station"}:
        raise ValueError("scene must be factory, factory_station or static")
    config = FactoryConfig()
    if belt_speed is not None:
        config = replace(config, belt_speed=belt_speed)
    kwargs = {
        "config": config,
        "has_renderer": False,
        "has_offscreen_renderer": camera,
        "use_camera_obs": camera,
        "camera_names": ["frontview"],
        "ignore_done": True,
        "hard_reset": hard_reset,
    }
    if multi_arm:
        return MultiArmFactoryPickPlace(scene=scene, **kwargs)
    if scene != "factory":
        raise ValueError("factory_station is available only for the multi-arm demo")
    return FactoryLinePickPlace(**kwargs)


def run_episode(
    env, record=False, on_step=None, *, policy=None, policy_factory=PickPlacePolicy,
    max_steps=500, observe_step=None,
):
    """Run one policy per arm and optionally collect images."""
    sim = PickPlaceSimulation(env)
    obs = sim.reset()
    frames = []
    success = False

    if not sim.single_arm:
        if policy is not None:
            raise ValueError("multi-arm episodes require policy_factory rather than a single policy")
        if observe_step is not None:
            raise ValueError("observe_step is available only for single-arm episodes")
        policies = [policy_factory(drop_xy) for drop_xy in sim.drop_xys]
        for step in range(max_steps):
            commands = [arm_policy.command(arm_obs) for arm_policy, arm_obs in zip(policies, obs)]
            obs, _, done, _ = sim.step(commands)
            if on_step is not None:
                on_step()
            placed = sim.succeeded()
            success = placed or success
            if record and step % 2 == 0:
                frames.append(obs[0].images["frontview_image"])
            if done:
                break
        return success, frames

    if policy is None:
        policy = policy_factory(sim.drop_xy)
    for step in range(max_steps):
        before = obs
        previous_state = policy.state if observe_step is not None else None
        command = policy.command(before)
        obs, _, done, _ = sim.step(command)
        if on_step is not None:
            on_step()
        if observe_step is not None:
            observe_step(step, before, obs, previous_state, policy.state)
        placed = sim.succeeded()
        success = placed or success
        if record and step % 2 == 0:
            frames.append(obs.images["frontview_image"])
        if done:
            break

    return success, frames


def run_viewer(env, episodes, *, camera, pace, record=False, policy_factory=PickPlacePolicy):
    """Run the shared interactive demo. A soft reset preserves the viewer's model."""
    try:
        env.reset()
        with closing(mujoco.viewer.launch_passive(env.sim.model._model, env.sim.data._data)) as viewer:
            lookat, distance, azimuth, elevation = camera
            viewer.cam.lookat = lookat
            viewer.cam.distance = distance
            viewer.cam.azimuth = azimuth
            viewer.cam.elevation = elevation
            viewer.opt.geomgroup[0] = 0
            viewer.sync()

            def render_step():
                viewer.sync()
                time.sleep(pace)

            successes = 0
            for episode in range(episodes):
                if not viewer.is_running():
                    break
                save_video = record and episode == episodes - 1
                ok, frames = run_episode(
                    env, record=save_video, on_step=render_step, policy_factory=policy_factory,
                )
                if save_video:
                    save_recording(frames)
                successes += int(ok)
                result = '成功' if ok else '失败'
                misses = getattr(env, "miss_count", None)
                if misses is not None:
                    result += f" (本回合漏抓 {misses})"
                print(f"回合 {episode + 1}/{episodes}: {result}")
                if episode < episodes - 1:
                    input("按回车开始下一回合...")

            print(f"总成功率: {successes}/{episodes}")
            print("窗口保持打开，可拖动旋转或缩放。关闭窗口即退出。")
            zero_action = np.zeros_like(env.action_spec[0])
            while viewer.is_running():
                env.step(zero_action)
                viewer.sync()
                time.sleep(IDLE_PACE)
    except KeyboardInterrupt:
        print("\n用户中断退出")
    finally:
        env.close()


def run_demo(
    scene="factory", episodes=1, *, viewer=True, record=False, belt_speed=None,
    policy_factory=PickPlacePolicy,
):
    """运行分拣演示。录像保存最后一个回合。"""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    env = make_demo_env(scene, camera=record, hard_reset=not viewer, belt_speed=belt_speed)
    if scene in {"factory", "factory_station"}:
        camera = ([-0.05, 0.22, 0.80], 3.6, 130.0, -28.0)
        pace = 0.02
    else:
        camera = ([0.0, 0.0, 0.75], 2.5, 90.0, -25.0)
        pace = 0.05

    if viewer:
        run_viewer(env, episodes, camera=camera, pace=pace, record=record, policy_factory=policy_factory)
        return

    try:
        successes = 0
        for episode in range(episodes):
            save_video = record and episode == episodes - 1
            ok, frames = run_episode(env, record=save_video, policy_factory=policy_factory)
            successes += int(ok)
            print(f"回合 {episode + 1}/{episodes}: {'成功' if ok else '失败'}")
            if save_video:
                save_recording(frames)
        print(f"总成功率: {successes}/{episodes}")
    finally:
        env.close()


def save_recording(frames):
    if frames:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "pickplace_demo.mp4"
        imageio.mimwrite(path, frames, fps=10, quality=8)
        print(f"演示视频已保存: {path}")

