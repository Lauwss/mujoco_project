"""静态和工厂分拣演示。"""

import sys
import time
from contextlib import closing, nullcontext
from dataclasses import replace
from pathlib import Path

import imageio
import mujoco.viewer
import numpy as np
import robosuite as suite

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from policies.pickplace import PickPlacePolicy
from scripts.benchmark import evaluate_trial, format_trial_result
from simulation.factory import FactoryLinePickPlace, MultiArmFactoryPickPlace
from simulation.factory_config import FactoryConfig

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


def make_demo_env(scene, *, camera=False, hard_reset=True, belt_speed=None, multi_arm=True, cans_per_color=1):
    if scene == "static":
        if belt_speed is not None:
            raise ValueError("belt_speed applies only to scenes with a conveyor")
        if cans_per_color != 1:
            raise ValueError("cans_per_color applies only to pipeline scenes")
        return make_static_demo_env(camera=camera, hard_reset=hard_reset)
    if scene not in {"factory", "pipeline", "pipeline-mixed"}:
        raise ValueError("scene must be factory, pipeline, pipeline-mixed or static")
    if cans_per_color != 1 and scene not in {"pipeline", "pipeline-mixed"}:
        raise ValueError("cans_per_color applies only to pipeline scenes")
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
    if scene in {"pipeline", "pipeline-mixed"}:
        if not multi_arm:
            raise ValueError(f"{scene} is available only for the multi-arm demo")
        posture_mode = "mixed" if scene == "pipeline-mixed" else "upright"
        return MultiArmFactoryPickPlace(
            scene="pipeline", posture_mode=posture_mode, cans_per_color=cans_per_color, **kwargs,
        )
    return FactoryLinePickPlace(**kwargs)


def run_episode(
    env, record=False, on_step=None, *, policy=None, policy_factory=PickPlacePolicy,
    max_steps=500, observe_step=None, cycles=1, should_continue=None, frame_writer=None,
):
    """Return the trial result and any recorded frames."""
    frames = []
    step = 0
    if len(env.robots) > 1:
        if policy is not None:
            raise ValueError("multi-arm episodes require policy_factory rather than a single policy")
        if observe_step is not None:
            raise ValueError("observe_step is available only for single-arm episodes")

    def capture_step(before, after, active_policy, _command):
        nonlocal step
        if on_step is not None:
            on_step()
        if observe_step is not None:
            observe_step(step, before, after, active_policy.last_decision.state, active_policy.state)
        if record and step % 2 == 0:
            observation = after[0] if isinstance(after, tuple) else after
            frame = observation.images["frontview_image"]
            if frame_writer is None:
                frames.append(frame)
            else:
                frame_writer.append_data(frame)
        step += 1

    def make_policy(drop_xy):
        return policy if policy is not None else policy_factory(drop_xy)

    result = evaluate_trial(
        env, make_policy, max_steps=max_steps, on_step=capture_step, cycles=cycles, should_continue=should_continue,
    )
    return result, frames


def run_viewer(env, episodes, *, camera, pace, record=False, policy_factory=PickPlacePolicy, cycles=1):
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
                if viewer.is_running():
                    viewer.sync()
                    time.sleep(pace)

            successes = 0
            for episode in range(episodes):
                if not viewer.is_running():
                    break
                save_video = record and episode == episodes - 1
                if save_video:
                    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                    recording = imageio.get_writer(RESULTS_DIR / "pickplace_demo.mp4", fps=10, quality=8)
                else:
                    recording = nullcontext()
                with recording as writer:
                    result, _ = run_episode(
                        env, record=save_video, on_step=render_step, policy_factory=policy_factory,
                        cycles=cycles, should_continue=viewer.is_running, frame_writer=writer,
                    )
                successes += result.outcome == "success"
                summary = format_trial_result(result)
                misses = getattr(env, "miss_count", None)
                if misses is not None:
                    summary += f" (本回合漏抓 {misses})"
                print(f"回合 {episode + 1}/{episodes}: {summary}")
                if not viewer.is_running():
                    break
                if episode < episodes - 1:
                    input("按回车开始下一回合...")

            if not viewer.is_running():
                return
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
    policy_factory=PickPlacePolicy, cycles=None, cans_per_color=1,
):
    """运行分拣演示。录像保存最后一个回合。"""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if scene not in {"pipeline", "pipeline-mixed"}:
        if cycles is not None:
            raise ValueError("cycles applies only to pipeline")
        if cans_per_color != 1:
            raise ValueError("cans_per_color applies only to pipeline scenes")
        cycles = 1
    elif cycles is None and not viewer:
        cycles = 3
    env = make_demo_env(
        scene, camera=record, hard_reset=not viewer, belt_speed=belt_speed,
        cans_per_color=cans_per_color,
    )
    if scene == "factory":
        camera = ([-0.1, 0.0, 0.75], 2.8, 130.0, -30.0)
        pace = 0.02
    elif scene in ("pipeline", "pipeline-mixed"):
        camera = ([-0.05, 0.22, 0.80], 3.6, 130.0, -28.0)
        pace = 0.02
    else:
        camera = ([0.0, 0.0, 0.75], 2.5, 90.0, -25.0)
        pace = 0.05

    if viewer:
        run_viewer(env, episodes, camera=camera, pace=pace, record=record, policy_factory=policy_factory, cycles=cycles)
        return

    try:
        successes = 0
        for episode in range(episodes):
            save_video = record and episode == episodes - 1
            result, frames = run_episode(env, record=save_video, policy_factory=policy_factory, cycles=cycles)
            successes += result.outcome == "success"
            print(f"回合 {episode + 1}/{episodes}: {format_trial_result(result)}")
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

