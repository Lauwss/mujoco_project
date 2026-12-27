"""静态和工厂分拣演示。"""

import sys
import time
from collections import Counter
from contextlib import ExitStack, closing, nullcontext
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import imageio
import mujoco.viewer
import numpy as np
import robosuite as suite

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from policies.pickplace import PickPlacePolicy
from scripts.benchmark import build_plan, evaluate_stream, evaluate_trial, format_trial_result, summarize_stream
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


def run_stream_demo(config, episodes, policy_factory, viewer, record):
    """Render the benchmark's own control steps without advancing a second simulation."""
    import glfw
    import mujoco as mj

    width, height = 1280, 720
    with ExitStack() as session:
        if viewer or record:
            if not glfw.init():
                raise RuntimeError("GLFW 初始化失败，请检查图形环境")
            session.callback(glfw.terminate)
            glfw.window_hint(glfw.VISIBLE, viewer)
            glfw.window_hint(glfw.RESIZABLE, False)
            window = glfw.create_window(width, height, "MuJoCo | Continuous sorting", None, None)
            if not window:
                raise RuntimeError("无法创建 OpenGL 窗口")
            session.callback(glfw.destroy_window, window)
            glfw.make_context_current(window)
            glfw.swap_interval(0)
            width, height = glfw.get_framebuffer_size(window)
            viewport = mj.MjrRect(0, 0, width, height)
            camera = mj.MjvCamera()
            camera.lookat[:] = [-0.35, 0.10, 0.85]
            camera.distance, camera.azimuth, camera.elevation = 5.8, 90, -48
            options = mj.MjvOption()
            options.geomgroup[0] = 0
            cursor = glfw.get_cursor_pos(window)

        def should_continue():
            glfw.poll_events()
            return not (glfw.window_should_close(window) or glfw.get_key(window, glfw.KEY_ESCAPE))

        for episode in range(episodes):
            trial = replace(config, seed=config.seed + episode)
            np.random.seed(trial.seed)
            plan = build_plan(trial, trial.seed)
            print(f"连续分拣 {episode+1}/{episodes}  {trial.speed_profile}  {trial.disturbance}  "
                  f"seed={trial.seed}  计划 {len(plan['requests'])} 件（含预热）", flush=True)
            with ExitStack() as resources:
                env = MultiArmFactoryPickPlace(
                    config=trial, plan=plan, has_renderer=False, has_offscreen_renderer=False,
                    use_camera_obs=False, ignore_done=True, hard_reset=False,
                )
                resources.callback(env.close)
                env.rng = np.random.default_rng(trial.seed)
                save = record and episode == episodes - 1
                if viewer or save:
                    model = env.sim.model._model
                    # The default viewpoint looks through the rear wall. Hide only
                    # its visual representation, leaving all collision geometry intact.
                    model.geom("wall_back").rgba[3] = 0
                    model.geom_rgba[model.geom_bodyid == model.body("shelf").id, 3] = 0
                    scene = mj.MjvScene(model, maxgeom=5000)
                    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150)
                    resources.callback(context.free)
                    counts = Counter()
                    previous_frame = time.monotonic()
                if save:
                    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
                    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
                    path = RESULTS_DIR / f"demo-{trial.speed_profile}-{trial.disturbance}-{stamp}.mp4"
                    writer = resources.enter_context(imageio.get_writer(
                        path, fps=trial.control_freq, quality=8, macro_block_size=2,
                    ))
                    pixels = np.empty((height, width, 3), dtype=np.uint8)

                def on_step(step, events):
                    nonlocal cursor, previous_frame
                    for event in events:
                        counts[event.get("outcome", event["event"])] += 1
                    if viewer:
                        x, y = glfw.get_cursor_pos(window)
                        dx, dy = (x - cursor[0]) / height, (y - cursor[1]) / height
                        cursor = x, y
                        for button, action in ((glfw.MOUSE_BUTTON_LEFT, mj.mjtMouse.mjMOUSE_ROTATE_H),
                                               (glfw.MOUSE_BUTTON_RIGHT, mj.mjtMouse.mjMOUSE_ZOOM),
                                               (glfw.MOUSE_BUTTON_MIDDLE, mj.mjtMouse.mjMOUSE_MOVE_H)):
                            if glfw.get_mouse_button(window, button):
                                mj.mjv_moveCamera(model, action, dx, dy, scene, camera)
                    mj.mjv_updateScene(model, env.sim.data._data, options, None, camera,
                                       mj.mjtCatBit.mjCAT_ALL, scene)
                    mj.mjr_render(viewport, scene, context)
                    t = step["time"]
                    elapsed = t - trial.warmup
                    phase = "WARMUP" if elapsed <= 0 else "RUN" if elapsed <= trial.duration else "DRAIN"
                    load = trial.load
                    if trial.load_end is not None:
                        load += (trial.load_end - load) * max(0, elapsed) / trial.duration
                    if phase == "DRAIN":
                        load = 0
                    left = (f"{trial.speed_profile}   {trial.disturbance}    {phase}    {t:.2f} s\n"
                            f"Belt  {step['belt_speed']:.3f} m/s     Load  {load:.1%}")
                    right = (f"Fed  {counts['released']}     Sorted  {counts['success']}\n"
                             f"Blocked  {counts['blocked']}     Pool full  {counts['pool_full']}")
                    for position, text in ((mj.mjtGridPos.mjGRID_TOPLEFT, left),
                                           (mj.mjtGridPos.mjGRID_TOPRIGHT, right)):
                        mj.mjr_overlay(mj.mjtFont.mjFONT_NORMAL, position, viewport, text, "", context)
                    if save:
                        mj.mjr_readPixels(pixels, None, viewport, context)
                        writer.append_data(pixels[::-1])
                    if viewer:
                        glfw.swap_buffers(window)
                        time.sleep(max(0, previous_frame + env.control_timestep - time.monotonic()))
                        previous_frame = time.monotonic()

                records = evaluate_stream(
                    env, policy_factory, config=trial, on_step=on_step if viewer or save else None,
                    should_continue=should_continue if viewer else None,
                )
            if save and records["steps"]:
                print(f"演示视频已保存: {path}")
            if records.get("error") == "stopped":
                print("演示已停止，未完成的回合不计分。")
                return
            summary = summarize_stream(records, trial)
            if not summary["valid"]:
                raise RuntimeError(f"本轮无效：{summary['errors']}")
            rate = summary["sort_rate"]
            label = "N/A" if rate is None else f"{rate:.1%}"
            print(f"计量期实放 {summary['released']} 件，正确率 {label}，"
                  f"吞吐量 {summary['throughput_per_min']:.2f} 件/min，逐件结果 {summary['outcomes']}")


def run_demo(
    scene="factory", episodes=1, *, viewer=True, record=False, belt_speed=None,
    policy_factory=PickPlacePolicy, cycles=None, cans_per_color=1, config=None,
):
    """运行分拣演示。录像保存最后一个回合。"""
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if config is not None and (
        scene != "pipeline" or cycles is not None or belt_speed is not None or cans_per_color != 1
    ):
        raise ValueError("streaming requires pipeline without cycles, belt_speed or cans_per_color")
    if scene == "pipeline" and cycles is None and belt_speed is None and cans_per_color == 1:
        run_stream_demo(config or FactoryConfig(speed_profile="V3"), episodes, policy_factory, viewer, record)
        return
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

