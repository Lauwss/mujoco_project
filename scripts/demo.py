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
from simulation.factory import FactoryLinePickPlace
from simulation.factory_config import FactoryConfig
from simulation.pickplace import PickPlaceSimulation

RESULTS_DIR = PROJ_ROOT / "results"
STATION_CAMERAS = ("front", "side", "top", "overview")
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


def make_demo_env(scene, *, camera=False, hard_reset=True, belt_speed=None):
    if scene == "static":
        if belt_speed is not None:
            raise ValueError("belt_speed applies only to the factory scene")
        return make_static_demo_env(camera=camera, hard_reset=hard_reset)
    if scene != "factory":
        raise ValueError("scene must be factory or static")
    config = FactoryConfig()
    if belt_speed is not None:
        config = replace(config, belt_speed=belt_speed)
    return FactoryLinePickPlace(
        config=config,
        has_renderer=False,
        has_offscreen_renderer=camera,
        use_camera_obs=camera,
        camera_names=["frontview"],
        ignore_done=True,
        hard_reset=hard_reset,
    )


def station_model():
    """Assemble the station scene with one Panda arm per sorting table."""
    from envs.factory_scene import build_station_model

    model = build_station_model()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def station_cameras(model):
    """The station scene's own cameras, in a fixed order."""
    available = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) for i in range(model.ncam)}
    return [name for name in STATION_CAMERAS if name in available]


def _station_camera_pose(model, data, cam_id):
    """World position and view direction of a model camera."""
    scene = mujoco.MjvScene(model, maxgeom=2000)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = cam_id
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, cam,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    glcam = scene.camera[0]
    position = np.array(glcam.pos, dtype=float)
    forward = np.array(glcam.forward, dtype=float)
    norm = float(np.linalg.norm(forward))
    return position, forward / (norm if norm else 1.0)


def _station_lateral_offset(model, data, azimuth, elevation):
    """Extra lateral offset this MuJoCo viewer applies to a free camera."""
    probe = mujoco.MjvCamera()
    probe.type = mujoco.mjtCamera.mjCAMERA_FREE
    probe.lookat[:] = (0.0, 0.0, 0.0)
    probe.distance = 1.0
    probe.azimuth = azimuth
    probe.elevation = elevation
    scene = mujoco.MjvScene(model, maxgeom=2000)
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, probe,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    glcam = scene.camera[0]
    return np.array(glcam.pos, dtype=float) + np.array(glcam.forward, dtype=float)


def _station_free_camera(model, data, position, forward, center):
    """Convert a preset camera pose into free-camera parameters.

    A fixed camera ignores mouse dragging in the MuJoCo viewer, so the preset
    pose is converted into lookat/distance/azimuth/elevation instead: the view
    matches the preset camera but the mouse can orbit immediately.
    """
    elevation = np.degrees(np.arcsin(max(-1.0, min(1.0, float(forward[2])))))
    azimuth = np.degrees(np.arctan2(float(forward[1]), float(forward[0])))
    distance = float(np.dot(center - position, forward))
    if not np.isfinite(distance) or distance < 0.05:
        distance = 1.0
    offset = _station_lateral_offset(model, data, azimuth, elevation)
    return position + forward * distance - offset, distance, azimuth, elevation


def _use_station_camera(viewer, model, data, cam_id):
    position, forward = _station_camera_pose(model, data, cam_id)
    center = np.array(model.stat.center, dtype=float)
    lookat, distance, azimuth, elevation = _station_free_camera(
        model, data, position, forward, center)
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = lookat
    viewer.cam.distance = distance
    viewer.cam.azimuth = azimuth
    viewer.cam.elevation = elevation
    # A free camera uses model.vis.global_.fovy; match the preset camera's fovy.
    model.vis.global_.fovy = float(model.cam_fovy[cam_id])


def run_station_viewer(camera="overview"):
    """Open the static station scene; the mouse can orbit from the first frame."""
    model, data = station_model()
    if model.ncam == 0:
        raise SystemExit("场景里没有相机")
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
    if cam_id < 0:
        cam_id = 0
    cam_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)
    model.vis.global_.fovy = float(model.cam_fovy[cam_id])

    try:
        with closing(mujoco.viewer.launch_passive(model, data, show_right_ui=False)) as viewer:
            viewer.opt.geomgroup[0] = 0    # 隐藏机器人碰撞壳，只留外观网格
            viewer.sync()
            # viewer 启动时会先自己取一次景，等它稳定下来再把机位改成预置视角；
            # 只设一次就够（反复设置反而会触发它自己的缓动动画）
            time.sleep(0.5)
            _use_station_camera(viewer, model, data, cam_id)
            viewer.sync()
            if not viewer.is_running():
                return
            print(f"工位场景已打开，起始机位: {cam_name}")
            print("左键拖动旋转、滚轮缩放、右键平移；左侧 Camera 下拉可切换预置机位。")
            print("窗口保持打开，关闭窗口即退出。")
            while viewer.is_running():
                viewer.sync()
                time.sleep(IDLE_PACE)
    except KeyboardInterrupt:
        print("\n用户中断退出")


def render_station_views(height=960, width=1280):
    """Render one preview image per station camera into results/."""
    import imageio

    model, data = station_model()
    # 合并了机器人之后 offscreen framebuffer 由 robosuite 决定，按需放大
    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    renderer = mujoco.Renderer(model, height, width)
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0    # 隐藏机器人碰撞壳，只留外观网格
    try:
        for cam in station_cameras(model):
            renderer.update_scene(data, camera=cam, scene_option=option)
            path = RESULTS_DIR / f"station_{cam}.png"
            imageio.imwrite(path, renderer.render())
            print(f"预览图已保存: {path}")
    finally:
        renderer.close()


def run_episode(
    env, record=False, on_step=None, *, policy=None, policy_factory=PickPlacePolicy,
    max_steps=500, observe_step=None,
):
    """Run a policy and optionally collect images or observe transitions."""
    sim = PickPlaceSimulation(env)
    obs = sim.reset()
    if policy is None:
        policy = policy_factory(sim.drop_xy)
    frames = []
    success = False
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
    if scene == "station":
        if viewer:
            run_station_viewer()
        else:
            render_station_views()
        return
    env = make_demo_env(scene, camera=record, hard_reset=not viewer, belt_speed=belt_speed)
    if scene == "factory":
        camera = ([-0.1, 0.0, 0.75], 2.8, 130.0, -30.0)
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

