# -*- coding: utf-8 -*-
"""工厂工位场景的查看入口（纯 MuJoCo，无机器人）。

`run.py station` 与 `factory_station/view_scene.py` 都走这里，避免两份相机逻辑。

启动时把模型里的预置相机（front / side / top / overview）换算成自由相机的
lookat / distance / azimuth / elevation：画面与预置机位一致，但鼠标左键可以直接
拖动旋转。MuJoCo 处于模型固定相机（mjCAMERA_FIXED）时拖拽是无效的，所以这里
默认不进入固定相机模式；想切回预置机位用 viewer 左侧面板的 Camera 下拉。
"""

import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

import mujoco
import mujoco.viewer

PROJ_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ_ROOT))

from envs.station_scene import STATION_XML, load_model  # noqa: E402

ALIGN_SECONDS = 1.5      # 启动后这段时间持续压住起始机位，避开 viewer 的自动对准
IDLE_SECONDS = 0.05      # 窗口保持阶段刷新间隔


def log(message, log_path=None):
    """输出到控制台；传入 log_path 时同时写文件（用 pythonw 启动没有控制台）。"""
    text = str(message)
    try:
        if sys.stdout is not None:
            print(text, flush=True)
    except Exception:
        pass
    if log_path is None:
        return
    try:
        with open(log_path, "a", encoding="utf-8") as fp:
            fp.write(text + "\n")
    except OSError:
        pass


def camera_pose(model, data, cam_id):
    """模型相机 cam_id 的世界位置与视线方向（交给 mjv_updateScene 解算，不猜坐标约定）。"""
    scene = mujoco.MjvScene(model, maxgeom=2000)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    cam.fixedcamid = cam_id
    mujoco.mjv_updateScene(model, data, mujoco.MjvOption(), None, cam,
                           mujoco.mjtCatBit.mjCAT_ALL, scene)
    glcam = scene.camera[0]
    pos = np.array(glcam.pos, dtype=float)
    forward = np.array(glcam.forward, dtype=float)
    norm = float(np.linalg.norm(forward))
    return pos, forward / (norm if norm else 1.0)


def free_camera_params(model, data, pos, forward, center):
    """(位置, 视线方向) → 自由相机参数 (lookat, distance, azimuth, elevation)。

    本版 MuJoCo 的自由相机约定（实测标定）：
        forward = (cos(elev)·cos(azim), cos(elev)·sin(azim), sin(elev))
        pos     = lookat − distance · forward ＋ 固定的横向偏移
    最后一个横向偏移（约 3.4 cm，左右眼位移）在固定相机和自由相机上都会叠加，
    所以要把它抵掉，起步画面才和预置机位完全重合。
    """
    elevation = math.degrees(math.asin(max(-1.0, min(1.0, float(forward[2])))))
    azimuth = math.degrees(math.atan2(float(forward[1]), float(forward[0])))
    distance = float(np.dot(center - pos, forward))
    if not np.isfinite(distance) or distance < 0.05:
        distance = 1.0
    lookat = pos + forward * distance - _lateral_offset(model, data, azimuth, elevation)
    return lookat, distance, azimuth, elevation


def _lateral_offset(model, data, azimuth, elevation):
    """量出当前朝向下 viewer 额外叠加的横向偏移（无此偏移的版本会得到 0）。"""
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


def use_camera(viewer, model, data, cam_id):
    """把窗口切到「自由视角 + 指定机位的初始姿态」。"""
    pos, forward = camera_pose(model, data, cam_id)
    center = np.array(model.stat.center, dtype=float)
    lookat, distance, azimuth, elevation = free_camera_params(model, data, pos, forward, center)
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = lookat
    viewer.cam.distance = distance
    viewer.cam.azimuth = azimuth
    viewer.cam.elevation = elevation
    # 自由相机用 model.vis.global_.fovy，取所选相机自己的视场角，画面才和预置机位一致
    model.vis.global_.fovy = float(model.cam_fovy[cam_id])


def resolve_camera(model, name):
    """按名字找相机，找不到就退回 overview / 0 号相机。"""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, str(name))
    if cam_id < 0:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overview")
    if cam_id < 0:
        cam_id = 0
    return cam_id


def view(camera="overview", xml_path=STATION_XML, log_path=None, align_seconds=ALIGN_SECONDS):
    """打开工位场景窗口并保持到用户关窗。"""
    log_path = Path(log_path) if log_path is not None else None
    if log_path is not None:
        try:
            log_path.write_text("", encoding="utf-8")     # 每次启动重写日志
        except OSError:
            log_path = None

    try:
        model = load_model(xml_path)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        if model.ncam == 0:
            raise SystemExit("模型里没有相机")

        cam_id = resolve_camera(model, camera)
        cam_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_id)
        model.vis.global_.fovy = float(model.cam_fovy[cam_id])

        # 右侧是关节/控制器面板，静态场景用不到，关掉给 3D 画面腾宽度
        with mujoco.viewer.launch_passive(model, data, show_right_ui=False) as viewer:
            viewer.sync()
            deadline = time.time() + align_seconds
            while viewer.is_running() and time.time() < deadline:
                use_camera(viewer, model, data, cam_id)
                viewer.sync()
                time.sleep(IDLE_SECONDS)
            if not viewer.is_running():
                log("窗口已关闭", log_path)
                return
            use_camera(viewer, model, data, cam_id)
            viewer.sync()
            log(f"已打开工厂工位场景，起始机位: {cam_name}（自由视角，可直接拖动）", log_path)
            log("  左键拖动 = 旋转    滚轮 = 缩放    右键拖动 = 平移", log_path)
            log("  左侧面板 Camera 下拉 = 切换预置机位；切回 Free 继续自由拖动", log_path)
            log("  关闭窗口 = 退出程序", log_path)
            while viewer.is_running():
                viewer.sync()
                time.sleep(IDLE_SECONDS)
        log("窗口已关闭", log_path)
    except SystemExit:
        raise
    except Exception:
        log("[错误] 窗口启动失败，详情:\n" + traceback.format_exc(), log_path)
        raise


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    camera = argv[0] if argv else "overview"
    view(camera=camera)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
