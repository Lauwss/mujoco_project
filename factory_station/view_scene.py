# -*- coding: utf-8 -*-
"""打开 factory_station.xml 的 MuJoCo 3D 窗口（可鼠标交互，关窗口即退出）

用法:
    python view_scene.py [相机名]

默认用模型里预置的 overview 相机（确定性视角）；也可以传 front / side / top。
窗口打开后可在左侧面板 Camera 下拉切到 Free 自由视角。
"""
import os
import sys
import time

import mujoco
import mujoco.viewer

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "factory_station.xml")
CAM_NAME = sys.argv[1] if len(sys.argv) > 1 else "overview"


def main():
    if not os.path.isfile(XML):
        raise SystemExit("找不到 factory_station.xml，请先运行 build_scene.py 生成")
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    if model.ncam == 0:
        raise SystemExit("模型里没有相机")
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, CAM_NAME)
    if cam_id < 0:
        cam_id = 0
        CAM = "相机 0"
    else:
        CAM = CAM_NAME

    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.sync()                      # 先把窗口显示出来
        # 前 2 秒反复压住固定相机（避开 viewer 启动时的自动对准）
        t_end = time.time() + 2.0
        while viewer.is_running() and time.time() < t_end:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = cam_id
            viewer.sync()
            time.sleep(0.05)
        print(f"viewer opened with fixed camera '{CAM}'; close window to exit", flush=True)
        while viewer.is_running():
            viewer.sync()
            time.sleep(0.05)
    print("viewer closed", flush=True)


if __name__ == "__main__":
    main()
