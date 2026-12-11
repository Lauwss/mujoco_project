# -*- coding: utf-8 -*-
"""把场景渲染成四张预览图，输出到 results/

用法:
    python render_views.py
"""
import os

import imageio
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
XML = os.path.join(HERE, "factory_station.xml")
OUT_DIR = os.path.join(HERE, "results")
VIEWS = ("front", "side", "top", "overview")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"compile OK: nbody={model.nbody} ngeom={model.ngeom} ncam={model.ncam} ntex={model.ntex}")

    renderer = mujoco.Renderer(model, 960, 1280)   # 高 960 x 宽 1280
    for cam in VIEWS:
        renderer.update_scene(data, camera=cam)
        path = os.path.join(OUT_DIR, f"{cam}.png")
        imageio.imwrite(path, renderer.render())
        print("saved", path)
    renderer.close()


if __name__ == "__main__":
    main()
