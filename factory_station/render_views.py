# -*- coding: utf-8 -*-
"""把工厂工位场景渲染成四张预览图，输出到 results/

用法:
    python render_views.py
"""

import sys
from pathlib import Path

import imageio
import mujoco

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from envs.station_scene import STATION_XML, VIEWS, load_model  # noqa: E402

OUT_DIR = HERE / "results"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model(STATION_XML)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"compile OK: nbody={model.nbody} ngeom={model.ngeom} ncam={model.ncam} ntex={model.ntex}")

    renderer = mujoco.Renderer(model, 960, 1280)   # 高 960 x 宽 1280
    for cam in VIEWS:
        renderer.update_scene(data, camera=cam)
        path = OUT_DIR / f"{cam}.png"
        imageio.imwrite(path, renderer.render())
        print("saved", path)
    renderer.close()


if __name__ == "__main__":
    main()
