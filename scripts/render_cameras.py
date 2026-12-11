# -*- coding: utf-8 -*-
"""渲染三台工位相机 + 俯视相机的画面, 输出到 results/ 供检查。"""
import os

import numpy as np

from ui import RESULTS_DIR, build_env

CAMS = ("cam0", "cam1", "cam2", "top")


def main(size=320):
    import imageio.v2 as imageio

    os.makedirs(RESULTS_DIR, exist_ok=True)
    env = build_env(belt_speed=0.0, camera_size=size)
    env.reset()
    obs = env._get_observations(force_update=True)

    frames = []
    for cam in CAMS:
        img = np.asarray(obs[f"{cam}_image"])[::-1]
        imageio.imwrite(os.path.join(RESULTS_DIR, f"view_{cam}.png"), img)
        frames.append(img)

    strip = np.concatenate(frames, axis=1)
    imageio.imwrite(os.path.join(RESULTS_DIR, "view_all.png"), strip)
    print("已保存", os.path.join(RESULTS_DIR, "view_all.png"), strip.shape)
    env.close()


if __name__ == "__main__":
    main()
