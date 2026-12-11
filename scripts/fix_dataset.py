# -*- coding: utf-8 -*-
"""就地修正数据集里与"是否已夹住"相关的三列, 避免重跑仿真。

状态布局 (21 维):
    s[0:3]   eef_pos
    s[9:12]  item - eef      -> item = s[0:3] + s[9:12]
    s[12:15] bin  - eef      -> bin  = s[0:3] + s[12:15]
    s[15:18] goal - eef
    s[18]    placed
    s[20]    holding

新判据: 物品被抬离带面 (item_z > 0.95) 且距末端 < 16 cm 视为已夹住。
"""

from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from policies.nn_policy import load_dataset, save_dataset  # noqa: E402

GRASP_APPROACH_Z = 0.16
BIN_APPROACH_Z = 0.15


def fix(path):
    states, actions, episodes, arms, meta = load_dataset(path)
    s = np.array(states, dtype=np.float32, copy=True)
    eef = s[:, 0:3]
    item = eef + s[:, 9:12]
    binp = eef + s[:, 12:15]
    placed = s[:, 18]
    d = np.linalg.norm(item - eef, axis=1)
    holding = ((item[:, 2] > 0.95) & (d < 0.16)).astype(np.float32)

    goal = np.where(holding[:, None] > 0.5,
                    binp + np.array([0.0, 0.0, BIN_APPROACH_Z], dtype=np.float32),
                    item + np.array([0.0, 0.0, GRASP_APPROACH_Z], dtype=np.float32))
    goal = np.where(placed[:, None] > 0.5, binp, goal)
    s[:, 15:18] = goal - eef
    s[:, 20] = holding
    save_dataset(path, s, actions, episodes, arms, meta)
    print(f"修正 {path}: holding=1 的比例 {holding.mean():.2%}, 样本 {len(s)}")


if __name__ == "__main__":
    fix(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "bc_dataset.npz"))
