# -*- coding: utf-8 -*-
"""三台机械臂的具体任务实现: 抓 cereal / milk / can, 分别放进自己的盒子。"""
from __future__ import annotations

import numpy as np

from controllers.arm_base import ArmBase


class CerealArm(ArmBase):
    """0 号臂: 传送带上最高的谷物盒 -> 0 号盒。"""

    ITEM_NAME = "cereal"
    BIN_INDEX = 0
    GRASP_OFFSET_Z = 0.030      # 夹在盒子上缘
    LIFT_HEIGHT = 0.17
    DROP_HEIGHT = 0.070

    def __init__(self, env, index: int = 0, camera: str = "cam0"):
        super().__init__(env, index=index, camera=camera)


class MilkArm(ArmBase):
    """1 号臂: 牛奶盒 -> 1 号盒 (盒体矮, 抓取点贴中线)。"""

    ITEM_NAME = "milk"
    BIN_INDEX = 1
    GRASP_OFFSET_Z = 0.012
    LIFT_HEIGHT = 0.16
    DROP_HEIGHT = 0.060

    def __init__(self, env, index: int = 1, camera: str = "cam1"):
        super().__init__(env, index=index, camera=camera)


class CanArm(ArmBase):
    """2 号臂: 易拉罐 -> 2 号盒 (圆柱件, 落点略高避免夹爪擦盒壁)。"""

    ITEM_NAME = "can"
    BIN_INDEX = 2
    GRASP_OFFSET_Z = 0.020
    LIFT_HEIGHT = 0.18
    DROP_HEIGHT = 0.075

    def __init__(self, env, index: int = 2, camera: str = "cam2"):
        super().__init__(env, index=index, camera=camera)

    def drop_pose(self) -> np.ndarray:
        pose = super().drop_pose()
        pose[1] += 0.005
        return pose
