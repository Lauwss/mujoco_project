# -*- coding: utf-8 -*-
"""纯状态反馈的"视觉伺服专家", 用来替代固定序列脚本生成多样数据。

与 controllers/arm_tasks.py 里的序列式专家不同, 这里的每一步只依赖当前
状态 (末端位置、物品位置、盒位置、是否已夹住), 因此在任意状态给任意
初始位姿下都能给出合理动作, 适合做 BC 的数据源和 DAgger 的 oracle。

阶段 (全部由状态推断, 不需要外部计时):
    1. 未夹住 + 距物品较远   -> 飞向物品上方, 夹爪张开
    2. 未夹住 + 已在物品上方 -> 垂直下压到物品中心, 夹爪张开
    3. 未夹住 + 已在物品中心 -> 保持位置并闭合夹爪
    4. 已夹住 + 不在盒上方   -> 飞向盒子上方, 夹爪保持闭合
    5. 已夹住 + 已在盒上方   -> 下放到盒底 + DROP_HEIGHT, 然后张开
"""

from __future__ import annotations

import numpy as np


class ServoExpert:
    def __init__(self, env, arm, above=0.12, grasp_tol=0.018,
                 bin_above=0.15, drop_height=0.06, close_steps=6):
        self.env = env
        self.arm = arm
        self.above = float(above)
        self.grasp_tol = float(grasp_tol)
        self.bin_above = float(bin_above)
        self.drop_height = float(drop_height)
        self.close_steps = int(close_steps)
        self._closing = 0
        self.done = False

    # ------------------------------------------------------------ 状态
    def _holding(self, eef, item) -> bool:
        q = self.arm.state().gripper_qpos
        return bool(np.linalg.norm(item - eef) < 0.13 and float(np.sum(np.abs(q))) < 0.07)

    def act(self):
        """推进一步, 返回 (target, gripper)。"""
        state = self.arm.state()
        eef = state.eef_pos
        item = np.asarray(self.env.item_position(self.arm.item_name), dtype=float)
        bin_pos = np.asarray(self.env.bin_position(self.arm.bin_index), dtype=float)
        holding = self._holding(eef, item)

        if not holding:
            # 单段视觉伺服: 始终朝"物品中心正上方一点点"飞, 靠近就闭合夹爪,
            # 避免高度分级判定在物品被碰动后互相打架。
            target = item + np.array([0.0, 0.0, self.above])
            dist = float(np.linalg.norm(eef - item))
            if dist > 0.06:
                self._closing = 0
                return target, -1.0
            self._closing += 1
            return target, +1.0

        # 已夹住: 送到盒子上方, 再下放
        target_above = bin_pos + np.array([0.0, 0.0, self.bin_above])
        drop = bin_pos + np.array([0.0, 0.0, self.drop_height])
        if np.linalg.norm(eef - target_above) > 0.05:
            return target_above, +1.0
        if np.linalg.norm(eef - drop) > 0.035:
            return drop, +1.0
        return drop, -1.0

    def step(self) -> bool:
        target, grip = self.act()
        self.arm._step(target, grip)
        if self.env.item_in_bin(self.arm.item_name):
            self.done = True
        return self.done

    def run(self, max_steps=250) -> bool:
        for _ in range(int(max_steps)):
            if self.step():
                return True
        return self.env.item_in_bin(self.arm.item_name)
