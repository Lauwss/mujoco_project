# -*- coding: utf-8 -*-
"""采集行为克隆数据集: 专家 (规则控制器) 跑三臂分拣, 逐步记录 (状态, 动作)。

用法:
    python scripts/collect_dataset.py --episodes 6
输出:
    data/bc_dataset.npz    states (N,17) / actions (N,7) / episodes / arms / meta
    data/bc_dataset.csv    同上, 便于直接查看或喂给别的框架
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from controllers.arm_tasks import CanArm, CerealArm, MilkArm  # noqa: E402
from controllers.servo_expert import ServoExpert  # noqa: E402
from policies.nn_policy import save_dataset  # noqa: E402
from simulation.tri_line_factory import (  # noqa: E402
    BELT_CENTER_X, ITEM_SPECS, TriLinePickPlace,
)

DATA_DIR = os.path.join(ROOT, "data")
ARM_CLASSES = (CerealArm, MilkArm, CanArm)


def build_env(belt_speed=0.03):
    return TriLinePickPlace(
        belt_speed=belt_speed,
        control_freq=20,
        use_camera_obs=False,
        ignore_done=True,
    )


def randomize_items(env, rng, span=0.20):
    """每回合把三样物品沿带子随机错开, 让数据覆盖不同抓取时机。"""
    for i, spec in enumerate(ITEM_SPECS):
        y = spec["init_y"] + rng.uniform(-span, span)
        env._place_item(i, [BELT_CENTER_X, y, env._item_belt_line(i)])


def jitter_arms(env, rng, steps=8, scale=0.45):
    """每回合给三条臂加随机小动作, 让初始位姿不固定 (避免网络把 eef_pos 当计时器)。"""
    for _ in range(steps):
        env.step(rng.uniform(-scale, scale, size=env.action_dim))


def main():
    parser = argparse.ArgumentParser(description="采集 BC 数据集")
    parser.add_argument("--episodes", type=int, default=6)
    parser.add_argument("--noise", type=float, default=0.004, help="物品位置噪声 (m), 模拟视觉误差")
    parser.add_argument("--out", default=os.path.join(DATA_DIR, "bc_dataset.npz"))
    args = parser.parse_args()

    env = build_env()
    env.reset()
    arms = [cls(env, i) for i, cls in enumerate(ARM_CLASSES)]

    states, actions, episodes, arm_ids = [], [], [], []
    rng = np.random.default_rng(0)
    start = time.time()
    try:
        for ep in range(args.episodes):
            env.reset()
            randomize_items(env, rng)
            jitter_arms(env, rng)
            for arm in arms:
                arm.trace = []
                ok = arm.run_task()
                trace = arm.trace
                arm.trace = None
                for s, a in trace:
                    # 给物品位置加噪声, 让策略对模板匹配的毫米级误差不敏感
                    s = s.copy()
                    s[9:12] += np.random.normal(0.0, args.noise, size=3).astype(np.float32)
                    states.append(s)
                    actions.append(a)
                    episodes.append(ep)
                    arm_ids.append(arm.index)
                print(f"  回合 {ep + 1}/{args.episodes} {arm.name}: {'成功' if ok else '失败'} "
                      f"样本 {len(trace)}")
            print(f"回合 {ep + 1} 累计样本 {len(states)}")
    finally:
        env.close()

    meta = {
        "episodes": args.episodes,
        "noise": args.noise,
        "belt_speed": env.belt_speed if hasattr(env, "belt_speed") else None,
        "control_freq": 20,
        "state_dim": int(np.asarray(states).shape[1]),
        "action_dim": int(np.asarray(actions).shape[1]),
        "note": "state 见 policies/nn_policy.py 文件头说明",
    }
    save_dataset(args.out, states, actions, episodes, arm_ids, meta)
    print(f"数据集: {args.out}  样本 {len(states)}  "
          f"状态 {np.asarray(states).shape}  动作 {np.asarray(actions).shape}")
    print(f"耗时 {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
