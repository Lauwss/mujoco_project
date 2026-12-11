# -*- coding: utf-8 -*-
"""用训练好的策略网络直接控制三条机械臂。

用法:
    python scripts/run_nn_policy.py                       # 用真值物体位置闭环
    python scripts/run_nn_policy.py --perception          # 用 top 相机 + 模板匹配的识别结果
    python scripts/run_nn_policy.py --episodes 3 --max-steps 300

控制回路就是三步:
    state = arm.neural_observation(item_pos)   # 17 维
    action = policy(state)                     # 7 维, 直接就是 env.step 的动作
    env.step(action)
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
from perception import TemplateMatcher, TopView  # noqa: E402
from policies.grasp_shield import GraspShield  # noqa: E402
from policies.nn_policy import BCPolicy  # noqa: E402
from simulation.tri_line_factory import TriLinePickPlace  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")
ARM_CLASSES = (CerealArm, MilkArm, CanArm)


def build_env(belt_speed=0.03, camera_size=640):
    return TriLinePickPlace(
        belt_speed=belt_speed,
        control_freq=20,
        use_camera_obs=True,
        camera_names=["top"],
        camera_heights=camera_size,
        camera_widths=camera_size,
        ignore_done=True,
    )


def run_episode(env, arms, policy, matcher=None, max_steps=300, verbose=True,
                action_scale=1.0):
    env.reset()
    shields = {arm.index: GraspShield() for arm in arms}
    for arm in arms:
        arm.sync(env._get_observations(force_update=True))
    start = time.time()
    done_step = {}
    for step in range(max_steps):
        full = np.zeros(env.action_dim, dtype=float)
        item_pos = {}
        if matcher is not None:
            result = matcher.observe(env)
            for arm in arms:
                item_pos[arm.index] = matcher.by_type(arm.item_name, result)
        for arm in arms:
            if env.item_in_bin(arm.item_name):
                continue
            state = arm.neural_observation(item_pos.get(arm.index))
            act = policy.predict(state)
            if float(state[20]) > 0.5:
                # 已经夹住: 投放段交给带限幅的闭环控制器直接飞盒子,
                # 网络只负责"什么时候抓、怎么接近", 免得运输途中掉件
                eef = arm.state().eef_pos
                bin_pos = eef + np.asarray(state[12:15], dtype=float)
                placed = float(state[18]) > 0.5
                target = bin_pos if placed else bin_pos + np.array([0.0, 0.0, 0.16])
                act = arm._action(target, 1.0)
            else:
                act = shields[arm.index](state, act)
                # 大范围接近时用满速；贴近物品的最后几厘米降速，避免一步跨过
                # 目标点来回振荡、把物品顶走。
                dist = float(np.linalg.norm(state[9:12]))
                scale = action_scale if dist > 0.08 else action_scale * 0.5
                act[:3] *= scale
            full[7 * arm.index:7 * arm.index + 7] = act
        obs, _, _, _ = env.step(full)
        for arm in arms:
            arm.sync(obs)
        for arm in arms:
            if arm.index not in done_step and env.item_in_bin(arm.item_name):
                done_step[arm.index] = step + 1
                if verbose:
                    print(f"  {arm.name}: 第 {step + 1} 步把 {arm.item_name} 送进盒 {arm.bin_index}")
        if len(done_step) == len(arms):
            break
    if verbose:
        for arm in arms:
            if arm.index not in done_step:
                print(f"  {arm.name}: {max_steps} 步内未完成, 物品位置 "
                      f"{np.round(env.item_position(arm.item_name), 3)}")
    # 用实时几何判定覆盖 env.placed: 该字段只在内部核对时更新,
    # 回合中途可能还是 False, 统计要以"物品此刻真的在盒内"为准
    placed = [bool(env.item_in_bin(arm.item_name)) for arm in arms]
    return placed, time.time() - start


def main():
    parser = argparse.ArgumentParser(description="策略网络闭环控制")
    parser.add_argument("--model", default=os.path.join(DATA_DIR, "bc_policy.pt"))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--belt-speed", type=float, default=0.03)
    parser.add_argument("--perception", action="store_true",
                        help="用 top 相机 + 模板匹配的位置, 而不是仿真真值")
    parser.add_argument("--camera-size", type=int, default=640)
    parser.add_argument("--action-scale", type=float, default=1.0,
                        help="远离目标时的动作缩放; 贴近物品时再减半")
    args = parser.parse_args()

    policy = BCPolicy.load(args.model)
    env = build_env(args.belt_speed, args.camera_size)
    env.reset()
    arms = [cls(env, i) for i, cls in enumerate(ARM_CLASSES)]

    matcher = None
    if args.perception:
        matcher = TemplateMatcher(TopView(env, "top", args.camera_size))
        matcher.load(os.path.join(ROOT, "perception", "templates"))
        print("感知: top 相机 + 模板匹配")

    ok_total = 0
    try:
        for ep in range(1, args.episodes + 1):
            placed, dt = run_episode(env, arms, policy, matcher, args.max_steps,
                                     action_scale=args.action_scale)
            ok = all(placed)
            ok_total += int(ok)
            print(f"回合 {ep}/{args.episodes}: {'全部归位' if ok else '未完成'} {placed} 用时 {dt:.1f}s")
    finally:
        env.close()
    print(f"成功率: {ok_total}/{args.episodes}")


if __name__ == "__main__":
    main()
