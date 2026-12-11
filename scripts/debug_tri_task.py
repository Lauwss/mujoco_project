# -*- coding: utf-8 -*-
"""诊断脚本: 跟踪单台机械臂抓取-放置全过程的位置与接触情况。"""

import argparse
import os

import numpy as np

from controllers.arm_tasks import CanArm, CerealArm, MilkArm
from ui import RESULTS_DIR, build_env

ARMS = {"cereal": CerealArm, "milk": MilkArm, "can": CanArm}


def trace(env, arm, tag):
    eef = arm.state().eef_pos
    item = env.item_position(arm.item_name)
    d = np.linalg.norm(eef - item)
    print(f"  {tag:<22} eef={np.round(eef, 3)} item={np.round(item, 3)} "
          f"d={d:.3f} grip={np.round(arm.state().gripper_qpos, 3)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("item", choices=list(ARMS), default="cereal", nargs="?")
    parser.add_argument("--steps", type=int, default=0, help="额外推进的步数")
    parser.add_argument("--full", action="store_true", help="跑完整抓取-放置任务")
    parser.add_argument("--belt", type=float, default=0.0, help="传送带速度")
    args = parser.parse_args()

    env = build_env(belt_speed=args.belt, camera_size=240)
    env.reset()
    arm = ARMS[args.item](env)
    print(f"== {arm.name} ==")
    trace(env, arm, "reset")

    if args.full:
        print("== 完整任务 ==")
        print("  drop =", np.round(arm.drop_pose(), 3))
        result = arm.run_task()
        print("  result:", result)
        print("  placed:", env.placed, " in_bin:", env.item_in_bin(arm.item_name))
    else:
        arm.release(6)
        trace(env, arm, "release")

        ok = arm.move_to(arm.approach_pose())
        trace(env, arm, f"approach ok={ok}")

        grasp = arm.grasp_pose()
        ok = arm.follow(arm.approach_pose(), (arm.approach_pose() + grasp) / 2, grasp)
        trace(env, arm, f"descend ok={ok}")

        arm.grasp()
        trace(env, arm, "grasp")

        ok = arm.move_to(arm.approach_pose())
        trace(env, arm, f"lift ok={ok}")

        for _ in range(args.steps):
            arm._step(arm.state().eef_pos, 1.0)
        trace(env, arm, "after extra steps")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    import imageio.v2 as imageio
    for cam in ("cam0", "cam1", "cam2", "top"):
        imageio.imwrite(os.path.join(RESULTS_DIR, f"dbg_{args.item}_{cam}.png"),
                        arm.camera_frame(cam))
    env.close()


if __name__ == "__main__":
    main()
