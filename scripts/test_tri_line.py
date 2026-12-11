# -*- coding: utf-8 -*-
"""三臂分拣线验收: 三台机械臂各抓自己的物品放进自己的盒子。"""
import argparse
import os
import sys
import time

import numpy as np

from controllers.arm_tasks import CanArm, CerealArm, MilkArm
from ui import build_env

PASS = "[PASS]"
FAIL = "[FAIL]"


def main():
    parser = argparse.ArgumentParser(description="三臂分拣线验收")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--belt-speed", type=float, default=0.03)
    args = parser.parse_args()

    env = build_env(belt_speed=args.belt_speed)
    env.reset()
    arms = [CerealArm(env, 0), MilkArm(env, 1), CanArm(env, 2)]

    ok_all = True
    for ep in range(args.episodes):
        print(f"\n=== 回合 {ep + 1}/{args.episodes} (带速 {args.belt_speed} m/s) ===")
        start = time.time()
        for arm in arms:
            result = arm.run_task()
            flag = PASS if result["ok"] else FAIL
            ok_all &= bool(result["ok"])
            print(f"{flag} {arm.name:>12} 物品={result['item']:<7} 盒子={result['bin']} "
                  f"终点={result.get('item_final')}")
        placed = [bool(p) for p in env.placed]
        print(f"归位: cereal={placed[0]} milk={placed[1]} can={placed[2]}  "
              f"漏抓={env.miss_count} 补料={env.fed_count}  用时={time.time() - start:.1f}s")

    print()
    print("三臂分拣线验收" + ("通过" if ok_all else "未通过"))
    env.close()
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
