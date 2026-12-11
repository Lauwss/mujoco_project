# -*- coding: utf-8 -*-
"""校验俯视相机 + 模板匹配: 与仿真真值对比, 输出误差与调试图。"""

from __future__ import annotations

import os

import cv2
import numpy as np

from perception import TemplateMatcher, TopView
from simulation.tri_line_factory import ITEM_SPECS
from ui import RESULTS_DIR, build_env


def draw(img, detail, truth, view):
    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for d in detail:
        u, v = d["uv"]
        w, h = 26, 26
        cv2.rectangle(out, (int(u - w / 2), int(v - h / 2)),
                      (int(u + w / 2), int(v + h / 2)), (0, 255, 0), 1)
        cv2.putText(out, f"{d['type']} {d['score']:.2f}", (int(u) + 8, int(v) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
    for name, p in truth.items():
        uv = view.world_to_pixel(p)
        if uv is not None:
            cv2.drawMarker(out, (int(uv[0]), int(uv[1])), (0, 0, 255),
                           cv2.MARKER_CROSS, 10, 1)
    return out


def evaluate(env, view, matcher, tag):
    img = view.render()
    result, detail = matcher.match(img)
    truth = {spec["name"]: env.item_position(spec["name"]) for spec in ITEM_SPECS}
    print(f"\n=== {tag} ===")
    worst = 0.0
    for name, p in truth.items():
        hit = [d for d in detail if d["type"] == name]
        if not hit:
            print(f"  {name:7s} 未检出 (真值 {np.round(p, 4)})")
            worst = max(worst, 1.0)
            continue
        est, score = hit[0]["world"], hit[0]["score"]
        err = float(np.linalg.norm(est[:2] - p[:2]))
        worst = max(worst, err)
        print(f"  {name:7s} score={score:.3f} 真值={np.round(p, 4)} "
              f"估计={np.round(est, 4)} xy 误差={err*1000:.1f} mm")
    print("  结果:", {tuple(np.round(k, 4)): v for k, v in result.items()})
    return img, detail, truth, worst


def main(size=1024):
    env = build_env(belt_speed=0.03, camera_size=size)
    env.reset()
    view = TopView(env, "top", size)
    matcher = TemplateMatcher(view, ITEM_SPECS)

    print(f"相机: 视角 {np.rad2deg(view.fovy):.1f}°, 带面半视场 {view.half_span*1000:.0f} mm, "
          f"{view.mm_per_px:.2f} mm/px")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    img0 = view.render()
    matcher.capture(env, image=img0)
    print("模板尺寸:", {k: v for k, v in matcher.sizes.items()})
    cmd = np.zeros(env.action_dim)

    img, detail, truth, worst0 = evaluate(env, view, matcher, "静态 (模板来源帧)")

    # 让传送带走一段, 物品移位后重新识别
    for _ in range(60):
        env.step(cmd)
    img, detail, truth, worst1 = evaluate(env, view, matcher, "传送带移动 60 步 (~9 cm)")

    # 再走一段
    for _ in range(120):
        env.step(cmd)
    img, detail, truth, worst2 = evaluate(env, view, matcher, "再移动 120 步 (~18 cm)")

    dbg = draw(img, detail, truth, view)
    path = os.path.join(RESULTS_DIR, "top_match.png")
    cv2.imwrite(path, dbg)
    cv2.imwrite(os.path.join(RESULTS_DIR, "top_raw.png"),
                cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    print("\n调试图:", path)

    worst = max(worst0, worst1, worst2)
    print(f"\n最大 xy 误差 {worst*1000:.1f} mm")
    print("结论:", "通过" if worst < 0.02 else "需调整")
    env.close()


if __name__ == "__main__":
    main()
