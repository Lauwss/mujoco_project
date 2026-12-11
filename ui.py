# -*- coding: utf-8 -*-
"""三臂分拣线界面: 单个俯视相机 + 模板匹配识别 + 机械臂控制。

界面左侧是 top 相机的实时画面 (叠加模板匹配框), 右侧显示识别结果
(键 = 物品世界坐标中心, 值 = 物品类型) 与控制按钮。
"""

from __future__ import annotations

import argparse
import os
import threading
import time

import numpy as np

from controllers.arm_tasks import CanArm, CerealArm, MilkArm
from perception import TemplateMatcher, TopView
from simulation.tri_line_factory import ITEM_SPECS, TriLinePickPlace

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "results")
CAMERA = "top"
ITEM_NAMES = tuple(spec["name"] for spec in ITEM_SPECS)


def build_env(belt_speed=0.03, camera_size=640):
    return TriLinePickPlace(
        belt_speed=belt_speed,
        control_freq=20,
        use_camera_obs=True,
        camera_names=[CAMERA],
        camera_heights=camera_size,
        camera_widths=camera_size,
        ignore_done=True,
    )


def draw_matches(img, detail):
    """把匹配结果画到图像上 (绿色框 + 类型分值)。"""
    import cv2

    out = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    for d in detail:
        u, v = d["uv"]
        s = 14
        cv2.rectangle(out, (int(u - s), int(v - s)), (int(u + s), int(v + s)), (0, 220, 0), 1)
        cv2.putText(out, f"{d['type']} {d['score']:.2f}", (int(u) + s + 2, int(v)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 220, 0), 1, cv2.LINE_AA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


class TriLineApp:
    """Tkinter 界面 + 后台任务线程。"""

    TICK_MS = 160

    def __init__(self, env, arms, camera_size=640):
        import tkinter as tk
        from PIL import Image, ImageTk

        self.tk = tk
        self.Image = Image
        self.ImageTk = ImageTk
        self.env = env
        self.arms = arms
        self.camera_size = camera_size
        self.lock = threading.Lock()
        self.running = True
        self.paused = False
        self.busy = False
        self._photo = None

        self.view = TopView(env, CAMERA, camera_size)
        self.matcher = TemplateMatcher(self.view, ITEM_SPECS)
        if not self.matcher.load():
            self.matcher.capture(env)

        root = tk.Tk()
        root.title("三臂分拣线 - 俯视相机 / 模板匹配 / 三臂")
        root.geometry(f"{camera_size + 620}x{camera_size + 250}")
        self.root = root

        body = tk.Frame(root)
        body.pack(padx=8, pady=8, fill="both", expand=True)

        left = tk.LabelFrame(body, text=f"相机 {CAMERA} · 模板匹配")
        left.pack(side="left", padx=(0, 8))
        blank = Image.new("RGB", (camera_size, camera_size), (28, 28, 28))
        self._photo = ImageTk.PhotoImage(blank)
        self.video = tk.Label(left, image=self._photo, bd=0, bg="#1c1c1c")
        self.video.pack()

        right = tk.Frame(body)
        right.pack(side="left", fill="both", expand=True)

        panel = tk.LabelFrame(right, text="控制")
        panel.pack(fill="x", pady=(0, 6))
        for i, arm in enumerate(self.arms):
            tk.Button(panel, text=f"{arm.name}: 抓取并放置",
                      command=lambda a=arm: self.run_arm(a)).grid(
                row=i, column=0, padx=6, pady=3, sticky="we")
        tk.Button(panel, text="三臂全自动", command=self.run_all).grid(
            row=0, column=1, padx=6, pady=3, sticky="we")
        tk.Button(panel, text="暂停/继续传送带", command=self.toggle_pause).grid(
            row=1, column=1, padx=6, pady=3, sticky="we")
        tk.Button(panel, text="重置场景", command=self.reset).grid(
            row=2, column=1, padx=6, pady=3, sticky="we")

        detect = tk.LabelFrame(right, text="模板匹配结果  {(x, y, z): 类型}")
        detect.pack(fill="both", expand=True)
        self.detect_text = tk.StringVar(value="等待识别 ...")
        tk.Label(detect, textvariable=self.detect_text, justify="left", anchor="nw",
                 font=("Consolas", 10), wraplength=300).pack(fill="both", expand=True,
                                                              padx=6, pady=6)

        self.status = tk.StringVar(value="就绪")
        tk.Label(root, textvariable=self.status, anchor="w").pack(fill="x", padx=10, pady=(0, 8))

        root.protocol("WM_DELETE_WINDOW", self.close)
        self._step_belt()
        self._refresh_view()
        root.after(self.TICK_MS, self.tick)

    # -------------------------------------------------------------- 主循环
    def tick(self):
        if not self.running:
            return
        if not self.paused and not self.busy:
            self._step_belt()
            self._refresh_view()
        self._update_status()
        self.root.after(self.TICK_MS, self.tick)

    def _step_belt(self):
        with self.lock:
            self.env.step(np.zeros(self.env.action_dim))

    def _refresh_view(self):
        with self.lock:
            obs = self.env._get_observations(force_update=True)
            img = np.asarray(obs[f"{CAMERA}_image"])[::-1]
        result, detail = self.matcher.match(img)
        drawn = draw_matches(img, detail)
        photo = self.ImageTk.PhotoImage(self.Image.fromarray(drawn))
        self._photo = photo
        self.video.configure(image=photo)
        if result:
            lines = [f"{(k[0], k[1], k[2])}: '{v}'" for k, v in result.items()]
            self.detect_text.set("\n".join(lines))
        else:
            self.detect_text.set("未检出物品")

    def _update_status(self):
        placed = self.env.placed
        text = ("物品归位: " + "  ".join(
            f"{name}={'✓' if p else '·'}" for name, p in zip(ITEM_NAMES, placed))
            + f"   漏抓 {self.env.miss_count}   已补料 {self.env.fed_count}")
        if self.busy:
            text += "   [机械臂执行中]"
        self.status.set(text)

    # -------------------------------------------------------------- 动作
    def _run_async(self, fn, label):
        if self.busy:
            self.status.set("机械臂正在执行, 请稍候")
            return
        self.busy = True
        self.status.set(f"{label} ...")

        def worker():
            try:
                with self.lock:
                    result = fn()
                self.status.set(f"{label} 完成: {result}")
            except Exception as exc:          # noqa: BLE001 - 界面上要显示原因
                self.status.set(f"{label} 失败: {exc}")
            finally:
                self.busy = False

        threading.Thread(target=worker, daemon=True).start()

    def run_arm(self, arm):
        self._run_async(arm.run_task, arm.name)

    def run_all(self):
        def all_tasks():
            out = [arm.run_task() for arm in self.arms]
            return ", ".join(f"{r['arm']}={'ok' if r['ok'] else 'fail'}" for r in out)

        self._run_async(all_tasks, "三臂全自动")

    def toggle_pause(self):
        self.paused = not self.paused

    def reset(self):
        if self.busy:
            return

        def do_reset():
            with self.lock:
                self.env.reset()
                for arm in self.arms:
                    arm._refresh()
                self.view.refresh()
            return "已重置"

        self._run_async(do_reset, "重置")

    def close(self):
        self.running = False
        try:
            with self.lock:
                self.env.close()
        finally:
            self.root.destroy()


def headless(arms, episodes=1):
    """无窗口验收: 三臂各跑一次任务, 保存俯视图与识别结果。"""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    import imageio.v2 as imageio

    env = arms[0].env
    view = TopView(env, CAMERA, 640)
    matcher = TemplateMatcher(view, ITEM_SPECS)
    if not matcher.load():
        matcher.capture(env)

    for ep in range(episodes):
        for arm in arms:
            result = arm.run_task()
            print(f"[ep{ep}] {arm.name:>12} -> {result}")
        img = view.render()
        det = matcher.observe(img, verbose=True)
        print(f"[ep{ep}] 模板匹配: {det}")
        imageio.imwrite(os.path.join(RESULTS_DIR, f"ui_{CAMERA}.png"), img)
    placed = [bool(p) for p in env.placed]
    print("归位状态:", {n: bool(p) for n, p in zip(ITEM_NAMES, placed)})


def main():
    parser = argparse.ArgumentParser(description="三臂分拣线界面")
    parser.add_argument("--headless", action="store_true", help="无窗口跑一次验收")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--camera-size", type=int, default=640)
    parser.add_argument("--auto", action="store_true", help="启动后自动执行一次三臂任务")
    args = parser.parse_args()

    env = build_env(camera_size=args.camera_size)
    env.reset()
    arms = [CerealArm(env, 0), MilkArm(env, 1), CanArm(env, 2)]

    if args.headless:
        start = time.time()
        headless(arms, args.episodes)
        print(f"耗时 {time.time() - start:.1f}s")
        env.close()
        return

    app = TriLineApp(env, arms, camera_size=args.camera_size)
    if args.auto:
        app.root.after(2500, app.run_all)
    app.root.mainloop()


if __name__ == "__main__":
    main()
