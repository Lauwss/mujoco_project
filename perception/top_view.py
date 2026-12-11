# -*- coding: utf-8 -*-
"""俯视相机的成像模型: 渲染、像素 <-> 世界坐标互转。

相机是针孔模型, 参数全部从 MuJoCo 的 mjModel / mjData 里读, 不写死。
反投影时需要一个平面高度 plane_z —— 物品立在传送带上, 高度已知,
所以这里用"单目 + 已知平面"的方式恢复世界坐标, 精度在毫米级。
"""

from __future__ import annotations

import mujoco as mu
import numpy as np


class TopView:
    """一台朝正下方的针孔相机。"""

    def __init__(self, env, camera: str = "top", size: int = 1024):
        self.env = env
        self.camera = camera
        self.size = int(size)
        self.refresh()

    # ------------------------------------------------------------ 标定
    def refresh(self) -> None:
        """从仿真里重新读相机位姿与内参 (reset 之后必须调用一次)。"""
        model = self.env.sim.model._model
        data = self.env.sim.data._data
        cid = mu.mj_name2id(model, mu.mjtObj.mjOBJ_CAMERA, self.camera)
        self.cam_pos = np.array(data.cam_xpos[cid], dtype=float)
        self.cam_mat = np.array(data.cam_xmat[cid], dtype=float).reshape(3, 3)
        self.fovy = float(np.deg2rad(model.cam_fovy[cid]))
        # 正方形图像, 水平与垂直视场角相同
        self.tan_half = float(np.tan(self.fovy / 2.0))
        self.half_span = self.tan_half * (self.cam_pos[2] - 0.86)  # 带面高度的半视场(米)
        self.mm_per_px = 2.0 * self.half_span / self.size * 1000.0

    # ------------------------------------------------------------ 渲染
    def render(self, depth: bool = False):
        """渲染一帧, 返回 (H, W, 3) uint8, 已经翻正成"左上角为原点"的常规图像坐标。"""
        img = self.env.sim.render(camera_name=self.camera, width=self.size,
                                  height=self.size, depth=depth)
        if isinstance(img, tuple):
            rgb, dep = img
            return np.asarray(rgb)[::-1], np.asarray(dep)[::-1]
        return np.asarray(img)[::-1]

    # ------------------------------------------------------------ 坐标变换
    def pixel_ray(self, u: float, v: float) -> np.ndarray:
        """像素坐标 -> 世界坐标下的单位方向向量。"""
        ndc_x = (u + 0.5) / self.size * 2.0 - 1.0
        ndc_y = 1.0 - (v + 0.5) / self.size * 2.0
        d_cam = np.array([ndc_x * self.tan_half, ndc_y * self.tan_half, -1.0])
        d_world = self.cam_mat @ d_cam
        return d_world / np.linalg.norm(d_world)

    def pixel_to_world(self, u: float, v: float, plane_z: float) -> np.ndarray:
        """像素 + 已知平面高度 -> 世界坐标 (x, y, plane_z)。"""
        d = self.pixel_ray(u, v)
        if abs(d[2]) < 1e-9:
            raise ValueError("该像素的视线与水平面平行")
        t = (plane_z - self.cam_pos[2]) / d[2]
        p = self.cam_pos + t * d
        return np.array([p[0], p[1], plane_z], dtype=float)

    def world_to_pixel(self, point) -> np.ndarray:
        """世界坐标 -> 像素坐标 (u, v); 落在相机后方时返回 None。"""
        d = np.asarray(point, dtype=float).reshape(3) - self.cam_pos
        d_cam = self.cam_mat.T @ d
        if d_cam[2] >= -1e-6:
            return None
        ndc_x = (d_cam[0] / -d_cam[2]) / self.tan_half
        ndc_y = (d_cam[1] / -d_cam[2]) / self.tan_half
        u = (ndc_x + 1.0) / 2.0 * self.size - 0.5
        v = (1.0 - ndc_y) / 2.0 * self.size - 0.5
        return np.array([u, v], dtype=float)
