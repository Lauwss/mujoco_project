# -*- coding: utf-8 -*-
"""俯视相机的模板匹配识别: 输出 {(x, y, z): 类型}。

流程
1. 初始化时用仿真真值把三样物品各抠一张模板图, 存成 png (可复用);
2. 运行时对整张俯视图做归一化互相关匹配 (cv2.matchTemplate);
3. 每类取最高分峰、阈值过滤后, 把像素中心按该类物品的中心高度反投影成世界坐标。
"""

from __future__ import annotations

import os
from typing import Dict, Tuple

import cv2
import numpy as np

from simulation.tri_line_factory import ITEM_SPECS

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")


def _item_half_height(spec) -> float:
    return spec["size"][2] if spec["kind"] == "box" else spec["size"][1]


def _item_footprint(spec) -> Tuple[float, float]:
    """物品俯视的外接矩形 (x, y) 尺寸, 单位米。"""
    if spec["kind"] == "box":
        return spec["size"][0] * 2.0, spec["size"][1] * 2.0
    return spec["size"][0] * 2.0, spec["size"][0] * 2.0


class TemplateMatcher:
    """三物品模板匹配器。"""

    def __init__(self, view, specs=ITEM_SPECS, threshold: float = 0.45, margin_px: int = 4):
        self.view = view
        self.specs = {spec["name"]: spec for spec in specs}
        self.threshold = float(threshold)
        self.margin_px = int(margin_px)
        self.templates: Dict[str, np.ndarray] = {}
        self.sizes: Dict[str, Tuple[int, int]] = {}

    # ------------------------------------------------------------ 模板
    def _patch_shape(self, name: str) -> Tuple[int, int]:
        """按当前相机分辨率算模板的 (宽, 高) 像素。"""
        spec = self.specs[name]
        fx, fy = _item_footprint(spec)
        px = fx / self.view.mm_per_px * 1000.0
        py = fy / self.view.mm_per_px * 1000.0
        w = max(6, int(round(px)) + 2 * self.margin_px)
        h = max(6, int(round(py)) + 2 * self.margin_px)
        return w, h

    def capture(self, env, image=None, save: bool = True) -> None:
        """用真值位置从当前画面里抠模板。"""
        img = self.view.render() if image is None else image
        self.view.refresh()
        for name in self.specs:
            uv = self.view.world_to_pixel(env.item_position(name))
            if uv is None:
                raise RuntimeError(f"{name} 不在俯视相机视野内")
            w, h = self._patch_shape(name)
            cx, cy = int(round(uv[0])), int(round(uv[1]))
            x0, y0 = cx - w // 2, cy - h // 2
            patch = img[y0:y0 + h, x0:x0 + w]
            if patch.shape[:2] != (h, w):
                raise RuntimeError(f"{name} 模板越界, 请检查相机取景")
            self.templates[name] = patch.copy()
            self.sizes[name] = (w, h)
        if save:
            self.save()

    def save(self, directory: str = TEMPLATE_DIR) -> None:
        os.makedirs(directory, exist_ok=True)
        for name, patch in self.templates.items():
            cv2.imwrite(os.path.join(directory, f"{name}.png"),
                        cv2.cvtColor(patch, cv2.COLOR_RGB2BGR))

    def load(self, directory: str = TEMPLATE_DIR) -> bool:
        """从磁盘读模板; 尺寸与当前相机不匹配时返回 False。"""
        ok = True
        for name in self.specs:
            path = os.path.join(directory, f"{name}.png")
            if not os.path.exists(path):
                return False
            patch = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            want = self._patch_shape(name)
            if patch.shape[:2] != (want[1], want[0]):
                ok = False
            self.templates[name] = patch
            self.sizes[name] = (patch.shape[1], patch.shape[0])
        return ok

    # ------------------------------------------------------------ 匹配
    def match(self, image=None, verbose: bool = False):
        """返回 (结果 dict, 明细 list)。

        结果 dict: {(x, y, z): 类型}, 坐标单位米, 保留 4 位小数。
        明细 list: [dict(type=, score=, uv=(u, v), world=(x, y, z)), ...]
        """
        img = self.view.render() if image is None else image
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        detail = []
        for name, patch in self.templates.items():
            pgray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
            if gray.shape[0] < pgray.shape[0] or gray.shape[1] < pgray.shape[1]:
                continue
            corr = cv2.matchTemplate(gray, pgray, cv2.TM_CCOEFF_NORMED)
            _, score, _, loc = cv2.minMaxLoc(corr)
            if score < self.threshold:
                if verbose:
                    print(f"  {name:7s} 未匹配 score={score:.3f}")
                continue
            w, h = self.sizes[name]
            u = loc[0] + w / 2.0
            v = loc[1] + h / 2.0
            z = 0.86 + _item_half_height(self.specs[name])
            world = self.view.pixel_to_world(u, v, z)
            detail.append(dict(type=name, score=float(score), uv=(float(u), float(v)),
                               world=world))
            if verbose:
                print(f"  {name:7s} score={score:.3f} uv=({u:.1f},{v:.1f}) "
                      f"world={np.round(world, 4)}")

        result = {}
        for d in detail:
            key = tuple(np.round(d["world"], 4))
            result[key] = d["type"]
        return result, detail

    # ------------------------------------------------------------ 便捷接口
    def observe(self, image=None, verbose: bool = False):
        """只返回 {(x, y, z): 类型}。"""
        return self.match(image, verbose=verbose)[0]

    def by_type(self, image=None) -> Dict[str, np.ndarray]:
        """按类型取世界坐标, 便于喂给网络 (缺检出的类型返回 None)。"""
        result, _ = self.match(image)
        out = {name: None for name in self.specs}
        for pos, name in result.items():
            out[name] = np.asarray(pos, dtype=float)
        return out
