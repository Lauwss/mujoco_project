# -*- coding: utf-8 -*-
"""一次性脚本: 把三台工位相机摆到各自机械臂右前上方, 斜看本工位。"""
import re

import numpy as np

CAMS = [
    ((-1.02, -0.35, 1.42), (-0.05, -0.90, 0.86)),
    ((-1.02, 0.55, 1.42), (-0.05, 0.00, 0.86)),
    ((-1.02, 1.45, 1.42), (-0.05, 0.90, 0.86)),
]


def xyaxes(pos, target, up=(0.0, 0.0, 1.0)):
    p, t = np.array(pos, float), np.array(target, float)
    f = t - p
    f /= np.linalg.norm(f)
    r = np.cross(f, np.array(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return " ".join("%.4f" % v for v in list(r) + list(u))


def main():
    path = "envs/xmls/tri_line_arena.xml"
    text = open(path, encoding="utf-8").read()
    for i, (pos, target) in enumerate(CAMS):
        replacement = '<camera name="cam%d" pos="%.4f %.4f %.4f" xyaxes="%s"' % (
            i, pos[0], pos[1], pos[2], xyaxes(pos, target))
        text, n = re.subn(r'<camera name="cam%d" pos="[^"]*" xyaxes="[^"]*"' % i,
                          replacement, text)
        print(i, "replaced", n)
    open(path, "w", encoding="utf-8").write(text)
    for line in text.splitlines():
        if 'name="cam' in line:
            print(line.strip())


if __name__ == "__main__":
    main()
