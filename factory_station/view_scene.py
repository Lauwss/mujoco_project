# -*- coding: utf-8 -*-
"""打开工厂工位场景的 3D 窗口（场景与查看逻辑都在项目里，这里只做本地启动）。

用法:
    python view_scene.py            # 以 overview 机位起步，之后可自由旋转
    python view_scene.py side       # front / side / top / overview 任一机位起步

双击「打开工厂场景.vbs」等价于不带参数运行本文件；启动信息写在同目录
viewer_log.txt。窗口默认是自由视角：左键拖动旋转、滚轮缩放、右键平移。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from scripts.station import view  # noqa: E402

XML = HERE / "factory_station.xml"
LOG = HERE / "viewer_log.txt"


if __name__ == "__main__":
    camera = sys.argv[1] if len(sys.argv) > 1 else "overview"
    view(camera=camera, xml_path=XML, log_path=LOG)
