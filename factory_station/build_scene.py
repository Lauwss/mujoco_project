# -*- coding: utf-8 -*-
"""重新生成 factory_station.xml（场景尺寸参数在 envs/station_scene.py 顶部）。

用法:
    python build_scene.py [输出路径]

默认重建本文件夹下的 factory_station.xml；不传路径时同时打印编译信息。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from envs.station_scene import main as build_main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(build_main(sys.argv[1:]))
