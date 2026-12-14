"""Assemble the factory arena, robot and objects for MuJoCo."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import Arena
from robosuite.models.tasks import ManipulationTask


XML_PATH = Path(__file__).resolve().parent / "xmls" / "factory_line_arena.xml"
STATION_XML_PATH = Path(__file__).resolve().parent / "xmls" / "factory_station.xml"


class FactoryBinsArena(Arena):
    """Load the factory geometry declared in XML."""

    def __init__(
        self,
        bin1_pos=(0.1, -0.25, 0.8),
        table_full_size=(0.39, 0.49, 0.82),
        table_friction=(1, 0.005, 0.0001),
    ):
        super().__init__(str(XML_PATH))
        self.table_full_size = np.asarray(table_full_size)
        self.table_half_size = self.table_full_size / 2
        self.table_friction = table_friction
        self.bin1_body = self.worldbody.find("./body[@name='bin1']")
        self.bin2_body = self.worldbody.find("./body[@name='bin2']")
        self.table_top_abs = np.asarray(bin1_pos)


def load_factory_model(env):
    """Assemble a PickPlaceCan model with the factory arena for this instance."""
    # PickPlace._load_model hard-codes BinsArena. Reuse the robot-loading
    # step beneath it and supply the factory arena explicitly.
    ManipulationEnv._load_model(env)
    robot = env.robots[0].robot_model
    robot.set_base_xpos(robot.base_xpos_offset["bins"])

    arena = FactoryBinsArena(env.bin1_pos, env.table_full_size, env.table_friction)
    arena.set_origin([0, 0, 0])
    env.bin_size = arena.table_full_size
    env.visual_objects = []
    env._construct_objects()
    env.model = ManipulationTask(
        mujoco_arena=arena,
        mujoco_robots=[robot.robot_model for robot in env.robots],
        mujoco_objects=env.objects,
    )
    env._get_placement_initializer()


class FactoryStationArena(Arena):
    """Load the static station layout used as the multi-arm reference scene.

    The scene has a 6.0 m conveyor, an infeed chute, an outlet basket, three
    sorting tables and a background shelf, and ships its own cameras
    (front / side / top / overview). It contains no robot and no object; the
    arms are added by ``build_station_model`` below.
    """

    def __init__(self):
        super().__init__(str(STATION_XML_PATH))


# 工位场景里三张分拣桌的位置；机械臂装在每张桌子另一侧（项目坐标 x 负向）的
# 0.4 m 高基座台面上，台面几何在 envs/xmls/factory_station.xml 的 arm_pedestal_*
STATION_TABLE_XS = (-1.00, 0.92, 2.84)
STATION_TABLE_Y = 0.64
STATION_ARM_X_OFFSET = -0.62
STATION_ARM_BASE_HEIGHT = 0.40
STATION_CAMERAS = ("front", "side", "top", "overview")


def station_arm_positions():
    """每张分拣桌另一侧的机械臂基座位置（坐在 0.4 m 台面上）。"""
    return [
        (x + STATION_ARM_X_OFFSET, STATION_TABLE_Y, STATION_ARM_BASE_HEIGHT)
        for x in STATION_TABLE_XS
    ]


def _station_geom_materials():
    """原始工位 XML 里每个 geom 用的材质名，用来修复 robosuite 合并后的丢失。"""
    root = ElementTree.parse(str(STATION_XML_PATH)).getroot()
    return {
        geom.get("name"): geom.get("material")
        for geom in root.iter("geom")
        if geom.get("name") and geom.get("material")
    }


def _repair_merged_xml(xml_text):
    """修复 robosuite 合并时对工位场景做的两处改动。

    ``Arena`` 会把 group 0 的 geom 统一刷成碰撞色并丢掉材质引用，而合并进
    来的机器人 XML 用 ``angle="radian"`` 会覆盖场景的 ``angle="degree"``。
    这里把材质名还原、把角度单位改回 degree（机器人模型本身不含 euler）。
    """
    root = ElementTree.fromstring(xml_text)
    root.set("model", "factory_station")
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("angle", "degree")
    # robosuite 的 Arena 会加两个 mocap 目标球（给它的 viewer UI 用的），
    # 这个场景里没用，去掉免得画面里多出标记物
    worldbody = root.find("worldbody")
    if worldbody is not None:
        for body in list(worldbody):
            if body.tag == "body" and body.get("mocap") is not None:
                worldbody.remove(body)
    materials = _station_geom_materials()
    for geom in root.iter("geom"):
        name = geom.get("name")
        if name in materials:
            geom.set("material", materials[name])
            geom.attrib.pop("rgba", None)
    return ElementTree.tostring(root, encoding="unicode")


def build_station_model():
    """把工位场景和三台 Panda 装成一个可直接渲染的 MjModel。

    机械臂坐在每张分拣桌另一侧的 0.4 m 台面上，默认朝 +x（即朝向自己的桌子）。
    """
    import mujoco
    from robosuite.models.robots import Panda

    arena = FactoryStationArena()
    robots = []
    for index, position in enumerate(station_arm_positions()):
        robot = Panda(idn=index)
        robot.set_base_xpos(position)
        robots.append(robot)

    task = ManipulationTask(mujoco_arena=arena, mujoco_robots=robots, mujoco_objects=[])
    return mujoco.MjModel.from_xml_string(_repair_merged_xml(task.get_xml()))
