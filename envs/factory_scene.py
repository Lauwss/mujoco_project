"""Assemble the factory arena, robot and objects for MuJoCo."""

from pathlib import Path

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import Arena
from robosuite.models.tasks import ManipulationTask


XML_PATH = Path(__file__).resolve().parent / "xmls" / "factory_line_arena.xml"
STATION_XML_PATH = Path(__file__).resolve().parent / "xmls" / "factory_station.xml"


class FactoryBinsArena(Arena):
    """Load the factory or factory-station geometry declared in XML."""

    def __init__(
        self,
        bin1_pos=(0.1, -0.25, 0.8),
        table_full_size=(0.39, 0.49, 0.82),
        table_friction=(1, 0.005, 0.0001),
        *,
        xml_path=XML_PATH,
    ):
        self.xml_path = Path(xml_path)
        super().__init__(str(self.xml_path))
        self.table_full_size = np.asarray(table_full_size)
        self.table_half_size = self.table_full_size / 2
        self.table_friction = table_friction
        self.bin1_body = self.worldbody.find("./body[@name='bin1']")
        self.bin2_body = self.worldbody.find("./body[@name='bin2']")
        self.bin3_body = self.worldbody.find("./body[@name='bin3']")
        self.table_top_abs = np.asarray(bin1_pos)


def load_factory_model(env):
    """Assemble the factory scene with one or more robots for this instance."""
    # PickPlace._load_model hard-codes BinsArena. Reuse the robot-loading
    # step beneath it and supply the factory arena explicitly.
    ManipulationEnv._load_model(env)
    base_positions = getattr(env, "arm_base_positions", None)
    if base_positions is None:
        robot = env.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["bins"])
    else:
        if len(base_positions) != len(env.robots):
            raise ValueError("arm_base_positions must have one base for each robot")
        for robot, base_pos in zip(env.robots, base_positions):
            robot.robot_model.set_base_xpos(tuple(base_pos))

    arena = FactoryBinsArena(
        env.bin1_pos,
        env.table_full_size,
        env.table_friction,
        xml_path=getattr(env, "arena_xml_path", XML_PATH),
    )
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
