"""Assemble the factory arena, robot and objects for MuJoCo."""

from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import Arena
from robosuite.models.tasks import ManipulationTask


XML_PATH = Path(__file__).resolve().parent / "xmls" / "factory_line_arena.xml"
STATION_XML_PATH = Path(__file__).resolve().parent / "xmls" / "pipeline.xml"

STATION_TABLE_XS = (-1.00, 0.92, 2.84)
STATION_TABLE_Y = 0.64
STATION_ARM_X_OFFSET = -0.62
STATION_ARM_BASE_HEIGHT = 0.95
STATION_CAMERAS = ("front", "side", "top", "overview")


def station_arm_positions():
    """Arm base positions on the three pedestals in the station scene."""
    return [
        (x + STATION_ARM_X_OFFSET, STATION_TABLE_Y, STATION_ARM_BASE_HEIGHT)
        for x in STATION_TABLE_XS
    ]


def _station_geom_materials():
    """Materials declared by the station XML before robosuite recolors it."""
    root = ET.parse(str(STATION_XML_PATH)).getroot()
    return {
        geom.get("name"): geom.get("material")
        for geom in root.iter("geom")
        if geom.get("name") and geom.get("material")
    }


def _repair_station_xml(xml_text):
    """Merge the station geometry with robosuite's radian robot models."""
    root = ET.fromstring(xml_text)
    root.set("model", "pipeline")
    compiler = root.find("compiler")
    if compiler is not None:
        compiler.set("angle", "radian")
    # The reference scene declares its euler angles in degrees. Robosuite's
    # robot XML uses radians, so convert the station geometry explicitly and
    # keep the merged model on the robot's angle convention.
    for element in root.iter():
        if element.get("euler") is not None:
            element.set(
                "euler",
                " ".join(f"{np.deg2rad(float(v)):.12g}" for v in element.get("euler").split()),
            )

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
        if name and name.startswith(("item_", "table_item_")):
            # These are decorative parts of the reference scene. They sit
            # inside the arms' folded starting pose, so keep their appearance
            # but leave manipulation collisions to the pick-and-place objects.
            geom.set("contype", "0")
            geom.set("conaffinity", "0")

    # The shared demo records ``frontview``. Expose the station overview under
    # that name without changing the reference cameras themselves.
    cameras = {camera.get("name"): camera for camera in root.iter("camera")}
    if "frontview" not in cameras:
        source = cameras.get("overview") or cameras.get("front")
        if source is not None:
            alias = ET.fromstring(ET.tostring(source))
            alias.set("name", "frontview")
            worldbody.append(alias)
    return ET.tostring(root, encoding="unicode")


class FactoryBinsArena(Arena):
    """Load the factory or pipeline geometry declared in XML."""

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
        # PickPlace's reset writes to these two legacy bin bodies. The
        # reference station has no bins, so use empty static placeholders.
        for name, pos in (("bin1", (0.1, -0.25, 0.8)), ("bin2", (0.1, 0.28, 0.8))):
            if self.worldbody.find(f"./body[@name='{name}']") is None:
                ET.SubElement(self.worldbody, "body", name=name, pos=" ".join(map(str, pos)))
        self.bin1_body = self.worldbody.find("./body[@name='bin1']")
        self.bin2_body = self.worldbody.find("./body[@name='bin2']")
        self.bin3_body = self.worldbody.find("./body[@name='bin3']")
        self.table_top_abs = np.asarray(bin1_pos)


def load_factory_model(env):
    """Assemble the factory scene with one or more robots for this instance."""
    # PickPlace._load_model hard-codes BinsArena. Reuse the robot-loading
    # step beneath it and supply the factory arena explicitly.
    ManipulationEnv._load_model(env)
    xml_path = Path(getattr(env, "arena_xml_path", XML_PATH)).resolve()
    base_positions = getattr(env, "arm_base_positions", None)
    if base_positions is None:
        robot = env.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["bins"])
    else:
        if len(base_positions) != len(env.robots):
            raise ValueError("arm_base_positions must have one base for each robot")
        for robot, base_pos in zip(env.robots, base_positions):
            base_pos = np.asarray(base_pos, dtype=float)
            if xml_path == STATION_XML_PATH.resolve():
                # The reference arms are drawn without the 0.912 m robot mount
                # that robosuite adds during environment loading.
                base_pos = base_pos + robot.robot_model.bottom_offset
            robot.robot_model.set_base_xpos(tuple(base_pos))

    arena = FactoryBinsArena(
        env.bin1_pos,
        env.table_full_size,
        env.table_friction,
        xml_path=xml_path,
    )
    arena.set_origin([0, 0, 0])
    if xml_path == STATION_XML_PATH.resolve() and env.config.speed_profile is not None:
        # Drive only the contact surface. The rails and rollers stay in the world frame.
        support = arena.worldbody.find("./body[@name='conveyor']")
        belt = support.find("./geom[@name='belt_surface']") if support is not None else None
        if belt is None:
            raise ValueError("pipeline requires belt_surface on the conveyor body")
        support.remove(belt)
        surface = ET.SubElement(arena.worldbody, "body", name="moving_belt")
        # The merged model excludes group 1 from automatic inertia inference.
        half = np.fromstring(belt.get("size"), sep=" ")
        mass = 1000.0 * np.prod(2 * half)
        inertia = mass / 3 * (np.dot(half, half) - half**2)
        ET.SubElement(surface, "inertial", pos=belt.get("pos"), mass=str(mass),
                      diaginertia=" ".join(map(str, inertia)))
        ET.SubElement(surface, "joint", name="belt_slide", type="slide", axis="1 0 0", limited="false")
        surface.append(belt)
        ET.SubElement(arena.contact, "exclude", body1="conveyor", body2="moving_belt")
        actuator = arena.root.find("actuator")
        if actuator is None:
            actuator = ET.SubElement(arena.root, "actuator")
        ET.SubElement(
            actuator, "velocity", name="belt_drive", joint="belt_slide",
            kv="60000", ctrlrange="0 10", forcerange="-50000 50000",
        )
    env.bin_size = arena.table_full_size
    env.visual_objects = []
    env._construct_objects()
    env.model = ManipulationTask(
        mujoco_arena=arena,
        mujoco_robots=[robot.robot_model for robot in env.robots],
        mujoco_objects=[*env.objects, *getattr(env, "stored_cans", ())],
    )
    if getattr(env, "streaming", False):
        # Bound scratch memory for the world, clearance and release probes. Legacy
        # njmax/nconmax settings reserve several GB per MjData on Windows.
        size = env.model.root.find("size")
        if size is not None:
            size.attrib.pop("njmax", None)
            size.attrib.pop("nconmax", None)
            size.set("memory", "128M")
    if xml_path == STATION_XML_PATH.resolve() and _repair_station_xml not in env._xml_processors:
        env._xml_processors.insert(0, _repair_station_xml)
    env._get_placement_initializer()
