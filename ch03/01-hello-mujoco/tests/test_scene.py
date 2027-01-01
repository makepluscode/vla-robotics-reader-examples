"""Check the Chapter 3 MJCF scene without importing main.py, which opens the viewer."""

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

# 1. Scene file path
_SCENE_DIR = Path(__file__).resolve().parent.parent
_SCENE_XML = _SCENE_DIR / "scene.xml"


def test_scene_xml_exists():
    # 1. Verify that the scene file exists.
    assert _SCENE_XML.is_file()


def test_scene_xml_parses():
    # 1. Well-formed XML
    ET.parse(_SCENE_XML)


def test_scene_xml_gravity_plane_sphere():
    # 1. Gravity has a negative Z component.
    # 2. The scene contains a plane and a sphere.
    root = ET.parse(_SCENE_XML).getroot()
    assert root.tag == "mujoco"
    option = root.find("option")
    assert option is not None
    gravity = option.get("gravity")
    assert gravity is not None
    gz = float(gravity.split()[2])
    assert gz < 0
    planes = root.findall(".//geom[@type='plane']")
    spheres = root.findall(".//geom[@type='sphere']")
    assert len(planes) >= 1
    assert len(spheres) >= 1


@pytest.mark.mujoco
def test_mjmodel_loads_from_xml():
    # 1. Load MjModel from XML.
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    assert model.ngeom >= 2


@pytest.mark.mujoco
def test_gravity_z_matches_scene():
    # 1. Check the compiled gravity vector's Z component.
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    assert model.opt.gravity[2] == pytest.approx(-9.81)


@pytest.mark.mujoco
def test_sphere_initial_height_then_falls():
    # 1. Check the sphere body's starting height.
    # 2. Check that Z decreases after stepping.
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sphere_geom = -1
    for gid in range(model.ngeom):
        if model.geom_type[gid] == mujoco.mjtGeom.mjGEOM_SPHERE:
            sphere_geom = gid
            break
    assert sphere_geom >= 0
    body_id = int(model.geom_bodyid[sphere_geom])
    z0 = float(data.xpos[body_id, 2])
    assert z0 == pytest.approx(5.0, abs=1e-2)
    for _ in range(80):
        mujoco.mj_step(model, data)
    z1 = float(data.xpos[body_id, 2])
    assert z1 < z0


@pytest.mark.mujoco
def test_step_advances_time():
    # 1. Simulation time advances after mj_step.
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML))
    data = mujoco.MjData(model)
    t0 = float(data.time)
    mujoco.mj_step(model, data)
    assert float(data.time) > t0
