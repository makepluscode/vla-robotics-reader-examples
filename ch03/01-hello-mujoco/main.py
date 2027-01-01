"""Open the falling-ball scene in the MuJoCo viewer."""

from pathlib import Path

import mujoco
from mujoco import viewer

# 1. Load the model and simulation data.
xml_path = Path(__file__).parent / "scene.xml"
model = mujoco.MjModel.from_xml_path(str(xml_path))
data = mujoco.MjData(model)

# 2. Launch the viewer.
viewer.launch(
    model,
    data,
    show_left_ui=False,
    show_right_ui=False,
)
