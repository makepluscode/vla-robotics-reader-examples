<!-- Adapted for the English simulation examples. -->
# 01-lerobot-record: Record SO-ARM101 demonstrations

A scripted policy controls a simulated SO-ARM101 that picks up a block.
The example resets the scene, applies actions through MuJoCo, and saves
frames as episodes in LeRobotDataset format. It uses Python 3.12, LeRobot
0.7.1, and MuJoCo 4.1.0.

- [main.py](main.py) runs the recording loop.
- [env.py](env.py) defines the environment and observations.
- [scripted.py](scripted.py) defines the inverse-kinematics pick policy.
- [scene.xml](scene.xml) defines the robot and scene.

```bash
uv sync --locked
uv run --locked python main.py
uv run --locked python main.py 5
```

A positional argument sets the number of episodes to save. Without it,
the example uses `SOARM101_NUM_EPISODES` or defaults to one. MuJoCo uses
offscreen EGL rendering for the two cameras.

The script saves successful lifts to
`./datasets/local/so_arm101_block_picking_main`. The dataset contains
`observation.images.top`, `observation.images.side`, `observation.state`,
and `action`. Each reset randomizes the block position within X 0.345–0.395 m
and Y −0.045–0.045 m. The robot base yaw stays fixed.

Recording is local. Skip `upload.py` unless you intend to share the dataset.
Before uploading, set `HUB_REPO_ID` to your own repository and choose
`PRIVATE_REPO` explicitly. The default makes the target public.
