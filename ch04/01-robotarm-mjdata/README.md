<!-- Adapted for the English simulation examples. -->
# Read robot state with `mjData`

Observe a two-joint arm as it tips under gravity. The fixed base, shoulder and elbow hinges,
links, and end effector form a serial chain. The model uses capsule, cylinder, and sphere
geometry. It has no motor actuators.

## Run

Use Python 3.12 with the locked MuJoCo 4.1.0 environment. From this directory:

```bash
uv sync --locked
uv run --locked python main.py
```

Use `uv run --locked mjpython main.py` on macOS. The viewer needs a graphical display.

## Output

The terminal prints joint positions `qpos` in radians, velocities `qvel` in radians per
second, and the world position of the end effector `ee` in meters. Samples are approximately
one simulated second apart. The viewer shows the same motion.

```text
[t=  0.0] qpos=[-0.000, 0.087] qvel=[-0.002, 0.014] ee=(-0.026, 0.000, 0.799)
[t=  2.0] qpos=[0.432, 0.262] qvel=[0.722, 0.216] ee=(-0.359, 0.000, 0.694)
[t=  4.0] qpos=[0.786, 0.788] qvel=[-0.000, 0.000] ee=(-0.583, 0.000, 0.382)
```
