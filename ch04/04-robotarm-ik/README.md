<!-- Adapted for the English simulation examples. -->
# Reach a position with inverse kinematics

Find joint targets for the point (−0.05, 0.76) m, then drive the joints toward those
angles with PD torque. The joint limits are ±45°. This goal makes both joints bend.
The upright point (0, 0.8) m would reproduce the vertical segment of the PD exercise.

## Run

Use Python 3.12 with the locked MuJoCo 4.1.0 environment. From this directory:

```bash
uv sync --locked
uv run --locked python main.py
```

Use `uv run --locked mjpython main.py` on macOS. The viewer needs a graphical display.

## Output

Two IK solutions fit within the model's joint limits. The solver chooses the one closest
to the starting pose and prints it before running the simulation. The controller leaves a
steady-state offset because it needs a nonzero angle error to balance gravity at this pose.
The terminal reports the simulated distance to the target as `pos_err`, in meters.

```text

IK target=(-0.050, 0.760)

[t= 0.0s] target=(-0.050,0.760)  q=( +45.0, +45.1)°  xpos=(-0.583,+0.382)  pos_err=0.6534
[t= 4.0s] target=(-0.050,0.760)  q=( -13.1, +41.2)°  xpos=(-0.050,+0.754)  pos_err=0.0057
[t= 9.6s] target=(-0.050,0.760)  q=( -14.5, +40.9)°  xpos=(-0.033,+0.756)  pos_err=0.0175
```
