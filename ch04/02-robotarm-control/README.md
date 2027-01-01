<!-- Adapted for the English simulation examples. -->
# Control the joints with PD torque

The arm starts near (+45°, +45°). The motor actuators use unit gearing, so each
`data.ctrl[i]` commands the corresponding joint's torque in N·m. The controller calculates
torque from position error and angular velocity.

| Time | Command | Motion |
| --- | --- | --- |
| 0–4 s | PD target at (0°, 0°) | Raise the arm to vertical |
| 4–8 s | Sinusoidal PD targets | Swing around vertical |
| 8–11 s | Set both entries in `ctrl` to zero | Fall under gravity |

## Run

Use Python 3.12 with the locked MuJoCo 4.1.0 environment. From this directory:

```bash
uv sync --locked
uv run --locked python main.py
```

Use `uv run --locked mjpython main.py` on macOS. The viewer needs a graphical display.

## Output

The terminal prints phase transitions, then joint angles `q`, angular velocities `v`,
commanded torques `ctrl`, and the end-effector position in the XZ plane `ee`.

```text
[t= 0.0s] q=(+45.0,+44.9)° v=(  -7.7, -38.9)°/s  ctrl=(-31.46,-31.51) N·m  ee=(-0.58,+0.38)
[t= 4.5s] q=( +2.5, +1.1)° v=( +12.6,  +6.1)°/s  ctrl=( +2.00, +1.02) N·m  ee=(-0.04,+0.80)
[t=10.6s] q=(-45.1,-45.1)° v=(  +0.0,  -0.0)°/s  ctrl=( +0.00, +0.00) N·m  ee=(+0.58,+0.38)
```
