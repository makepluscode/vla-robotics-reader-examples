<!-- Adapted for the English simulation examples. -->
# Compare forward kinematics with MuJoCo

Repeat the three phases from the PD exercise. Calculate the end-effector position
from joint angles using two link lengths (0.4 m and 0.3 m) and the shoulder height
(0.1 m), then compare it with `data.xpos`.

## Run

Use Python 3.12 with the locked MuJoCo 4.1.0 environment. From this directory:

```bash
uv sync --locked
uv run --locked python main.py
```

Use `uv run --locked mjpython main.py` on macOS. The viewer needs a graphical display.

## Output

The terminal prints an initial check and further samples about every 0.5 s. The program
refreshes body coordinates before sampling so the forward-kinematics estimate and MuJoCo
use the same joint angles. Their distance `err` rounds to `0.0000` m in the run below.

```text
Initial FK check: q=(45.1°, 45.1°) → FK=(-0.583, 0.382)
  xpos: (-0.583, 0.382)  err=0.0000

  [t=  0.5s] q=( +29.6, +22.9)°  FK=(-0.435,+0.631)  xpos=(-0.435,+0.631)  err=0.0000
  [t=  4.5s] q=(  +2.5,  +1.1)°  FK=(-0.036,+0.799)  xpos=(-0.036,+0.799)  err=0.0000
  [t= 10.6s] q=( -45.1, -45.1)°  FK=(+0.583,+0.382)  xpos=(+0.583,+0.382)  err=0.0000
```
