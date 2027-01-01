<!-- Adapted for the English simulation examples. -->
# 01-hello-mujoco: A falling ball in MuJoCo

The scene contains a floor plane and a sphere that falls under gravity. A
`freejoint` lets the ball move freely in three-dimensional space. Use
Python 3.12 and MuJoCo 4.1.0.

```bash
uv sync --locked
uv run --locked python main.py
```

The viewer shows the blue ball falling, contacting the floor, and settling.
Both side panels are hidden so the 3D scene fills the window.
