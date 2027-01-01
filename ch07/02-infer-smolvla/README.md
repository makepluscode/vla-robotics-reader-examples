# 02-infer-smolvla: Run the first SmolVLA inference episode

[infer.py](infer.py) loads the checkpoint from the Chapter 7 fine-tuning
example. It reuses the Chapter 6 `SoArm101Env` and scene. The loop
preprocesses observations, calls `policy.select_action`, denormalizes
the actions, and advances the environment. Use Python 3.12, LeRobot 0.7.1,
and MuJoCo 4.1.0.

```bash
uv sync --locked
uv run --locked python infer.py
```

Set the checkpoint, instruction, or episode length with `CKPT_PATH`,
`TASK_INSTRUCTION`, or `MAX_STEPS` in the script. Every 10 steps, the
script prints the six-axis action and the first three joint positions.
It reports elapsed time at the end.

If the arm moves unexpectedly at the start, check the saved processors
and dataset statistics. If the arm reaches the block without grasping it,
inspect the gripper actions and the training data. At 20 Hz, the default
200-step episode has a 10-second target duration, plus initialization and
any inference time beyond the control interval. Chapter 8 evaluates
the trained policy across multiple episodes.
