# 02-eval-smolvla: Evaluate SmolVLA in simulation

[eval.py](eval.py) runs the trained policy on the Chapter 6 SO-ARM101 scene.
A lift succeeds when the block reaches at least 0.12 m in five or more of
the last 10 frames. The resting height is about 0.007 m. Use Python 3.12,
LeRobot 0.7.1, and MuJoCo 4.1.0.

```bash
uv sync --locked
uv run --locked python eval.py
```

The script loads `../01-train-smolvla/checkpoints/soarm-5000-run1/step_final`
by default. Change `CKPT_PATH` to evaluate another checkpoint. The other
main settings are `N_EPISODES`, `MAX_STEPS`, and `SEED`.

The default run prints each of the 20 episodes' outcome, peak and final
block heights, and whether grasp assistance activated. It writes
`eval_results.json` and `images/success_rate.png`, replacing the previous
outputs. Seed 42 fixes the initial block positions. PyTorch randomness can
still change success counts, and each episode is worth five percentage
points. Chapter 8 Table 8.6 reports three runs per checkpoint. The Chapter 9
comparison uses that table as its baseline.

A peak height near 0.007 m indicates the block stayed near its resting
position. Heights from 0.05 to 0.10 m suggest the arm moved the block but did
not lift it above the threshold. More assisted grasps than successful lifts
can indicate that lifting is still unreliable.
