<!-- Adapted for the English simulation examples. -->
# 01-train-smolvla: Fine-tune SmolVLA for 5,000 steps

[train.py](train.py) starts a new 5,000-step run from the same base model. It uses
the Chapter 7 dataset and optimizer settings. Use
Python 3.12 and LeRobot 0.7.1.

| Setting | Chapter 7 | Chapter 8 |
|---|---:|---:|
| `TOTAL_STEPS` | 200 | 5,000 |
| `WARMUP_STEPS` | 20 | 500 |
| `LOG_EVERY` | 10 | 100 |
| `CKPT_EVERY` | 100 | 1,000 |
| Output directory name | `soarm-200-run1` | `soarm-5000-run1` |

```bash
uv sync --locked
uv run --locked python train.py
```

The script saves `step_1000` through `step_4000` and `step_final` under
`./checkpoints/soarm-5000-run1/`. The [Chapter 8 evaluator](../02-eval-smolvla/)
loads `step_final` by default. Runtime depends on the machine and GPU.
