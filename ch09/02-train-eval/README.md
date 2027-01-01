<!-- Adapted for the English simulation examples. -->
# 02-train-eval: Train and evaluate with augmented demonstrations

Fine-tune SmolVLA on the 200 episodes created in
[01-data-augment](../01-data-augment/) and compare five checkpoints with
the Chapter 8 baseline. Use Python 3.12, LeRobot 0.7.1, and MuJoCo 4.1.0.

```bash
uv sync --locked
uv run --locked python train.py
uv run --locked python eval.py
uv run --locked python compare.py
```

- [train.py](train.py) trains for 20,000 steps and writes checkpoints at
  4,000-step intervals under `./checkpoints/soarm-aug200-20k/`. The training
  step counts are four times the corresponding Chapter 8 counts.
- [eval.py](eval.py) evaluates the five checkpoints. It uses 20 episodes
  per checkpoint, up to 200 steps per episode, environment seed 42, and
  the same 0.12 m lift threshold and final-frame criterion as Chapter 8.
  It reports success rate, mean peak height, and grasp assistance and
  writes `eval.json`.
- [compare.py](compare.py) writes `compare.md` and `images/compare.png`.
  `CH08_BASELINE` holds the author's three-run averages from Chapter 8,
  Table 8.6. Fresh evaluations can produce different scores.

The seed fixes block placements. PyTorch randomness can still change the
results across runs. Chapter 9 discusses how augmentation and training
length affect the measured performance.

For shorter runs, inspect `eval.json` directly. The comparison requires
all five standard checkpoints in order, seed 42 and 20 episodes per checkpoint.
