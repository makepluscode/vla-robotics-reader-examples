<!-- Adapted for the English simulation examples. -->
# 01-train-smolvla: Fine-tune SmolVLA

[train.py](train.py) fine-tunes a pretrained SmolVLA policy for 200 steps
using the SO-ARM101 demonstrations from Chapter 6. The default public
dataset, `makepluscode/so_arm101_block_picking_main`, contains 50 episodes
and 9,428 frames. Use Python 3.12 and LeRobot 0.7.1.

```bash
uv sync --locked
uv run --locked python train.py
```

The constants at the top of the script set the dataset, base checkpoint,
learning rate, batch size, and number of steps. Reduce `BATCH_SIZE` if the
GPU runs out of memory.

The script reports the trainable and total parameter counts. It freezes
the vision-language backbone. The action expert and the state,
action and time projections can update during training. It prints the loss and
learning rate every 10 steps and saves checkpoints under
`./checkpoints/soarm-200-run1/`, including `step_final`. The inference
example uses that final checkpoint.

The learning rate rises to 0.0001 during the 20-step warmup and then follows
a cosine decay. Loss can fluctuate between batches. The 200-step run checks
the training pipeline. Chapter 7 discusses how to read its loss curve.
