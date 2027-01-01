<!-- Adapted for the English simulation examples. -->
# 01-data-augment: Augment the demonstration dataset offline

[augment_dataset.py](augment_dataset.py) loads the 50 episodes and 9,428
frames in `makepluscode/so_arm101_block_picking_main`. It keeps each
original episode and creates three augmented copies, producing 200
episodes and 37,712 frames. Use Python 3.12 and LeRobot 0.7.1.

The top and side images receive `ColorJitter` with brightness, contrast,
and saturation set to 0.05. Actions and states retain their original values.
The script seeds the augmentation with PyTorch.

Back up any previous output first. This script replaces its output directory.

```bash
uv sync --locked
uv run --locked python augment_dataset.py
```

The script reports progress by episode and writes the dataset to
`datasets/local/so_arm101_block_picking_aug200/`. Run the
[training and evaluation example](../02-train-eval/) next.
