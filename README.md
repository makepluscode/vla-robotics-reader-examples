# VLA robotics examples for Chapters 3–9

Run the simulation exercises from the English edition by Robert BG. Start
with a falling ball in MuJoCo, then control a robot arm, record demonstrations
and evaluate a SmolVLA policy. No physical robot is required.

Extract the entire ZIP or clone this repository. The folder containing this
file is the project root. Keep the chapter folders, `styles`, and `tools`
together. Chapter 7 imports the simulation from `ch06`, and Chapters 8 and 9
use `styles` for their plots.

Check `VERSION.txt` for the snapshot version and `ERRATA.md` for known issues.
Use [GitHub Issues](https://github.com/makepluscode/vla-robotics-reader-examples/issues)
for reproducible code problems only. Keep manuscript comments, personal
information and credentials out of public reports.

## Start with the falling ball

Use a computer with a display, Python 3.12 and uv. Open a terminal at the root
and run these commands.

```bash
cd ch03/01-hello-mujoco
uv sync --locked
uv run --locked python main.py
```

Watch the blue ball fall and settle on the floor. Close the viewer to exit.
If you can’t open a window, check that you’re using a graphical desktop.
To check the scene without opening the viewer, run the tests in the same folder.

```bash
uv run --locked python -m pytest -q
```

## Continue with the exercises

GitHub adds a revision to the extracted folder name. You can rename that
folder to `reader-examples` to match the book. If you used Git, start in the
folder that contains this README.
Return to the root before following a path that starts with `ch`. Each example
has its own `README.md` and lockfile. Run `uv sync --locked` in each new example
folder. Read the instructions before repeating a run that writes output.

| Chapter | Start here |
| --- | --- |
| 3 | [Falling ball](ch03/01-hello-mujoco/README.md) |
| 4 | [Robot state](ch04/01-robotarm-mjdata/README.md), [control](ch04/02-robotarm-control/README.md), [forward kinematics](ch04/03-robotarm-kinematics/README.md), [inverse kinematics](ch04/04-robotarm-ik/README.md) |
| 5 | [Pretrained PushT policy](ch05/01-lerobot-pusht/README.md) |
| 6 | [Record demonstrations](ch06/01-lerobot-record/README.md) |
| 7 | [Fine-tune](ch07/01-train-smolvla/README.md), then [run inference](ch07/02-infer-smolvla/README.md) |
| 8 | [Train longer](ch08/01-train-smolvla/README.md), then [evaluate](ch08/02-eval-smolvla/README.md) |
| 9 | [Augment the data](ch09/01-data-augment/README.md), then [train and compare](ch09/02-train-eval/README.md) |

The first installation needs internet access. The archive omits datasets and
model weights. Allow network access for the first Hub downloads. The Chapter 5
README includes a short Linux CPU check using `tools/runtime`. For training
in Chapters 7–9, use an NVIDIA GPU if possible. Timings and results in the
book describe the original experiments.

The vision-language backbone stays frozen. As Section 7.2.2 explains, the
optimizer can update the action expert and the state, action, and time
projections.

## Train on your own recording

You can use the Chapter 6 data on this computer without uploading it.
Skip `upload.py` for local experiments. That optional script targets the
author’s repository by default and sets visibility to public. Before using
it, choose your own Hub repository and check `PRIVATE_REPO` carefully.
The default training commands use the author’s dataset. Keep a separate working copy for
this experiment. Save any checkpoints and evaluation files you want to keep.
The augmentation script deletes its previous output directory on each run.

1. Finish recording in Chapter 6 and close the recorder. Check for
   `ch06/01-lerobot-record/datasets/local/so_arm101_block_picking_main/meta/info.json`.
   If the file is missing, check the output path before continuing.
2. At the archive root in Bash, set the dataset directory before starting
   Python. Use the same terminal for all the exercises below.

   ```bash
   export HF_LEROBOT_HOME="$PWD/ch06/01-lerobot-record/datasets"
   ```

3. In your working copy, set the following constants to
   `"local/so_arm101_block_picking_main"`, including the quotes.

   | File | Constant |
   | --- | --- |
   | `ch07/01-train-smolvla/train.py` | `DATASET_REPO_ID` |
   | `ch08/01-train-smolvla/train.py` | `DATASET_REPO_ID` |
   | `ch09/01-data-augment/augment_dataset.py` | `SOURCE_REPO_ID` |

4. Follow each chapter’s commands from its example folder. Check the episode
   and frame counts against your recording. The Chapter 7 and 8 trainers
   always print `Using Hub dataset`, even when reading local files. The
   pretrained model still needs an initial download. Chapter 9 trains on
   the new local output from augmentation. With the default three copies
   plus the original, one recorded episode produces four stored episodes.

The names `aug200` and `soarm-aug200-20k` stay the same for smaller datasets.
Record the actual counts and settings. `compare.py` assumes the five default
checkpoints and a fixed Chapter 8 baseline from the book. It cannot compare
your own Chapter 8 and 9 results automatically. If you shorten
Chapter 9 evaluation, inspect `n_episodes` in `eval.json`. The comparison
requires 20 episodes and seed 42. Close the terminal when you finish
and use an unmodified copy for the book’s default settings.

## Scope and credits

This snapshot covers the simulation exercises. Skip the LeLab installation
for Part 4. The [third-party notices](THIRD_PARTY_NOTICES.md) describe the
full project, including LeLab and its frontend, which are absent here.
Keep [LICENSE](LICENSE), [NOTICE](NOTICE) and the
[SO-ARM101 asset notice](ch06/01-lerobot-record/assets/so101/NOTICE)
with these files.
