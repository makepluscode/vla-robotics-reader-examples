# Evaluate a pretrained Diffusion Policy in PushT

Run a Hugging Face checkpoint on the two-dimensional PushT task. The environment
produces an RGB image and the pusher's position. The processors format those inputs
for the policy and convert its output back to an environment action.

## Run

Use Python 3.12 and LeRobot 0.7.1. From this directory:

```bash
uv sync --locked --python 3.12
uv run --locked python main.py
```

The first run fetches the dataset metadata and model weights from the Hugging Face Hub.
The program selects CUDA when available and otherwise uses CPU. It renders frames
offscreen. The default run evaluates ten episodes with up to 300 steps each.

For a quick check of policy loading, stepping, and snapshot writing:

```bash
uv run --locked python main.py --episodes 1 --max-steps 16 --output-dir snapshots/smoke
```

On a Linux machine with no display, set `SDL_VIDEODRIVER=dummy`. The shared CPU
runtime under `tools/runtime` is another way to run the example on a CPU-only host.
From the repository root:

```bash
uv sync --locked --project tools/runtime
SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=4 tools/runtime/.venv/bin/python \
  ch05/01-lerobot-pusht/main.py --episodes 1 --max-steps 16
```

## What to look for

The dataset has 206 episodes and 25,650 frames. The program prints each episode's
maximum reward and counts rewards of at least 0.90 as successes. The aggregate
reward is the mean of the episode maxima. Each episode writes a sampled GIF and
a PNG showing its highest-reward frame. The exports use VIVO blue for the pusher and
burnt orange for the target. The policy sees the original environment colors. The default output directory is
`snapshots/`.

Episode seeds control the starting scene. PyTorch's sampling seed is unspecified,
so repeating the same scene can yield different trajectories and rewards. A short
run checks the inference path and can finish before the policy reaches the goal.

The example pins the Hub revisions of the [pretrained checkpoint](https://huggingface.co/lerobot/diffusion_pusht/tree/046fc281b07dcb97b191aaf3d48b457347f3dabe)
and the [PushT dataset](https://huggingface.co/datasets/lerobot/pusht/tree/b1c3ecbae7f244acc039a3dbc255a00dad1372b9).
PushT uses Gymnasium and Pymunk. The MuJoCo exercises start again in Chapter 6.
