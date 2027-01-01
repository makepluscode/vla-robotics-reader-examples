# Modified for the English edition: LeRobot 0.7.1 migration (2026-12-12).
"""Evaluate a pretrained Diffusion Policy in PushT."""

import argparse
from pathlib import Path

import gym_pusht  # noqa: F401
import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
from lerobot.datasets import LeRobotDataset
from lerobot.policies import make_pre_post_processors
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.processor import VanillaObservationProcessorStep
from PIL import Image

MODEL_REPO = "lerobot/diffusion_pusht"
MODEL_REVISION = "046fc281b07dcb97b191aaf3d48b457347f3dabe"
DATASET_REPO = "lerobot/pusht"
DATASET_REVISION = "b1c3ecbae7f244acc039a3dbc255a00dad1372b9"
# 1. Evaluation settings
MAX_STEPS = 300
NUM_EPISODES = 10
GIF_STRIDE = 10
SNAP_DIR = Path(__file__).resolve().parent / "snapshots"


def build_processors(policy, dataset, device):
    """Build the processors with the training dataset statistics.

    The preprocessor normalizes observations and moves tensors to the policy device.
    The postprocessor restores the action scale used by the environment.
    """
    overrides = {"device_processor": {"device": str(device)}}
    return make_pre_post_processors(
        policy.config,
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides=overrides,
    )


def run_episode(
    env, policy, preprocessor, postprocessor, gym_obs_processor, seed, *, max_steps=None
):
    """Run one episode of the LeRobot inference pipeline."""

    # 1. Reset episode state
    policy.reset()
    obs, _ = env.reset(seed=seed)
    max_reward = 0.0
    max_reward_frame = np.asarray(obs["pixels"], dtype=np.uint8)
    frames = []

    step_limit = MAX_STEPS if max_steps is None else max_steps
    for step in range(step_limit):
        if step % GIF_STRIDE == 0:
            frames.append(np.asarray(obs["pixels"], dtype=np.uint8))

        # 2. Convert observation keys and formats
        policy_obs = gym_obs_processor.observation(obs)

        # 3. Preprocess the observations
        policy_input = preprocessor(policy_obs)

        # 4. Run policy inference
        with torch.inference_mode():
            action = policy.select_action(policy_input)

        # 5. Postprocess the action
        action = postprocessor(action).detach().float().cpu().numpy()

        # 6. Remove the batch dimension
        if action.ndim == 2:
            action = action[0]

        # 7. Step the environment
        obs, reward, terminated, truncated, _ = env.step(action)
        if float(reward) > max_reward:
            max_reward = float(reward)
            # 7-1. Save the new highest-reward frame
            max_reward_frame = np.asarray(obs["pixels"], dtype=np.uint8)

        if terminated or truncated:
            break

    return max_reward, frames, max_reward_frame


def style_snapshot(pixels: np.ndarray) -> np.ndarray:
    """Use the book palette on a copy of a PushT frame for export."""
    original = pixels.astype(np.float32)
    styled = original.copy()
    palette = (
        ((65, 105, 225), (31, 111, 178)),  # Pusher fill: VIVO blue
        ((78, 126, 255), (20, 65, 107)),  # Pusher outline: navy
        ((144, 238, 144), (194, 80, 10)),  # Target: burnt orange
    )
    # Preserve edge coverage where the renderer blends a color into white.
    for source, target in palette:
        ink = 255 - np.array(source, dtype=np.float32)
        coverage = np.clip((255 - original) @ ink / (ink @ ink), 0, 1)[..., None]
        antialiased = 255 - coverage * ink
        mask = np.all(np.abs(original - antialiased) <= 1.5, axis=-1)
        target_ink = 255 - np.array(target, dtype=np.float32)
        styled[mask] = (255 - coverage * target_ink)[mask]
    return np.rint(styled).astype(np.uint8)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=NUM_EPISODES)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--output-dir", type=Path, default=SNAP_DIR)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be at least 1")
    if not 1 <= args.max_steps <= MAX_STEPS:
        parser.error(f"--max-steps must be between 1 and {MAX_STEPS}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device.type}")
    print(f"Evaluation: {args.episodes} episodes, up to {args.max_steps} steps each")

    # 2. Load the dataset
    dataset = LeRobotDataset(
        DATASET_REPO, revision=DATASET_REVISION, download_videos=False
    )
    print(f"Dataset: {dataset.num_episodes} episodes, {len(dataset)} frames")

    # 3. Load the pretrained policy
    policy = DiffusionPolicy.from_pretrained(MODEL_REPO, revision=MODEL_REVISION)
    policy.eval()
    policy.to(device)

    # 4. Create the observation and policy processors
    preprocessor, postprocessor = build_processors(policy, dataset, device)
    gym_obs_processor = VanillaObservationProcessorStep()

    # 5. Create the PushT environment
    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rewards = []

    # 6. Evaluate each episode
    try:
        for i in range(args.episodes):
            max_reward, frames, max_reward_frame = run_episode(
                env,
                policy,
                preprocessor,
                postprocessor,
                gym_obs_processor,
                seed=i,
                max_steps=args.max_steps,
            )
            rewards.append(max_reward)

            # 6-1. Write the GIF and PNG
            if frames:
                gif = args.output_dir / f"pusht_ep{i + 1:02d}.gif"
                imageio.mimsave(
                    gif, [style_snapshot(frame) for frame in frames], duration=100
                )
            png = args.output_dir / f"pusht_ep{i + 1:02d}_max_reward.png"
            Image.fromarray(style_snapshot(max_reward_frame)).save(png)

            mark = "success" if max_reward >= 0.90 else "failure"
            print(
                f"  Episode {i + 1:2d}/{args.episodes}: max reward {max_reward:.2f}  {mark}"
            )
    finally:
        env.close()

    # 7. Summarize the evaluation
    n_success = sum(1 for r in rewards if r >= 0.90)
    avg_reward = sum(rewards) / len(rewards)
    print(
        f"\nResult: {n_success}/{args.episodes} successful, mean max reward {avg_reward:.2f}"
    )
    print(f"Snapshots: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
