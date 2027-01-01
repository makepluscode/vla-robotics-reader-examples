#!/usr/bin/env python3
# Modified for the English edition: LeRobot 0.7.1 migration (2026-12-12).

"""Run the first SmolVLA inference example."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")

# 1. Make the Chapter 6 SoArm101Env importable.
CH06_DIR = Path(__file__).resolve().parents[2] / "ch06" / "01-lerobot-record"
sys.path.insert(0, str(CH06_DIR))

from env import SoArm101Env  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla import SmolVLAPolicy  # noqa: E402

# 2. Inference settings
CKPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "01-train-smolvla/checkpoints/soarm-200-run1/step_final"
)
TASK_INSTRUCTION = "pick the block"
MAX_STEPS = 200
CONTROL_HZ = 20

CAMERA_KEY = "observation.images.top"
SIDE_CAMERA_KEY = "observation.images.side"
STATE_KEY = "observation.state"


def to_chw_tensor(image: np.ndarray) -> torch.Tensor:
    # 1. Convert HWC uint8 images to CHW float32 tensors in [0, 1].
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255.0


def make_obs_batch(obs: dict, device: torch.device) -> dict:
    # 1. Convert the observation dictionary to policy inputs.
    return {
        CAMERA_KEY: to_chw_tensor(obs["image"]).to(device),
        SIDE_CAMERA_KEY: to_chw_tensor(obs["side_image"]).to(device),
        STATE_KEY: torch.tensor(obs["state"], dtype=torch.float32, device=device),
        "task": TASK_INSTRUCTION,
    }


def load_policy(ckpt_path: Path, device: torch.device):
    # 1. Load the trained checkpoint.
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run `ch07/01-train-smolvla/train.py` to train the policy first."
        )
    policy = SmolVLAPolicy.from_pretrained(str(ckpt_path))
    policy.to(device)
    policy.eval()

    # 2. Load the saved processors to reproduce tokenization and denormalization.
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(ckpt_path),
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, preprocessor, postprocessor


def main() -> None:
    total_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the policy and processors.
    policy, preprocessor, postprocessor = load_policy(CKPT_PATH, device)
    policy.reset()

    # 2. Create the MuJoCo environment and get the initial observation.
    env = SoArm101Env(control_hz=CONTROL_HZ)
    obs = env.reset()
    control_dt = 1.0 / CONTROL_HZ

    # 3. Inference loop
    print(f"Starting inference: max_steps={MAX_STEPS}, ckpt={CKPT_PATH}")
    try:
        for step in range(MAX_STEPS):
            loop_start = time.perf_counter()

            # 3-1. Normalize and tokenize the observation.
            batch = make_obs_batch(obs, device)
            batch = preprocessor(batch)

            # 3-2. Run the policy. Its internal queue handles action chunks.
            with torch.inference_mode():
                action_t = policy.select_action(batch)

            # 3-3. Denormalize the action, move it to the CPU, and extract the six controls.
            action_t = postprocessor(action_t)
            action = action_t.detach().cpu().numpy().reshape(-1)[:6]

            # 3-4. Apply the action to the environment.
            obs, _ = env.step(action)

            # 3-5. Log state every 10 steps.
            if step % 10 == 0:
                qpos = obs["state"]
                print(
                    f"[t={step:03d}] action=[{action[0]:+.2f},{action[1]:+.2f},{action[2]:+.2f},"
                    f"{action[3]:+.2f},{action[4]:+.2f},{action[5]:+.2f}] "
                    f"qpos[0:3]=[{qpos[0]:+.2f},{qpos[1]:+.2f},{qpos[2]:+.2f}]"
                )

            # 3-6. Keep the loop on its control schedule.
            elapsed = time.perf_counter() - loop_start
            if elapsed < control_dt:
                time.sleep(control_dt - elapsed)
    finally:
        env.close()

    elapsed = time.perf_counter() - total_start
    print(f"Inference finished in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
