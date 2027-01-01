#!/usr/bin/env python3
# Modified for the English edition: LeRobot 0.7.1 migration (2026-12-12).

"""Fine-tune SmolVLA for 5,000 steps using the Chapter 7 setup."""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from lerobot.configs import FeatureType
from lerobot.datasets import LeRobotDataset
from lerobot.policies.smolvla import (
    SmolVLAConfig,
    SmolVLAPolicy,
    make_smolvla_pre_post_processors,
)
from lerobot.utils.feature_utils import dataset_to_policy_features
from torch.utils.data import DataLoader

# 1. Dataset and checkpoint identifiers
DATASET_REPO_ID = "makepluscode/so_arm101_block_picking_main"
BASE_CHECKPOINT = "lerobot/smolvla_base"

# 2. Training settings for 25 times as many steps as in Chapter 7
LR = 1e-4
BATCH_SIZE = 4
TOTAL_STEPS = 5000  # 200 to 5,000 steps, about 2.1 epochs.
WARMUP_STEPS = 500  # 20 to 500 warmup steps, 10% of TOTAL_STEPS.
GRAD_CLIP = 1.0
WEIGHT_DECAY = 1e-4
LOG_EVERY = 100  # Log every 100 steps instead of every 10.
CKPT_EVERY = 1000  # Four intermediate checkpoints and one final checkpoint.

# 3. Output directory shared with the Chapter 8 evaluation.
OUT_DIR = Path(__file__).resolve().parent / "checkpoints" / "soarm-5000-run1"


def build_dataset() -> LeRobotDataset:
    # 1. Define the window of future actions using chunk_size.
    cfg = SmolVLAConfig()
    fps = 20
    delta_timestamps = {
        "action": [i / fps for i in range(cfg.chunk_size)],
    }

    # 2. Load the dataset from the Hugging Face Hub.
    print(f"Using Hub dataset: {DATASET_REPO_ID}")
    return LeRobotDataset(DATASET_REPO_ID, delta_timestamps=delta_timestamps)


def build_policy(dataset: LeRobotDataset, device: torch.device) -> SmolVLAPolicy:
    # 1. Convert dataset features to policy inputs and outputs.
    features = dataset_to_policy_features(dataset.meta.features)
    output_features = {
        k: v for k, v in features.items() if v.type is FeatureType.ACTION
    }
    input_features = {k: v for k, v in features.items() if k not in output_features}

    # 2. Set the camera keys (top and side) and device in the policy configuration.
    cfg = SmolVLAConfig()
    cfg.input_features = input_features
    cfg.output_features = output_features
    cfg.device = str(device)

    # 3. Load pretrained SmolVLA with the dataset statistics.
    policy = SmolVLAPolicy.from_pretrained(
        BASE_CHECKPOINT,
        config=cfg,
        dataset_stats=dataset.meta.stats,
    )
    policy.train()
    policy.to(device)
    return policy


def build_processors(policy: SmolVLAPolicy, dataset: LeRobotDataset):
    # 1. Set up normalization, tokenization, and device transfer using policy.config.
    return make_smolvla_pre_post_processors(
        config=policy.config,
        dataset_stats=dataset.meta.stats,
    )


def cosine_with_warmup(step: int) -> float:
    # 1. Increase the learning rate linearly during warmup.
    if step < WARMUP_STEPS:
        return float(step) / float(max(1, WARMUP_STEPS))
    # 2. Apply cosine decay after warmup.
    progress = (step - WARMUP_STEPS) / float(max(1, TOTAL_STEPS - WARMUP_STEPS))
    progress = min(1.0, progress)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def save_checkpoint(
    policy: SmolVLAPolicy,
    preprocessor,
    postprocessor,
    out_dir: Path,
    step: int | str,
) -> Path:
    # 1. Create the checkpoint directory.
    ckpt_dir = out_dir / f"step_{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 2. Save the model weights and configuration.
    policy.save_pretrained(ckpt_dir)

    # 3. Save both processors to reproduce denormalization and tokenization.
    preprocessor.save_pretrained(ckpt_dir)
    postprocessor.save_pretrained(ckpt_dir)
    return ckpt_dir


def main() -> None:
    total_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the dataset.
    dataset = build_dataset()
    print(f"Dataset: {dataset.num_episodes} episodes, {len(dataset)} frames")

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        drop_last=True,
    )

    # 2. Update the action expert and projections with the VLM backbone frozen.
    policy = build_policy(dataset, device)
    trainable = sum(p.numel() for p in policy.parameters() if p.requires_grad)
    total = sum(p.numel() for p in policy.parameters())
    print(f"Trainable parameters: {trainable / 1e6:.1f}M of {total / 1e6:.1f}M")

    # 3. Set up the input and output processors.
    preprocessor, postprocessor = build_processors(policy, dataset)

    # 4. Set up AdamW and the cosine schedule with warmup.
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=cosine_with_warmup
    )

    # 5. Training loop
    print(f"Starting training: total_steps={TOTAL_STEPS}, batch={BATCH_SIZE}, lr={LR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    step = 0
    loader_iter = iter(loader)
    while step < TOTAL_STEPS:
        # 5-1. Get the next batch and restart the iterator when exhausted.
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)

        # 5-2. Normalize, tokenize, and move the batch to its device.
        batch = preprocessor(batch)

        # 5-3. Compute flow-matching loss in normalized action space.
        loss, _ = policy.forward(batch)

        # 5-4. Backpropagate, clip gradients, and update the optimizer.
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in policy.parameters() if p.requires_grad],
            max_norm=GRAD_CLIP,
        )
        optimizer.step()
        scheduler.step()

        # 5-5. Log training progress.
        if step % LOG_EVERY == 0:
            lr_now = scheduler.get_last_lr()[0]
            print(f"[step {step:04d}] loss={loss.item():.4f} lr={lr_now:.2e}")

        # 5-6. Save an intermediate checkpoint.
        if step > 0 and step % CKPT_EVERY == 0:
            ckpt_dir = save_checkpoint(
                policy, preprocessor, postprocessor, OUT_DIR, step
            )
            print(f"Checkpoint saved: {ckpt_dir}")

        step += 1

    # 6. Save the final checkpoint.
    final_dir = save_checkpoint(policy, preprocessor, postprocessor, OUT_DIR, "final")
    print(f"Final checkpoint: {final_dir}")

    elapsed = time.perf_counter() - total_start
    print(f"Total training time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()
