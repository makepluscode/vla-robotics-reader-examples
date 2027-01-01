#!/usr/bin/env python3
# Modified for the English edition: LeRobot 0.7.1 migration (2026-12-12).

"""Evaluate SmolVLA quantitatively."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")

# 1. Make the Chapter 6 SoArm101Env importable.
CH06_DIR = Path(__file__).resolve().parents[2] / "ch06" / "01-lerobot-record"
sys.path.insert(0, str(CH06_DIR))

from env import SoArm101Env  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla import SmolVLAPolicy  # noqa: E402

# 2. Evaluation settings. Change CKPT_PATH to evaluate another checkpoint.
CKPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "01-train-smolvla/checkpoints/soarm-5000-run1/step_final"
)
TASK_INSTRUCTION = "pick the block"
N_EPISODES = 20
MAX_STEPS = 200
CONTROL_HZ = 20
SEED = 42

# 3. Success criteria
LIFT_SUCCESS_Z = 0.12  # Minimum block height for a lift, as in the scripted policy.
LIFT_HOLD_FRAMES = 5  # Minimum number of the last 10 frames that must meet the lift threshold.
GRASP_CLOSE_QPOS = 0.9  # Gripper positions at or below this value count as closed.
GRASP_CONTACT_STREAK = 3  # Consecutive frames of contact with both jaws required.

# 4. Output paths
OUT_DIR = Path(__file__).resolve().parent
RESULT_JSON = OUT_DIR / "eval_results.json"
PLOT_PATH = OUT_DIR / "images" / "success_rate.png"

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
            "Run `ch08/01-train-smolvla/train.py` to train the policy first."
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


def run_episode(
    env: SoArm101Env,
    policy: SmolVLAPolicy,
    preprocessor,
    postprocessor,
    device: torch.device,
) -> dict:
    # 1. Reset the environment and the policy's action queue.
    obs = env.reset()
    policy.reset()

    block_body_id = env.model.body("block").id
    gripper_qpos_idx = int(env.model.joint("gripper").qposadr[0])

    z_traj: list[float] = []
    grasp_streak = 0
    grasp_engaged = False

    # 2. Run inference for a single episode.
    for _step in range(MAX_STEPS):
        # 2-1. Normalize and tokenize the observation.
        batch = make_obs_batch(obs, device)
        batch = preprocessor(batch)

        # 2-2. Run the policy and denormalize its action.
        with torch.inference_mode():
            action_t = policy.select_action(batch)
        action_t = postprocessor(action_t)
        action = action_t.detach().cpu().numpy().reshape(-1)[:6]

        # 2-3. Enable grasp assistance after sustained contact with both closed jaws, as in recording.
        if not grasp_engaged:
            gripper_qpos = float(env.data.qpos[gripper_qpos_idx])
            if gripper_qpos <= GRASP_CLOSE_QPOS and env.block_pinched():
                grasp_streak += 1
                if grasp_streak >= GRASP_CONTACT_STREAK:
                    env.set_grasp(True)
                    grasp_engaged = True
            else:
                grasp_streak = 0

        # 2-4. Apply the action and record the block height.
        obs, _ = env.step(action)
        z_traj.append(float(env.data.xpos[block_body_id][2]))

    # 3. Succeed if at least LIFT_HOLD_FRAMES of the last 10 frames meet the height threshold.
    final_window = z_traj[-10:]
    lifted_count = sum(1 for z in final_window if z >= LIFT_SUCCESS_Z)
    success = lifted_count >= LIFT_HOLD_FRAMES
    return {
        "success": success,
        "max_z": float(np.max(z_traj)),
        "final_z": z_traj[-1],
        "grasp_engaged": grasp_engaged,
        "z_traj": z_traj,
    }


@plt.style.context(Path(__file__).resolve().parents[2] / "styles/vivo-books.mplstyle")
def plot_results(results: list[dict], success_rate: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # 1. Left panel: block height over time for each episode.
    ax = axes[0]
    seen = set()
    for result in results:
        success = result["success"]
        color, line, label = (
            ("C0", "-", "Success") if success else ("C1", "--", "Failure")
        )
        ax.plot(
            result["z_traj"],
            color=color,
            linestyle=line,
            alpha=0.7,
            linewidth=1.0,
            label=label if success not in seen else None,
        )
        seen.add(success)
    ax.axhline(
        LIFT_SUCCESS_Z,
        color="C2",
        linestyle=":",
        linewidth=1.0,
        label=f"threshold z={LIFT_SUCCESS_Z}",
    )
    ax.set_xlabel("step")
    ax.set_ylabel("block z (m)")
    ax.set_title("block height trajectory per episode")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.8)

    # 2. Right panel: peak block height for each episode, colored by outcome.
    ax = axes[1]
    max_zs = [r["max_z"] for r in results]
    colors = ["C0" if r["success"] else "C1" for r in results]
    ax.bar(
        range(len(results)),
        max_zs,
        color=colors,
        hatch=["" if r["success"] else "//" for r in results],
    )
    ax.axhline(LIFT_SUCCESS_Z, color="C2", linestyle=":", linewidth=1.0)
    ax.set_xlabel("episode")
    ax.set_ylabel("max block z (m)")
    ax.set_title(f"max block height per episode (success rate {success_rate:.0%})")
    ax.grid(alpha=0.8, axis="y")

    fig.suptitle(f"SmolVLA pick-the-block evaluation ({len(results)} episodes)")
    fig.tight_layout()
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=120)
    plt.close(fig)
    print(f"Plot saved: {PLOT_PATH}")


def main() -> None:
    total_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load the policy and processors.
    policy, preprocessor, postprocessor = load_policy(CKPT_PATH, device)

    # 2. Create the environment and seed it to reproduce the block placements.
    env = SoArm101Env(control_hz=CONTROL_HZ)
    env._rng = np.random.default_rng(SEED)

    # 3. Evaluation episode loop
    print(f"Starting evaluation: episodes={N_EPISODES}, max_steps={MAX_STEPS}, ckpt={CKPT_PATH}")
    results: list[dict] = []
    try:
        for ep in range(N_EPISODES):
            ep_start = time.perf_counter()
            result = run_episode(env, policy, preprocessor, postprocessor, device)
            ep_elapsed = time.perf_counter() - ep_start
            print(
                f"[ep {ep:02d}] success={str(result['success']):<5} "
                f"max_z={result['max_z']:+.3f} final_z={result['final_z']:+.3f} "
                f"grasp={'Y' if result['grasp_engaged'] else 'N'} "
                f"({ep_elapsed:.1f}s)"
            )
            results.append(result)
    finally:
        env.close()

    # 4. Aggregate the results.
    n_success = sum(1 for r in results if r["success"])
    success_rate = n_success / len(results) if results else 0.0
    avg_max_z = float(np.mean([r["max_z"] for r in results])) if results else 0.0
    n_grasp = sum(1 for r in results if r["grasp_engaged"])

    elapsed = time.perf_counter() - total_start
    print("---")
    print(f"Success rate: {n_success}/{len(results)} = {success_rate:.1%}")
    print(f"Episodes with grasp assistance: {n_grasp}/{len(results)}")
    print(f"Mean peak height: {avg_max_z:.3f} m (threshold: {LIFT_SUCCESS_Z} m)")
    print(f"Total evaluation time: {elapsed:.1f}s")

    # 5. Save the summary as JSON. The plot shows the height traces.
    summary = {
        "n_episodes": len(results),
        "n_success": n_success,
        "success_rate": success_rate,
        "avg_max_z": avg_max_z,
        "lift_success_z": LIFT_SUCCESS_Z,
        "seed": SEED,
        "max_steps": MAX_STEPS,
        "ckpt": str(CKPT_PATH),
        "episodes": [
            {
                "success": r["success"],
                "max_z": r["max_z"],
                "final_z": r["final_z"],
                "grasp_engaged": r["grasp_engaged"],
            }
            for r in results
        ],
    }
    RESULT_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Summary saved: {RESULT_JSON}")

    # 6. Export the plot.
    plot_results(results, success_rate)


if __name__ == "__main__":
    main()
