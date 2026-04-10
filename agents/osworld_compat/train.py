"""
Phase 4a GRPO training loop.

Usage:
    python train.py \
        --trajectories_dir ./train_runs/trajectories/run_001 \
        --checkpoint_dir ./train_runs/checkpoints/round_001 \
        --model_name_or_path meituan/EvoCUA-32B-20260105

Loads ALL trajectory JSONs from trajectories_dir, propagates terminal rewards,
groups by task_name, runs GRPO for n_epochs over groups with size >= 2.

The loop is intentionally single-process (no multiprocessing): GPU is the bottleneck.
Each gradient step processes batch_size trajectories and clips gradients.
"""
from __future__ import annotations

import argparse
import logging
import random
from itertools import islice
from pathlib import Path

import torch

from config import RLConfig
from grpo import grpo_loss
from policy import BrowserGymPolicy
from trajectory import BrowserGymTrajectory

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("train")


def _batched(iterable, n: int):
    """Yield successive n-sized chunks from iterable."""
    it = iter(iterable)
    while chunk := list(islice(it, n)):
        yield chunk


def train(
    config: RLConfig,
    n_epochs: int = 1,
    batch_size: int = 4,
    shuffle: bool = True,
) -> None:
    """
    Main training function.

    Args:
        config:     RLConfig with trajectories_dir, checkpoint_dir, model settings
        n_epochs:   Training epochs over the loaded trajectories
        batch_size: Trajectories per gradient step (groups of >= 2 per task needed)
        shuffle:    Shuffle trajectories each epoch
    """
    traj_dir = Path(config.trajectories_dir)
    traj_paths = sorted(traj_dir.glob("*.json"))
    if not traj_paths:
        raise FileNotFoundError(f"No trajectory JSON files found in {traj_dir}")

    logger.info(f"Loading {len(traj_paths)} trajectories from {traj_dir}")
    trajectories: list[BrowserGymTrajectory] = []
    for path in traj_paths:
        traj = BrowserGymTrajectory.load(str(path))
        traj.propagate_terminal_reward()
        trajectories.append(traj)

    # Count reward distribution for logging
    n_success = sum(1 for t in trajectories if t.cum_reward > 0)
    logger.info(
        f"Reward distribution: {n_success}/{len(trajectories)} successes "
        f"({100*n_success/len(trajectories):.1f}%)"
    )

    logger.info("Loading model + LoRA")
    policy = BrowserGymPolicy(config)
    optimizer = torch.optim.AdamW(
        policy.lora_parameters(), lr=config.learning_rate
    )

    checkpoint_path = Path(config.checkpoint_dir)
    checkpoint_path.mkdir(parents=True, exist_ok=True)

    global_step = 0
    for epoch in range(n_epochs):
        if shuffle:
            random.shuffle(trajectories)

        for batch in _batched(trajectories, batch_size):
            optimizer.zero_grad()
            loss, metrics = grpo_loss(policy, batch, config)

            if loss is None:
                logger.info(
                    f"step {global_step}: all groups zero-variance, skipping "
                    f"(n_skipped={metrics['n_skipped_groups']})"
                )
                global_step += 1
                continue

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                policy.lora_parameters(), config.max_grad_norm
            )
            optimizer.step()

            logger.info(
                f"step {global_step}: loss={metrics['loss']:.4f} "
                f"terms={metrics['n_loss_terms']} "
                f"skipped={metrics['n_skipped_groups']}"
            )
            global_step += 1

    ckpt_path = str(checkpoint_path)
    policy.save_lora(ckpt_path)
    logger.info(f"Training complete. Checkpoint saved to {ckpt_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4a GRPO training")
    p.add_argument("--trajectories_dir", required=True)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--model_name_or_path", default="meituan/EvoCUA-32B-20260105")
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--n_epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grpo_kl_coeff", type=float, default=0.01)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = RLConfig(
        model_name_or_path=args.model_name_or_path,
        trajectories_dir=args.trajectories_dir,
        checkpoint_dir=args.checkpoint_dir,
        learning_rate=args.learning_rate,
        grpo_kl_coeff=args.grpo_kl_coeff,
        max_grad_norm=args.max_grad_norm,
    )
    train(config, n_epochs=args.n_epochs, batch_size=args.batch_size)
