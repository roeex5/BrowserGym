# agents/osworld_compat/grpo.py
"""
GRPO loss for BrowserGym trajectories.

Adapted from /home/roee/src/auto/OSWorld/rl_training/grpo.py (OSWorld repo,
current HEAD as of 2026-04-10). The only change is replacing OSWorld's
Trajectory/task_id with BrowserGymTrajectory/task_name.

Formulation per group (G rollouts for one task):
    advantage_g = (r_g - mean(R)) / (std(R) + eps)
    ratio_t     = exp(logp_current_t - logp_old_t)
    loss_t      = -ratio_t * advantage_g + kl_coeff * (logp_current_t - logp_ref_t)
    total_loss  = mean(loss_t) across all steps and non-skipped groups

Groups where std(R) ≈ 0 (all successes or all failures) are skipped — no gradient
signal exists when all rewards in a group are identical.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch

from config import RLConfig
from trajectory import BrowserGymTrajectory

logger = logging.getLogger("grpo")


def grpo_loss(
    policy,
    trajectories: List[BrowserGymTrajectory],
    config: RLConfig,
) -> Tuple[Optional[torch.Tensor], Dict]:
    """
    Compute GRPO loss over a batch of trajectories grouped by task_name.

    Args:
        policy:       BrowserGymPolicy instance (see policy.py)
        trajectories: List of trajectories with propagated rewards (call
                      traj.propagate_terminal_reward() before passing here)
        config:       RLConfig with grpo_group_size, grpo_kl_coeff, grpo_eps

    Returns:
        (loss, metrics) where loss is None if all groups were zero-variance.
        metrics keys: "loss", "n_loss_terms", "n_skipped_groups"
    """
    by_task: Dict[str, List[BrowserGymTrajectory]] = defaultdict(list)
    for traj in trajectories:
        by_task[traj.task_name].append(traj)

    loss_terms: List[torch.Tensor] = []
    n_skipped = 0

    for task_name, group in by_task.items():
        rewards = torch.tensor(
            [t.cum_reward for t in group], dtype=torch.float32
        )
        std = rewards.std()  # uses Bessel correction (ddof=1); NaN for groups of 1

        if len(group) < 2 or not torch.isfinite(std) or std.item() < 1e-8:
            logger.warning(
                f"Task {task_name}: group size={len(group)}, std={std.item():.6f} "
                f"— zero or undefined variance, skipping group"
            )
            n_skipped += 1
            continue

        advantages = (rewards - rewards.mean()) / (std + config.grpo_eps)

        current_lps = policy.compute_logprobs_current(group)
        ref_lps = policy.compute_logprobs_ref(group)

        for g_idx, (traj, adv) in enumerate(zip(group, advantages)):
            adv_val = adv.item()
            for t_idx, step in enumerate(traj.steps):
                lp_curr = current_lps[g_idx][t_idx]
                lp_old = step.action_logprob
                lp_ref = ref_lps[g_idx][t_idx]

                ratio = torch.exp(lp_curr - lp_old)
                policy_term = -ratio * adv_val
                kl_term = config.grpo_kl_coeff * (lp_curr - lp_ref)
                loss_terms.append(policy_term + kl_term)

    if not loss_terms:
        return None, {
            "loss": float("nan"),
            "n_loss_terms": 0,
            "n_skipped_groups": n_skipped,
        }

    loss = torch.stack(loss_terms).mean()
    return loss, {
        "loss": loss.item(),
        "n_loss_terms": len(loss_terms),
        "n_skipped_groups": n_skipped,
    }
