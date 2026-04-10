# agents/osworld_compat/trajectory.py
"""
Trajectory schema for BrowserGym offline RL.

Differences from OSWorld's rl_training/trajectory.py:
- `messages` stores the full OpenAI-format message list (system + history + user)
  already constructed at collection time — no need to rebuild at training time.
- `action_logprob` is the sum of token log-probs from vLLM's logprobs=True response.
- `reward` field on each step is 0.0 until propagate_terminal_reward() is called.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BrowserGymStep:
    step_idx: int
    messages: list[dict]      # full OpenAI-format list sent to vLLM (system + history + user)
    response: str             # raw LLM response text (before action parsing)
    action: str               # parsed BrowserGym action string e.g. "mouse_click(628, 922)"
    action_logprob: float     # sum of token log-probs from vLLM logprobs=True
    action_error: str         # BrowserGym execution error ("" if no error)
    reward: float = 0.0       # filled in by propagate_terminal_reward()

    def to_dict(self) -> dict:
        return {
            "step_idx": self.step_idx,
            "messages": self.messages,
            "response": self.response,
            "action": self.action,
            "action_logprob": self.action_logprob,
            "action_error": self.action_error,
            "reward": self.reward,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BrowserGymStep":
        return cls(
            step_idx=d["step_idx"],
            messages=d["messages"],
            response=d["response"],
            action=d["action"],
            action_logprob=d["action_logprob"],
            action_error=d.get("action_error", ""),
            reward=d.get("reward", 0.0),
        )


@dataclass
class BrowserGymTrajectory:
    episode_id: str
    task_name: str            # e.g. "webarena_verified.196.516.2"
    task_seed: int
    steps: list[BrowserGymStep]
    cum_reward: float         # from summary_info.json (0.0 or positive)
    n_steps: int              # number of steps taken
    truncated: bool           # True if episode hit max_steps without termination

    @property
    def total_steps(self) -> int:
        return len(self.steps)

    def propagate_terminal_reward(self) -> None:
        """Assign cum_reward to every step. Call before passing to grpo_loss()."""
        for step in self.steps:
            step.reward = self.cum_reward

    def to_dict(self) -> dict:
        return {
            "episode_id": self.episode_id,
            "task_name": self.task_name,
            "task_seed": self.task_seed,
            "steps": [s.to_dict() for s in self.steps],
            "cum_reward": self.cum_reward,
            "n_steps": self.n_steps,
            "truncated": self.truncated,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BrowserGymTrajectory":
        return cls(
            episode_id=d["episode_id"],
            task_name=d["task_name"],
            task_seed=d["task_seed"],
            steps=[BrowserGymStep.from_dict(s) for s in d["steps"]],
            cum_reward=d["cum_reward"],
            n_steps=d["n_steps"],
            truncated=d["truncated"],
        )

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> "BrowserGymTrajectory":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def new_episode_id() -> str:
    return f"ep-{uuid.uuid4().hex[:12]}"
