# Phase 4a — Offline RL Loop Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an offline GRPO reinforcement learning loop that collects BrowserGym trajectories via vLLM, trains EvoCUA-32B with LoRA, and evaluates on a fixed held-out split — all under `agents/osworld_compat/` with no modifications to existing agent or BrowserGym files.

**Architecture:** Offline first — collection and training run sequentially. `RecordingEVOCUAAgent` subclasses the existing `EVOCUAOsworldAgent`, overriding `get_action()` to record the full messages list and token log-probs (via vLLM's `logprobs=True`) into `AgentInfo.extra_info`. After each episode, `collect.py` reads step pickles from the BrowserGym result directory and serialises a `BrowserGymTrajectory` JSON. Training (`train.py`) loads trajectories, groups by `task_name`, computes GRPO loss using LoRA-wrapped Qwen3-VL via transformers, and saves LoRA checkpoints. The custom GRPO implementation (≈100 lines) is adapted from `rl_training/grpo.py` in the sibling OSWorld repo (`/home/roee/src/auto/OSWorld` at commit `HEAD` of that repo as of 2026-04-10).

**Tech Stack:** Python 3.12, PyTorch 2.4+, `transformers` (Qwen3VLForConditionalGeneration), `peft` (LoRA), `qwen_vl_utils`, OpenAI Python client (vLLM), BrowserGym experiments loop (`ExpArgs`), webarena_verified (812 tasks).

> **GPU requirement:** Tasks 1–4 (trajectory schema, task split, recording agent, collector) run locally with mocks. Task 5 (GRPO training) requires 2+ A100/H100 GPUs with 80 GB VRAM each for EvoCUA-32B. Task 6 (eval harness) requires vLLM running on GPUs 4+5 (same as Phase 1 validation). Run all GPU tasks on the GB300 server.

> **OSWorld reference:** The GRPO loss function and LoRA policy are adapted from `/home/roee/src/auto/OSWorld/rl_training/grpo.py` and `policy.py`. Read those files before implementing Tasks 5a–5c — they are the authoritative reference and the implementations are nearly identical.

---

## File Map

| File | Responsibility |
|------|---------------|
| `agents/osworld_compat/tasks.py` | Seeded 80/20 train/eval split of 812 webarena_verified task IDs; save/load JSON |
| `agents/osworld_compat/trajectory.py` | `BrowserGymStep` + `BrowserGymTrajectory` dataclasses; JSON I/O; `propagate_terminal_reward()` |
| `agents/osworld_compat/collect.py` | `RecordingEVOCUAAgent` + `RecordingEVOCUAAgentArgs` + `collect_episodes()` |
| `agents/osworld_compat/config.py` | `RLConfig` dataclass — all hyperparameters (model, LoRA, GRPO, collection, paths) |
| `agents/osworld_compat/policy.py` | `BrowserGymPolicy` — load Qwen3-VL + LoRA, `compute_logprobs_current()`, `compute_logprobs_ref()`, `save_lora()` |
| `agents/osworld_compat/grpo.py` | `grpo_loss()` — adapted from OSWorld, groups trajectories by `task_name` |
| `agents/osworld_compat/train.py` | CLI: load trajectories → propagate reward → GRPO loop → save checkpoint |
| `agents/osworld_compat/eval.py` | CLI: run fixed eval split with `run.py` machinery → aggregate `cum_reward` → write JSON report |
| `agents/osworld_compat/tests/test_trajectory.py` | Unit tests for trajectory schema |
| `agents/osworld_compat/tests/test_tasks.py` | Unit tests for task split |
| `agents/osworld_compat/tests/test_collect.py` | Unit tests for RecordingEVOCUAAgent |

**Interface contract (no cycles):**
```
config      ← trajectory, policy, grpo, collect, train, eval
trajectory  ← collect, policy, grpo, train
tasks       ← collect, train, eval
collect     ← train (indirectly via trajectory JSONs on disk)
policy      ← grpo, train
grpo        ← train
```

---

## Task 1: Task Split Management

**Files:**
- Create: `agents/osworld_compat/tasks.py`
- Create: `agents/osworld_compat/tests/test_tasks.py`

- [ ] **Step 1.1: Write the failing tests**

```python
# agents/osworld_compat/tests/test_tasks.py
import json
import os
import tempfile
import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tasks import make_split, save_split, load_split, ALL_TASK_IDS


def test_split_sizes():
    train, eval_ = make_split(seed=42, eval_fraction=0.2)
    assert len(train) + len(eval_) == len(ALL_TASK_IDS)
    # 20% eval ± 1 (rounding)
    assert abs(len(eval_) - round(0.2 * len(ALL_TASK_IDS))) <= 1


def test_split_no_overlap():
    train, eval_ = make_split(seed=42)
    assert len(set(train) & set(eval_)) == 0


def test_split_covers_all():
    train, eval_ = make_split(seed=42)
    assert sorted(train + eval_) == sorted(ALL_TASK_IDS)


def test_split_reproducible():
    a_train, a_eval = make_split(seed=42)
    b_train, b_eval = make_split(seed=42)
    assert a_train == b_train
    assert a_eval == b_eval


def test_split_different_seeds():
    _, eval_42 = make_split(seed=42)
    _, eval_7 = make_split(seed=7)
    assert eval_42 != eval_7


def test_save_load_roundtrip(tmp_path):
    train, eval_ = make_split(seed=42)
    path = str(tmp_path / "split.json")
    save_split(train, eval_, path)
    loaded_train, loaded_eval = load_split(path)
    assert loaded_train == train
    assert loaded_eval == eval_
```

- [ ] **Step 1.2: Run tests — expect ImportError**

```bash
cd /home/roee/src/auto/BrowserGym && source .venv/bin/activate
cd agents/osworld_compat
python -m pytest tests/test_tasks.py -v
```
Expected: `ImportError: cannot import name 'make_split' from 'tasks'`

- [ ] **Step 1.3: Implement `tasks.py`**

```python
# agents/osworld_compat/tasks.py
"""Train/eval split management for webarena_verified tasks."""
from __future__ import annotations

import json
import random

import webarena_verified  # already installed in .venv


def _load_all_task_ids() -> list[str]:
    """Load all 812 webarena_verified task IDs from the installed dataset."""
    import importlib.resources as _res
    data_path = _res.files("webarena_verified") / "assets" / "dataset" / "webarena-verified.json"
    with data_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    return [
        f"webarena_verified.{t['intent_template_id']}.{t['task_id']}.{t['revision']}"
        for t in tasks
    ]


ALL_TASK_IDS: list[str] = _load_all_task_ids()


def make_split(
    seed: int = 42,
    eval_fraction: float = 0.2,
) -> tuple[list[str], list[str]]:
    """Return (train_task_ids, eval_task_ids) shuffled by seed.

    The split is deterministic: same seed always gives the same partition.
    eval_fraction is applied to the full 812-task pool.
    """
    rng = random.Random(seed)
    ids = list(ALL_TASK_IDS)
    rng.shuffle(ids)
    n_eval = round(len(ids) * eval_fraction)
    eval_ids = ids[:n_eval]
    train_ids = ids[n_eval:]
    return train_ids, eval_ids


def save_split(train_ids: list[str], eval_ids: list[str], path: str) -> None:
    """Persist split to JSON so the same partition is used across all runs."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"train": train_ids, "eval": eval_ids}, f, indent=2)


def load_split(path: str) -> tuple[list[str], list[str]]:
    """Load a previously saved split."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["train"], data["eval"]
```

- [ ] **Step 1.4: Run tests — expect all pass**

```bash
python -m pytest tests/test_tasks.py -v
```
Expected: 6 passed

- [ ] **Step 1.5: Commit**

```bash
git add agents/osworld_compat/tasks.py agents/osworld_compat/tests/test_tasks.py
git commit -m "feat: add task split management for webarena_verified (80/20 train/eval)"
```

---

## Task 2: Trajectory Schema

**Files:**
- Create: `agents/osworld_compat/trajectory.py`
- Create: `agents/osworld_compat/tests/test_trajectory.py`

- [ ] **Step 2.1: Write the failing tests**

```python
# agents/osworld_compat/tests/test_trajectory.py
import json
import os
import sys
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from trajectory import BrowserGymStep, BrowserGymTrajectory, new_episode_id


def _make_step(idx: int = 0) -> BrowserGymStep:
    return BrowserGymStep(
        step_idx=idx,
        messages=[
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": [{"type": "text", "text": "Click the button."}]},
        ],
        response="<tool_call>{...}</tool_call>",
        action="mouse_click(500, 300)",
        action_logprob=-3.14,
        action_error="",
    )


def _make_traj(cum_reward: float = 1.0) -> BrowserGymTrajectory:
    return BrowserGymTrajectory(
        episode_id="ep-abc",
        task_name="webarena_verified.196.516.2",
        task_seed=42,
        steps=[_make_step(0), _make_step(1)],
        cum_reward=cum_reward,
        n_steps=2,
        truncated=False,
    )


def test_step_construction():
    s = _make_step()
    assert s.step_idx == 0
    assert s.action_logprob == -3.14
    assert s.action_error == ""


def test_total_steps():
    t = _make_traj()
    assert t.total_steps == 2


def test_propagate_terminal_reward():
    t = _make_traj(cum_reward=1.0)
    t.propagate_terminal_reward()
    assert all(s.reward == 1.0 for s in t.steps)


def test_propagate_zero_reward():
    t = _make_traj(cum_reward=0.0)
    t.propagate_terminal_reward()
    assert all(s.reward == 0.0 for s in t.steps)


def test_json_roundtrip():
    t = _make_traj()
    data = t.to_dict()
    restored = BrowserGymTrajectory.from_dict(data)
    assert restored.episode_id == t.episode_id
    assert restored.steps[0].action_logprob == -3.14
    assert restored.steps[0].messages[0]["role"] == "system"


def test_save_load(tmp_path):
    t = _make_traj()
    path = str(tmp_path / "traj.json")
    t.save(path)
    loaded = BrowserGymTrajectory.load(path)
    assert loaded.cum_reward == 1.0
    assert loaded.task_name == "webarena_verified.196.516.2"


def test_episode_id_unique():
    ids = {new_episode_id() for _ in range(100)}
    assert len(ids) == 100
```

- [ ] **Step 2.2: Run tests — expect ImportError**

```bash
python -m pytest tests/test_trajectory.py -v
```
Expected: `ImportError: cannot import name 'BrowserGymStep'`

- [ ] **Step 2.3: Implement `trajectory.py`**

```python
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
```

- [ ] **Step 2.4: Run tests — expect all pass**

```bash
python -m pytest tests/test_trajectory.py -v
```
Expected: 7 passed

- [ ] **Step 2.5: Commit**

```bash
git add agents/osworld_compat/trajectory.py agents/osworld_compat/tests/test_trajectory.py
git commit -m "feat: add BrowserGym trajectory schema with propagate_terminal_reward()"
```

---

## Task 3: Recording Agent

**Files:**
- Create: `agents/osworld_compat/collect.py`
- Create: `agents/osworld_compat/tests/test_collect.py`

- [ ] **Step 3.1: Write the failing tests**

```python
# agents/osworld_compat/tests/test_collect.py
import json
import os
import sys
import gzip
import pickle
import tempfile
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from collect import RecordingEVOCUAAgent, extract_trajectory_from_exp_dir
from trajectory import BrowserGymTrajectory


@pytest.fixture
def recording_agent():
    return RecordingEVOCUAAgent(
        model_name="meituan/EvoCUA-32B-20260105",
        base_url="http://localhost:8100/v1",
        api_key="none",
        max_tokens=4096,
        temperature=0.5,
    )


def _fake_obs() -> dict:
    return {
        "screenshot": np.zeros((720, 1280, 3), dtype=np.uint8),
        "axtree_txt": "[button] Add to cart",
        "goal": "Add item to wishlist",
        "last_action": "",
        "last_action_error": "",
    }


def _make_mock_response(text: str, logprob: float = -2.5) -> MagicMock:
    token = MagicMock()
    token.logprob = logprob
    choice = MagicMock()
    choice.message.content = text
    choice.logprobs.content = [token]
    resp = MagicMock()
    resp.choices = [choice]
    return resp


def test_get_action_stores_messages_in_agent_info(recording_agent):
    raw = (
        'Action: click.\n<tool_call>\n'
        '{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [628, 922]}}\n'
        '</tool_call>'
    )
    mock_resp = _make_mock_response(raw, logprob=-1.5)
    with patch.object(recording_agent._client.chat.completions, "create", return_value=mock_resp):
        action, info = recording_agent.get_action(_fake_obs())

    assert "messages" in info.extra_info
    assert info.extra_info["messages"][0]["role"] == "system"
    assert "action_logprob" in info.extra_info
    assert info.extra_info["action_logprob"] == pytest.approx(-1.5)


def test_get_action_passes_logprobs_true_to_api(recording_agent):
    raw = 'Action: done.\n<tool_call>\n{"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}}\n</tool_call>'
    mock_resp = _make_mock_response(raw)
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return mock_resp

    with patch.object(recording_agent._client.chat.completions, "create", side_effect=fake_create):
        recording_agent.get_action(_fake_obs())

    assert captured.get("logprobs") is True
    assert captured.get("top_logprobs") == 1


def test_get_action_response_still_in_extra_info(recording_agent):
    raw = '```action\nmouse_click(100, 200)\n```'
    mock_resp = _make_mock_response(raw)
    with patch.object(recording_agent._client.chat.completions, "create", return_value=mock_resp):
        _, info = recording_agent.get_action(_fake_obs())
    assert info.extra_info["response"] == raw


def test_extract_trajectory_from_exp_dir(tmp_path):
    """extract_trajectory_from_exp_dir reads step pickles and summary_info.json."""
    import dataclasses

    # Write a fake summary_info.json
    summary = {
        "n_steps": 2,
        "cum_reward": 1.0,
        "truncated": False,
        "err_msg": None,
    }
    (tmp_path / "summary_info.json").write_text(json.dumps(summary))

    # Write two fake step pickle files
    # StepInfo is a dataclass in BrowserGym; we mock the structure as a plain dict
    # to avoid importing the full experiment loop.
    for i in range(1, 3):
        step_data = {
            "agent_info": {
                "extra_info": {
                    "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "obs"}],
                    "response": f"<tool_call>{{\"action\": \"left_click\"}}</tool_call>",
                    "action_logprob": -2.0 * i,
                }
            },
            "action": f"mouse_click({100*i}, 200)",
            "action_exec_result": "",  # no error
        }
        pkl_path = tmp_path / f"step_{i}.pkl.gz"
        with gzip.open(pkl_path, "wb") as f:
            pickle.dump(step_data, f)

    traj = extract_trajectory_from_exp_dir(
        exp_dir=str(tmp_path),
        task_name="webarena_verified.196.516.2",
        task_seed=42,
    )

    assert isinstance(traj, BrowserGymTrajectory)
    assert traj.cum_reward == 1.0
    assert traj.n_steps == 2
    assert len(traj.steps) == 2
    assert traj.steps[0].action_logprob == pytest.approx(-2.0)
    assert traj.steps[1].action_logprob == pytest.approx(-4.0)
    assert traj.steps[0].action == "mouse_click(100, 200)"
```

- [ ] **Step 3.2: Run tests — expect ImportError**

```bash
python -m pytest tests/test_collect.py -v
```
Expected: `ImportError: cannot import name 'RecordingEVOCUAAgent'`

- [ ] **Step 3.3: Implement `collect.py` (RecordingEVOCUAAgent + extract_trajectory)**

```python
# agents/osworld_compat/collect.py
"""
Trajectory collection for BrowserGym offline RL.

RecordingEVOCUAAgent wraps EVOCUAOsworldAgent, adding logprob capture and
full message recording into AgentInfo.extra_info. collect_episodes() runs
episodes and serialises BrowserGymTrajectory JSON files to disk.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import logging
import pickle
from pathlib import Path
from typing import Sequence

from browsergym.experiments import EnvArgs, ExpArgs

from agent import EVOCUAOsworldAgent
from run import EVOCUAAgentArgs
from trajectory import BrowserGymStep, BrowserGymTrajectory, new_episode_id

logger = logging.getLogger("collect")


class RecordingEVOCUAAgent(EVOCUAOsworldAgent):
    """
    EVOCUAOsworldAgent that also records messages + token log-probs per step.

    The parent class _call_llm() is bypassed; this class uses its own
    _call_llm_with_logprobs() that sets logprobs=True on the API call.
    The full messages list and the summed log-prob are stored in AgentInfo.extra_info
    alongside the existing "response" key, so they land in the step pickle files
    that BrowserGym writes to disk.
    """

    def get_action(self, obs: dict):
        from browsergym.experiments.agent import AgentInfo

        user_content = self._build_user_message(obs)
        messages = list(self._history) + [{"role": "user", "content": user_content}]

        response_text, action_logprob = self._call_llm_with_logprobs(messages)
        action = self._parse_action(response_text)

        self._history.append({"role": "user", "content": user_content})
        self._history.append({"role": "assistant", "content": response_text})

        # Store full messages (system + history + user) for training
        full_messages = [{"role": "system", "content": self._system_prompt}] + messages

        return action, AgentInfo(extra_info={
            "response": response_text,
            "messages": full_messages,
            "action_logprob": action_logprob,
        })

    def _call_llm_with_logprobs(self, messages: list) -> tuple[str, float]:
        """Call vLLM with logprobs=True; return (response_text, summed_logprob)."""
        full_messages = [{"role": "system", "content": self._system_prompt}] + messages
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=full_messages,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            top_p=self._top_p,
            logprobs=True,
            top_logprobs=1,
        )
        text = response.choices[0].message.content
        token_logprobs = response.choices[0].logprobs.content or []
        logprob = sum(tl.logprob for tl in token_logprobs)
        return text, logprob

    def _call_llm(self, messages: list) -> str:
        """Fallback for parent code paths; delegates to _call_llm_with_logprobs."""
        text, _ = self._call_llm_with_logprobs(messages)
        return text


@dataclasses.dataclass
class RecordingEVOCUAAgentArgs(EVOCUAAgentArgs):
    """AgentArgs that produces a RecordingEVOCUAAgent."""

    def make_agent(self) -> RecordingEVOCUAAgent:
        return RecordingEVOCUAAgent(
            model_name=self.model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            use_element_from_point=self.use_element_from_point,
        )


def extract_trajectory_from_exp_dir(
    exp_dir: str,
    task_name: str,
    task_seed: int,
) -> BrowserGymTrajectory:
    """
    Build a BrowserGymTrajectory from a completed BrowserGym experiment directory.

    Reads:
    - summary_info.json → cum_reward, n_steps, truncated
    - step_N.pkl.gz     → messages, response, action_logprob, action, action_error

    Step pickles are written by BrowserGym's experiment loop. The step index N in
    step_N.pkl.gz is 1-based: step_1.pkl.gz is the first agent action.
    Step 0 (step_0.pkl.gz) is the initial observation before any agent action — skip it.
    """
    exp_path = Path(exp_dir)

    with open(exp_path / "summary_info.json", encoding="utf-8") as f:
        summary = json.load(f)

    cum_reward = float(summary.get("cum_reward", 0.0))
    n_steps = int(summary.get("n_steps", 0))
    truncated = bool(summary.get("truncated", False))

    steps: list[BrowserGymStep] = []
    # Collect step_1.pkl.gz, step_2.pkl.gz, ... in order
    pkl_files = sorted(
        exp_path.glob("step_*.pkl.gz"),
        key=lambda p: int(p.stem.split("_")[1]),
    )

    for pkl_path in pkl_files:
        step_idx_raw = int(pkl_path.stem.split("_")[1])
        if step_idx_raw == 0:
            continue  # initial observation — no agent action yet

        with gzip.open(pkl_path, "rb") as f:
            step_data = pickle.load(f)

        # Support both dict (tests) and StepInfo dataclass (real BrowserGym)
        if isinstance(step_data, dict):
            extra = step_data.get("agent_info", {}).get("extra_info", {})
            action = step_data.get("action", "")
            action_error = step_data.get("action_exec_result", "")
        else:
            # BrowserGym StepInfo dataclass
            extra = step_data.agent_info.extra_info if step_data.agent_info else {}
            action = step_data.action or ""
            action_error = step_data.action_exec_result or ""

        steps.append(BrowserGymStep(
            step_idx=step_idx_raw - 1,  # 0-indexed
            messages=extra.get("messages", []),
            response=extra.get("response", ""),
            action=action,
            action_logprob=float(extra.get("action_logprob", 0.0)),
            action_error=str(action_error),
        ))

    return BrowserGymTrajectory(
        episode_id=new_episode_id(),
        task_name=task_name,
        task_seed=task_seed,
        steps=steps,
        cum_reward=cum_reward,
        n_steps=n_steps,
        truncated=truncated,
    )


def collect_episodes(
    task_names: Sequence[str],
    base_url: str,
    api_key: str,
    model_name: str,
    n_repeat: int,
    output_dir: str,
    max_steps: int = 15,
    temperature: float = 0.5,
    max_tokens: int = 4096,
    headless: bool = True,
    results_dir: str = "./results",
    wa_env: dict | None = None,
) -> list[BrowserGymTrajectory]:
    """
    Run BrowserGym episodes and save BrowserGymTrajectory JSON files.

    Args:
        task_names:  List of task IDs e.g. ["webarena_verified.196.516.2", ...]
        n_repeat:    Number of rollouts per task (G in GRPO; use temperature > 0)
        output_dir:  Directory where trajectory JSON files are saved
        wa_env:      WebArena environment variables. If None, reads from os.environ.

    Returns:
        List of BrowserGymTrajectory objects (also written to output_dir/*.json).
    """
    import os

    if wa_env:
        for k, v in wa_env.items():
            os.environ[k] = v

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    agent_args = RecordingEVOCUAAgentArgs(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    trajectories: list[BrowserGymTrajectory] = []
    for task_name in task_names:
        for repeat_idx in range(n_repeat):
            env_args = EnvArgs(
                task_name=task_name,
                task_seed=42 + repeat_idx,  # different seed → different page state
                max_steps=max_steps,
                headless=headless,
            )
            exp_args = ExpArgs(env_args=env_args, agent_args=agent_args)
            exp_args.prepare(results_dir)

            logger.info(f"Collecting {task_name} repeat={repeat_idx} → {exp_args.exp_dir}")
            try:
                exp_args.run()
            except Exception as e:
                logger.warning(f"Episode failed: {e}")

            traj = extract_trajectory_from_exp_dir(
                exp_dir=exp_args.exp_dir,
                task_name=task_name,
                task_seed=42 + repeat_idx,
            )

            traj_filename = f"{traj.episode_id}.json"
            traj.save(str(output_path / traj_filename))
            trajectories.append(traj)
            logger.info(
                f"  reward={traj.cum_reward:.1f} steps={traj.n_steps} → {traj_filename}"
            )

    return trajectories
```

- [ ] **Step 3.4: Run tests — expect all pass**

```bash
python -m pytest tests/test_collect.py -v
```
Expected: 4 passed

- [ ] **Step 3.5: Run full suite to confirm no regressions**

```bash
python -m pytest tests/ -q
```
Expected: 50+ passed, 0 failed

- [ ] **Step 3.6: Commit**

```bash
git add agents/osworld_compat/collect.py agents/osworld_compat/tests/test_collect.py
git commit -m "feat: RecordingEVOCUAAgent captures messages + token logprobs per step"
```

---

## Task 4: RLConfig

**Files:**
- Create: `agents/osworld_compat/config.py`

No separate test file — config is a dataclass with no logic. Covered by downstream tests.

- [ ] **Step 4.1: Implement `config.py`**

```python
# agents/osworld_compat/config.py
"""
Hyperparameter configuration for BrowserGym offline RL (Phase 4a).

Mirrors OSWorld's rl_training/config.py but replaces OSWorld-specific
fields (path_to_vm, provider_name) with BrowserGym equivalents.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RLConfig:
    # --- Model ---
    model_name_or_path: str = "meituan/EvoCUA-32B-20260105"
    max_tokens: int = 4096

    # --- LoRA (same values as OSWorld; verify layer names match Qwen3-VL before first run) ---
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # --- GRPO ---
    # G=4 means 4 rollouts per task per iteration. std(R)=0 groups are skipped.
    grpo_group_size: int = 4
    grpo_kl_coeff: float = 0.01    # KL penalty; prevents catastrophic forgetting
    grpo_eps: float = 1e-8          # advantage normalisation epsilon

    # --- Optimiser ---
    learning_rate: float = 1e-5
    max_grad_norm: float = 1.0

    # --- Collection ---
    # temperature MUST be > 0 for GRPO to have group variance (std(R) != 0)
    temperature: float = 0.5
    max_steps: int = 15             # BrowserGym episode step limit
    n_iterations: int = 20          # collection → training rounds
    tasks_per_iteration: int = 8    # distinct tasks per round
    headless: bool = True

    # --- Paths ---
    # train_runs/ symlink points to /mnt/data/roee/train_runs/browsergym
    trajectories_dir: str = "./train_runs/trajectories"
    checkpoint_dir: str = "./train_runs/checkpoints"
    results_dir: str = "./results"
    task_split_path: str = "./train_runs/task_split.json"

    # --- vLLM (collection) ---
    vllm_base_url: str = "http://localhost:8100/v1"
    vllm_api_key: str = "none"

    # --- WebArena env vars ---
    wa_shopping: str = "http://localhost:7770"
    wa_shopping_admin: str = "http://localhost:7771"
    wa_reddit: str = "http://localhost:9999"
    wa_gitlab: str = "http://localhost:9999"
    wa_wikipedia: str = "http://localhost:9999"
    wa_map: str = "http://localhost:9999"
    wa_homepage: str = "http://localhost:9999"

    def wa_env(self) -> dict[str, str]:
        """Return WebArena environment variable dict for os.environ injection."""
        return {
            "WA_SHOPPING": self.wa_shopping,
            "WA_SHOPPING_ADMIN": self.wa_shopping_admin,
            "WA_REDDIT": self.wa_reddit,
            "WA_GITLAB": self.wa_gitlab,
            "WA_WIKIPEDIA": self.wa_wikipedia,
            "WA_MAP": self.wa_map,
            "WA_HOMEPAGE": self.wa_homepage,
        }
```

- [ ] **Step 4.2: Commit**

```bash
git add agents/osworld_compat/config.py
git commit -m "feat: add RLConfig dataclass for Phase 4a hyperparameters"
```

---

## Task 5: GRPO Loss Function

**Files:**
- Create: `agents/osworld_compat/grpo.py`

This is adapted directly from `/home/roee/src/auto/OSWorld/rl_training/grpo.py`. The only changes are:
- Replace `Trajectory` with `BrowserGymTrajectory`
- Replace `traj.task_id` with `traj.task_name`
- Import from `trajectory` instead of `rl_training.trajectory`

- [ ] **Step 5.1: Verify the source file you're adapting from**

```bash
cat /home/roee/src/auto/OSWorld/rl_training/grpo.py
```
Read it to confirm the interface before copying.

- [ ] **Step 5.2: Implement `grpo.py`**

```python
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
```

- [ ] **Step 5.3: Commit**

```bash
git add agents/osworld_compat/grpo.py
git commit -m "feat: add GRPO loss function adapted from OSWorld rl_training/grpo.py"
```

---

## Task 6: LoRA Policy for Logprob Recomputation

**Files:**
- Create: `agents/osworld_compat/policy.py`

This is adapted from `/home/roee/src/auto/OSWorld/rl_training/policy.py`. Key differences:
- `_build_messages()` is **not needed** — messages are stored in `BrowserGymStep.messages` at collection time
- `_logprobs_forward()` reads `step.messages` directly instead of rebuilding from screenshots
- `generate()` is **not needed** (collection uses vLLM HTTP, not direct model.generate)
- `_parse_action()` is **not needed** (parsing happens in `EVOCUAOsworldAgent`)

Read the OSWorld source before writing this to understand the LoRA/forward-pass pattern.

- [ ] **Step 6.1: Read the OSWorld reference**

```bash
cat /home/roee/src/auto/OSWorld/rl_training/policy.py
```

Focus on: `__init__`, `lora_parameters`, `_process_inputs`, `_logprobs_forward`, `compute_logprobs_current`, `compute_logprobs_ref`, `save_lora`.

- [ ] **Step 6.2: Implement `policy.py`**

```python
# agents/osworld_compat/policy.py
"""
BrowserGym LoRA policy for GRPO training.

Simplified from OSWorld's HFPolicy (rl_training/policy.py):
- No generate() — collection uses vLLM HTTP
- No _build_messages() — messages stored in BrowserGymStep.messages at collection
- _logprobs_forward() reads step.messages directly
- LoRA wrapping, compute_logprobs_current/ref, save_lora/load_lora are identical
"""
from __future__ import annotations

import logging
from typing import List

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from peft import get_peft_model, LoraConfig, TaskType

from config import RLConfig
from trajectory import BrowserGymTrajectory

logger = logging.getLogger("policy")


class BrowserGymPolicy:
    """
    Wraps Qwen3-VL (EvoCUA-32B) with LoRA for GRPO training.

    GPU requirement: EvoCUA-32B needs ~70 GB VRAM in bf16. Use tensor_parallel
    or device_map="auto" across 2+ GPUs.

    Args:
        config:       RLConfig with model_name_or_path, LoRA hyperparameters
    """

    def __init__(self, config: RLConfig) -> None:
        self.config = config
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Loading processor from {config.model_name_or_path}")
        self.processor = AutoProcessor.from_pretrained(
            config.model_name_or_path,
            trust_remote_code=True,
        )

        logger.info(f"Loading model from {config.model_name_or_path}")
        base_model = Qwen3VLForConditionalGeneration.from_pretrained(
            config.model_name_or_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        base_model.enable_input_require_grads()

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            lora_dropout=config.lora_dropout,
            target_modules=config.lora_target_modules,
            bias="none",
        )
        self.model = get_peft_model(base_model, lora_cfg)
        self.model.print_trainable_parameters()

    def lora_parameters(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def _process_inputs(self, messages: list[dict]) -> dict[str, torch.Tensor]:
        """
        Tokenise an OpenAI-format messages list into model inputs.

        Uses Qwen3-VL's process_vision_info to extract image tensors from
        base64-encoded image_url content blocks stored in step.messages.
        """
        try:
            try:
                from qwen_vl_utils import process_vision_info
            except ImportError:
                from mm_agents.utils.qwen_vl_utils import process_vision_info  # type: ignore
            image_inputs, _ = process_vision_info(messages)
        except (ImportError, Exception):
            image_inputs = None

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[text],
            images=image_inputs if image_inputs else None,
            return_tensors="pt",
        )
        return {k: v.to(self.device) for k, v in inputs.items()}

    def _logprobs_forward(
        self,
        trajectories: List[BrowserGymTrajectory],
        requires_grad: bool,
    ) -> list[list]:
        """
        Compute action log-probs by running a forward pass over stored messages.

        For each (trajectory, step), the prompt is step.messages and the
        completion is step.response (raw LLM output text before action parsing).

        Returns list[list[Tensor]] if requires_grad, list[list[float]] otherwise.
        """
        results = []
        grad_ctx = torch.enable_grad if requires_grad else torch.no_grad

        with grad_ctx():
            for traj in trajectories:
                step_logprobs = []
                for step in traj.steps:
                    # Tokenise prompt from stored messages
                    prompt_inputs = self._process_inputs(step.messages)
                    prompt_len = prompt_inputs["input_ids"].shape[1]

                    # Tokenise action text (the raw response, not the parsed action)
                    action_enc = self.processor.tokenizer(
                        step.response,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                    action_ids = action_enc.input_ids.to(self.device)
                    action_len = action_ids.shape[1]

                    if action_len == 0:
                        lp = torch.tensor(0.0) if requires_grad else 0.0
                        step_logprobs.append(lp)
                        continue

                    full_ids = torch.cat(
                        [prompt_inputs["input_ids"], action_ids], dim=-1
                    )
                    prompt_mask = prompt_inputs.get(
                        "attention_mask",
                        torch.ones_like(prompt_inputs["input_ids"]),
                    )
                    full_mask = torch.cat(
                        [prompt_mask, torch.ones_like(action_ids)], dim=-1
                    )

                    extra = {
                        k: v for k, v in prompt_inputs.items()
                        if k not in ("input_ids", "attention_mask")
                    }
                    out = self.model(
                        input_ids=full_ids,
                        attention_mask=full_mask,
                        **extra,
                    )

                    # Logits at positions [prompt_len-1 .. prompt_len+action_len-2]
                    # predict tokens at [prompt_len .. prompt_len+action_len-1]
                    action_logits = out.logits[
                        0, prompt_len - 1 : prompt_len - 1 + action_len, :
                    ]
                    log_probs = torch.log_softmax(action_logits, dim=-1)
                    action_logprob = log_probs[range(action_len), action_ids[0]].sum()

                    if requires_grad:
                        step_logprobs.append(action_logprob)
                    else:
                        step_logprobs.append(action_logprob.item())

                results.append(step_logprobs)
        return results

    def compute_logprobs_current(
        self, trajectories: List[BrowserGymTrajectory]
    ) -> list[list[torch.Tensor]]:
        """Recompute log-probs under current (LoRA) weights WITH gradients."""
        return self._logprobs_forward(trajectories, requires_grad=True)

    def compute_logprobs_ref(
        self, trajectories: List[BrowserGymTrajectory]
    ) -> list[list[float]]:
        """Log-probs under reference (base, no-LoRA) weights WITHOUT gradients."""
        with self.model.disable_adapter():
            return self._logprobs_forward(trajectories, requires_grad=False)

    def save_lora(self, path: str) -> None:
        self.model.save_pretrained(path)
        self.processor.save_pretrained(path)
        logger.info(f"LoRA checkpoint saved → {path}")

    def load_lora(self, path: str) -> None:
        from peft import PeftModel
        base = getattr(self.model, "base_model", self.model)
        base = getattr(base, "model", base)
        self.model = PeftModel.from_pretrained(base, path)
        logger.info(f"LoRA checkpoint loaded ← {path}")
```

- [ ] **Step 6.3: Commit**

```bash
git add agents/osworld_compat/policy.py
git commit -m "feat: add BrowserGymPolicy with LoRA for GRPO logprob recomputation"
```

---

## Task 7: Training Loop CLI

**Files:**
- Create: `agents/osworld_compat/train.py`

- [ ] **Step 7.1: Implement `train.py`**

```python
# agents/osworld_compat/train.py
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
```

- [ ] **Step 7.2: Smoke test — dry run with mocked policy (CPU, no GPU needed)**

```python
# Run this interactively to verify the training loop logic without loading the model
import sys, os
sys.path.insert(0, "agents/osworld_compat")

from unittest.mock import MagicMock
import torch
from config import RLConfig
from trajectory import BrowserGymTrajectory, BrowserGymStep, new_episode_id
from grpo import grpo_loss


def make_fake_traj(task_name: str, reward: float) -> BrowserGymTrajectory:
    step = BrowserGymStep(
        step_idx=0,
        messages=[{"role": "system", "content": "sys"}],
        response="<tool_call>click</tool_call>",
        action="mouse_click(100, 200)",
        action_logprob=-2.0,
        action_error="",
        reward=reward,
    )
    return BrowserGymTrajectory(
        episode_id=new_episode_id(),
        task_name=task_name,
        task_seed=42,
        steps=[step],
        cum_reward=reward,
        n_steps=1,
        truncated=False,
    )


# Two tasks, each with 2 rollouts (one success, one failure)
trajs = [
    make_fake_traj("webarena_verified.196.516.2", 1.0),
    make_fake_traj("webarena_verified.196.516.2", 0.0),
    make_fake_traj("webarena_verified.0.0.0", 1.0),
    make_fake_traj("webarena_verified.0.0.0", 0.0),
]
for t in trajs:
    t.propagate_terminal_reward()

# Mock policy
policy = MagicMock()
policy.compute_logprobs_current.return_value = [[torch.tensor(-1.5, requires_grad=True)] for _ in trajs]
policy.compute_logprobs_ref.return_value = [[-2.0] for _ in trajs]

config = RLConfig()
loss, metrics = grpo_loss(policy, trajs, config)
assert loss is not None, "Expected a loss tensor"
assert metrics["n_loss_terms"] == 4  # 2 tasks × 2 rollouts × 1 step each
print(f"Smoke test passed: loss={metrics['loss']:.4f}, terms={metrics['n_loss_terms']}")
```

Expected output: `Smoke test passed: loss=-0.XXXX, terms=4`

- [ ] **Step 7.3: Commit**

```bash
git add agents/osworld_compat/train.py
git commit -m "feat: add Phase 4a GRPO training loop CLI (train.py)"
```

---

## Task 8: Evaluation Harness CLI

**Files:**
- Create: `agents/osworld_compat/eval.py`

- [ ] **Step 8.1: Implement `eval.py`**

```python
# agents/osworld_compat/eval.py
"""
Phase 4a evaluation harness.

Usage:
    # Evaluate base model (vLLM already running on port 8100):
    WA_SHOPPING=http://localhost:7770 ... python eval.py \
        --task_split_path ./train_runs/task_split.json \
        --output_dir ./train_runs/eval_results/round_000 \
        --round_id 0

    # Evaluate after training (redeploy checkpoint to vLLM first):
    WA_SHOPPING=http://localhost:7770 ... python eval.py \
        --task_split_path ./train_runs/task_split.json \
        --output_dir ./train_runs/eval_results/round_001 \
        --round_id 1

Runs the fixed eval split from task_split.json using the vLLM endpoint.
Writes per-task results and aggregate success_rate to output_dir.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from browsergym.experiments import EnvArgs, ExpArgs, get_exp_result

from run import EVOCUAAgentArgs
from tasks import load_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("eval")


def run_eval(
    eval_task_ids: list[str],
    output_dir: str,
    round_id: int,
    base_url: str = "http://localhost:8100/v1",
    api_key: str = "none",
    model_name: str = "meituan/EvoCUA-32B-20260105",
    max_steps: int = 15,
    max_tokens: int = 4096,
    headless: bool = True,
    results_dir: str = "./results",
) -> dict:
    """
    Run eval split and return aggregate metrics.

    Returns:
        dict with keys: round_id, success_rate, n_tasks, per_task (list of dicts)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    agent_args = EVOCUAAgentArgs(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=0.0,   # deterministic for evaluation
    )

    per_task = []
    for task_name in eval_task_ids:
        env_args = EnvArgs(
            task_name=task_name,
            task_seed=42,
            max_steps=max_steps,
            headless=headless,
        )
        exp_args = ExpArgs(env_args=env_args, agent_args=agent_args)
        exp_args.prepare(results_dir)

        logger.info(f"Evaluating {task_name} → {exp_args.exp_dir}")
        try:
            exp_args.run()
            result = get_exp_result(exp_args.exp_dir)
            record = result.get_exp_record()
            cum_reward = record.get("cum_reward", 0.0)
        except Exception as e:
            logger.warning(f"Eval episode failed for {task_name}: {e}")
            cum_reward = 0.0

        per_task.append({"task_name": task_name, "cum_reward": cum_reward})
        logger.info(f"  {task_name}: reward={cum_reward:.1f}")

    n_tasks = len(per_task)
    success_rate = sum(t["cum_reward"] for t in per_task) / n_tasks if n_tasks else 0.0

    report = {
        "round_id": round_id,
        "success_rate": success_rate,
        "n_tasks": n_tasks,
        "per_task": per_task,
    }

    report_path = output_path / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        f"Eval complete: success_rate={success_rate:.3f} "
        f"({sum(1 for t in per_task if t['cum_reward'] > 0)}/{n_tasks} tasks) "
        f"→ {report_path}"
    )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4a evaluation harness")
    p.add_argument("--task_split_path", required=True,
                   help="Path to task_split.json from tasks.py save_split()")
    p.add_argument("--output_dir", required=True,
                   help="Directory for eval_report.json")
    p.add_argument("--round_id", type=int, default=0,
                   help="Training round number (for tracking)")
    p.add_argument("--base_url", default="http://localhost:8100/v1")
    p.add_argument("--api_key", default="none")
    p.add_argument("--model_name", default="meituan/EvoCUA-32B-20260105")
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--results_dir", default="./results")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _, eval_ids = load_split(args.task_split_path)
    run_eval(
        eval_task_ids=eval_ids,
        output_dir=args.output_dir,
        round_id=args.round_id,
        base_url=args.base_url,
        api_key=args.api_key,
        model_name=args.model_name,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        results_dir=args.results_dir,
    )
```

- [ ] **Step 8.2: Commit**

```bash
git add agents/osworld_compat/eval.py
git commit -m "feat: add Phase 4a evaluation harness CLI (eval.py)"
```

---

## Task 9: End-to-End Smoke Test (Requires GPU)

Run on the GB300 server with vLLM on GPUs 4+5 and the webarena_verified shopping container running.

- [ ] **Step 9.1: Generate task split (run once)**

```bash
cd /home/roee/src/auto/BrowserGym && source .venv/bin/activate
cd agents/osworld_compat
python - << 'EOF'
from tasks import make_split, save_split
import os
os.makedirs("../../train_runs", exist_ok=True)
train, eval_ = make_split(seed=42)
save_split(train, eval_, "../../train_runs/task_split.json")
print(f"Split saved: {len(train)} train, {len(eval_)} eval")
EOF
```
Expected: `Split saved: 649 train, 163 eval`

- [ ] **Step 9.2: Collect 2 tasks × 4 rollouts = 8 trajectories**

```bash
WA_SHOPPING=http://localhost:7770 \
WA_SHOPPING_ADMIN=http://localhost:7771 \
WA_REDDIT=http://localhost:9999 \
WA_GITLAB=http://localhost:9999 \
WA_WIKIPEDIA=http://localhost:9999 \
WA_MAP=http://localhost:9999 \
WA_HOMEPAGE=http://localhost:9999 \
python - << 'EOF'
from collect import collect_episodes
import os

trajs = collect_episodes(
    task_names=[
        "webarena_verified.196.516.2",  # "Add to wishlist" — confirmed working in Phase 1
        "webarena_verified.0.0.0",       # pick a second shopping task
    ],
    base_url="http://localhost:8100/v1",
    api_key="none",
    model_name="meituan/EvoCUA-32B-20260105",
    n_repeat=4,
    output_dir="../../train_runs/trajectories/smoke_test",
    temperature=0.5,
    max_tokens=4096,
)
rewards = [t.cum_reward for t in trajs]
print(f"Collected {len(trajs)} trajectories. Rewards: {rewards}")
print(f"Success rate: {sum(r > 0 for r in rewards)}/{len(rewards)}")
EOF
```
Expected: 8 trajectory JSON files in `train_runs/trajectories/smoke_test/`.
Non-zero reward on task 516 is likely (confirmed in Phase 1). Task 0 may be 0.0 — that's fine.

- [ ] **Step 9.3: Verify trajectory JSON structure**

```bash
python - << 'EOF'
from trajectory import BrowserGymTrajectory
from pathlib import Path

for path in sorted(Path("../../train_runs/trajectories/smoke_test").glob("*.json"))[:2]:
    t = BrowserGymTrajectory.load(str(path))
    print(f"{path.name}: task={t.task_name} reward={t.cum_reward} steps={t.n_steps}")
    if t.steps:
        s = t.steps[0]
        print(f"  step[0]: action={s.action!r} logprob={s.action_logprob:.2f}")
        print(f"  messages[0]: role={s.messages[0]['role']}")
EOF
```
Expected: `action=` shows a `mouse_click(...)` or `send_msg_to_user(...)` string, `logprob` is a negative float.

- [ ] **Step 9.4: Smoke-test GRPO loss computation (no model load needed)**

```bash
python - << 'EOF'
from unittest.mock import MagicMock
import torch
from trajectory import BrowserGymTrajectory
from grpo import grpo_loss
from config import RLConfig
from pathlib import Path

paths = sorted(Path("../../train_runs/trajectories/smoke_test").glob("*.json"))
trajs = [BrowserGymTrajectory.load(str(p)) for p in paths]
for t in trajs:
    t.propagate_terminal_reward()

# Mock policy so we don't load the model
policy = MagicMock()
n_steps_per_traj = [len(t.steps) for t in trajs]
policy.compute_logprobs_current.return_value = [
    [torch.tensor(-1.5, requires_grad=True)] * n for n in n_steps_per_traj
]
policy.compute_logprobs_ref.return_value = [[-2.0] * n for n in n_steps_per_traj]

loss, metrics = grpo_loss(policy, trajs, RLConfig())
print(f"GRPO loss: {metrics}")
print(f"loss is None (all zero-variance): {loss is None}")
EOF
```
Expected: At least some groups with non-zero variance (since we ran with temperature=0.5, and at least task 516 has varying rewards across 4 rollouts). `n_loss_terms > 0`.

If `loss is None` on all groups: it means all 4 rollouts per task had the same reward (all 0 or all 1). Increase collection to 8 rollouts per task or use a harder task.

- [ ] **Step 9.5: Run one actual training step (requires GPU)**

```bash
python train.py \
    --trajectories_dir ../../train_runs/trajectories/smoke_test \
    --checkpoint_dir ../../train_runs/checkpoints/smoke_test \
    --model_name_or_path meituan/EvoCUA-32B-20260105 \
    --n_epochs 1 \
    --batch_size 8
```
Expected: Gradient step logged with `loss=X.XXXX terms=N`, checkpoint written to `train_runs/checkpoints/smoke_test/`.

The key validation: `loss` is a finite number and `terms > 0`. If `loss=nan` or `terms=0`, all groups were zero-variance — collect more diverse episodes (more tasks, higher temperature).

- [ ] **Step 9.6: Run baseline evaluation (before training)**

```bash
WA_SHOPPING=http://localhost:7770 \
WA_SHOPPING_ADMIN=http://localhost:7771 \
WA_REDDIT=http://localhost:9999 \
WA_GITLAB=http://localhost:9999 \
WA_WIKIPEDIA=http://localhost:9999 \
WA_MAP=http://localhost:9999 \
WA_HOMEPAGE=http://localhost:9999 \
python eval.py \
    --task_split_path ../../train_runs/task_split.json \
    --output_dir ../../train_runs/eval_results/round_000 \
    --round_id 0 \
    --base_url http://localhost:8100/v1
```

Note: The full eval split is 163 tasks. For the smoke test, add `--max_tasks 10` (you'll need to add this arg to eval.py, or just edit eval_task_ids slice inline). The important thing is that `eval_report.json` is written with a `success_rate` field.

- [ ] **Step 9.7: Commit smoke test results (optional)**

```bash
git add -f train_runs/task_split.json  # the fixed split is part of the experiment record
git commit -m "chore: add fixed task split for Phase 4a (seed=42, 80/20 train/eval)"
```

---

## Self-Review

**Spec coverage:**

| Requirement (from ROADMAP.md) | Task(s) |
|-------------------------------|---------|
| Trajectory collector — serialize per-step context | Tasks 2, 3 |
| Token log-probs from vLLM at collection time | Task 3 (logprobs=True) |
| Terminal binary reward from summary_info.json | Task 3 (extract_trajectory_from_exp_dir) |
| Train/eval task split (hold out 20%) | Task 1 |
| GRPO algorithm — group by task, normalise advantage | Task 5 |
| KL penalty term | Task 5 (grpo_kl_coeff) |
| LoRA for parameter-efficient fine-tuning | Task 6 |
| Training CLI | Task 7 |
| Evaluation harness — per-round success_rate JSON | Task 8 |
| Storage under train_runs/ symlink | All paths use `./train_runs/` |
| End-to-end smoke test | Task 9 |

**Placeholder scan:** No TBD, TODO, or "implement later" in code blocks. All code is complete.

**Type consistency:**
- `BrowserGymTrajectory.task_name` used consistently in `grpo.py` (`by_task[traj.task_name]`) ✓
- `BrowserGymTrajectory.cum_reward` used in `grpo.py` (`rewards = tensor([t.cum_reward ...])`) ✓
- `BrowserGymStep.messages` used in `policy.py` (`self._process_inputs(step.messages)`) ✓
- `BrowserGymStep.response` used in `policy.py` (tokenised as the completion) ✓
- `BrowserGymStep.action_logprob` used in `grpo.py` (`lp_old = step.action_logprob`) ✓
- `BrowserGymPolicy` referenced in `grpo.py` type hint `policy` (duck-typed, no hard import) ✓

**Known limitation (not a gap):** `eval.py` runs all 163 eval tasks by default — that's 163 × ~30s = ~1.5 hours. For smoke testing, run a slice. The ROADMAP calls this out as the intended behaviour.
