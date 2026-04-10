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
