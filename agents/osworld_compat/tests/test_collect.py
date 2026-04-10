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
