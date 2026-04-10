import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from agent import ClaudeOsworldAgent


@pytest.fixture
def agent():
    return ClaudeOsworldAgent(model_name="claude-sonnet-4-6")


@pytest.fixture
def raw_obs():
    return {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_object": {},
        "dom_object": {},
        "goal": "Find the price of the red shirt",
        "last_action": "",
        "last_action_error": "",
        "chat_messages": [],
        "goal_object": [],
        "open_pages_urls": ["http://localhost:7770"],
        "open_pages_titles": ["Shopping"],
        "active_page_index": 0,
        "elapsed_time": 0.0,
        "focused_element_bid": None,
    }


def test_obs_preprocessor_includes_screenshot(agent, raw_obs):
    with patch("agent.flatten_axtree_to_str", return_value="[button] Add to cart"):
        result = agent.obs_preprocessor(raw_obs)
    assert result["screenshot"] is raw_obs["screenshot"]


def test_obs_preprocessor_linearizes_axtree(agent, raw_obs):
    with patch("agent.flatten_axtree_to_str", return_value="[button] Add to cart"):
        result = agent.obs_preprocessor(raw_obs)
    assert result["axtree_txt"] == "[button] Add to cart"


def test_obs_preprocessor_excludes_dom_object(agent, raw_obs):
    with patch("agent.flatten_axtree_to_str", return_value=""):
        result = agent.obs_preprocessor(raw_obs)
    assert "dom_object" not in result
    assert "axtree_object" not in result


def test_parse_action_from_code_block(agent):
    response = "I'll click the button.\n```action\nmouse_click(456, 123)\n```"
    assert agent._parse_action(response) == "mouse_click(456, 123)"


def test_parse_action_fallback_last_line(agent):
    assert agent._parse_action("thinking...\nmouse_click(100, 200)") == "mouse_click(100, 200)"


def test_parse_action_noop_on_empty(agent):
    assert agent._parse_action("") == "noop()"


def test_get_action_calls_llm_and_returns_parsed_action(agent):
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "[button] Submit",
        "goal": "Click submit",
        "last_action": "",
        "last_action_error": "",
    }
    with patch.object(agent, "_call_llm", return_value="```action\nmouse_click(512, 400)\n```"):
        action, info = agent.get_action(obs)
    assert action == "mouse_click(512, 400)"
    # AgentInfo stores response in extra_info dict; "response" is not a direct attribute
    # so `"response" in info` (which uses AgentInfo.__contains__ / hasattr) would be False.
    # We check info.extra_info["response"] instead.
    assert info.extra_info["response"] == "```action\nmouse_click(512, 400)\n```"


def test_reset_clears_history(agent):
    agent._history = [{"role": "user", "content": "something"}]
    agent.reset()
    assert agent._history == []


def test_build_user_message_hook_is_called(agent):
    """get_action must call self._build_user_message, not build_user_message directly."""
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "[button] Submit",
        "goal": "Click submit",
        "last_action": "",
        "last_action_error": "",
    }
    called = []
    original = agent._build_user_message
    agent._build_user_message = lambda o: called.append(o) or original(o)
    with patch.object(agent, "_call_llm", return_value="```action\nmouse_click(1,1)\n```"):
        agent.get_action(obs)
    assert len(called) == 1
