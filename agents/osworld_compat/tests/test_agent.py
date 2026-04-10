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


def test_parse_action_from_json_block(agent):
    """32B EVOCUA emits ```json {action, action_args} ``` — parser must handle it."""
    response = (
        'thinking...\n\n```json\n'
        '{\n  "action": "mouse_click",\n  "action_args": {"x": [658.0], "y": [26.0]}\n}\n'
        '```'
    )
    result = agent._parse_action(response)
    assert result == "mouse_click(658.0, 26.0)"


def test_parse_action_json_block_string_arg(agent):
    """String args must be quoted in the output action string."""
    response = '```json\n{"action": "keyboard_type", "action_args": {"text": ["hello"]}}\n```'
    assert agent._parse_action(response) == 'keyboard_type("hello")'


def test_parse_action_json_retrieve_format(agent):
    """RETRIEVE completion JSON → send_msg_to_user with the retrieved answer."""
    response = (
        'The answer is order 180.\n\n```json\n'
        '{"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["000000180"]}\n'
        '```'
    )
    assert agent._parse_action(response) == 'send_msg_to_user("000000180")'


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


from agent import VLLMOsworldAgent


@pytest.fixture
def vllm_agent():
    return VLLMOsworldAgent(
        model_name="test-model",
        base_url="http://localhost:8000/v1",
        api_key="none",
    )


def test_vllm_agent_uses_openai_image_format(vllm_agent):
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "[button] Submit",
        "goal": "Click submit",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = vllm_agent._build_user_message(obs)
    assert any(b.get("type") == "image_url" for b in blocks)
    assert not any(b.get("type") == "image" for b in blocks)


def test_vllm_agent_prepends_system_prompt(vllm_agent):
    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        mock_resp = MagicMock()
        mock_resp.choices[0].message.content = "```action\nmouse_click(1,1)\n```"
        return mock_resp

    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "",
        "goal": "test",
        "last_action": "",
        "last_action_error": "",
    }
    with patch.object(vllm_agent._client.chat.completions, "create", side_effect=fake_create):
        vllm_agent.get_action(obs)

    assert captured["messages"][0]["role"] == "system"
    assert len(captured["messages"][0]["content"]) > 0


def test_vllm_agent_returns_parsed_action(vllm_agent):
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "[button] Go",
        "goal": "Click go",
        "last_action": "",
        "last_action_error": "",
    }
    mock_resp = MagicMock()
    mock_resp.choices[0].message.content = "```action\nmouse_click(300, 400)\n```"
    with patch.object(vllm_agent._client.chat.completions, "create", return_value=mock_resp):
        action, info = vllm_agent.get_action(obs)
    assert action == "mouse_click(300, 400)"
    assert info.extra_info["response"] == "```action\nmouse_click(300, 400)\n```"


def test_vllm_agent_default_params():
    agent = VLLMOsworldAgent(model_name="evocua-32b", base_url="http://x", api_key="k")
    assert agent._max_tokens == 32768
    assert agent._temperature == 0.0
    assert agent._top_p == 0.9
    assert agent._resize_for_qwen is True
