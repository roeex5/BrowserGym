import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from molmoweb_agent import MolmoWebAgent, MolmoWebAgentArgs, _build_prompt


# ---- Fixtures ----

@pytest.fixture
def agent():
    return MolmoWebAgent(
        model_name="allenai/MolmoWeb-8B",
        base_url="http://localhost:8000/v1",
        api_key="none",
    )


@pytest.fixture
def raw_obs():
    return {
        "screenshot": np.zeros((720, 1280, 3), dtype=np.uint8),
        "goal": "Find the price of the red shirt",
        "last_action": "",
        "last_action_error": "",
        "axtree_object": {},
        "dom_object": {},
        "chat_messages": [],
        "goal_object": [],
        "open_pages_urls": ["http://localhost:7770/catalog/product/view/id/1"],
        "open_pages_titles": ["Shopping"],
        "active_page_index": 0,
        "elapsed_time": 0.0,
        "focused_element_bid": None,
    }


# ---- obs_preprocessor ----

def test_obs_preprocessor_keeps_screenshot(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["screenshot"] is raw_obs["screenshot"]


def test_obs_preprocessor_extracts_page_url(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_url"] == "http://localhost:7770/catalog/product/view/id/1"


def test_obs_preprocessor_extracts_page_title(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_title"] == "Shopping"


def test_obs_preprocessor_extracts_page_index(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_index"] == 0


def test_obs_preprocessor_handles_numpy_page_index(agent, raw_obs):
    raw_obs["active_page_index"] = np.array([0])
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_index"] == 0


def test_obs_preprocessor_no_axtree_key(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert "axtree_txt" not in result
    assert "axtree_object" not in result


# ---- _build_prompt ----

def test_build_prompt_starts_with_system_token():
    prompt = _build_prompt("goal", [], 0, "title", "http://url")
    assert prompt.startswith("molmo_web_think:")


def test_build_prompt_contains_goal():
    prompt = _build_prompt("Find the red shirt", [], 0, "Shop", "http://shop.com")
    assert "Find the red shirt" in prompt


def test_build_prompt_contains_page_info():
    prompt = _build_prompt("goal", [], 1, "My Shop", "http://shop.com/page")
    assert "My Shop" in prompt
    assert "http://shop.com/page" in prompt
    assert "Page 1:" in prompt


def test_build_prompt_no_prior_steps_has_empty_previous_steps():
    prompt = _build_prompt("goal", [], 0, "title", "http://url")
    assert "# PREVIOUS STEPS" in prompt
    assert "Step 1" not in prompt


def test_build_prompt_includes_prior_steps():
    past = [{"index": 1, "thought": "I see a button", "action": "click(x=50.0, y=30.0)"}]
    prompt = _build_prompt("goal", past, 0, "title", "http://url")
    assert "I see a button" in prompt
    assert "click(x=50.0, y=30.0)" in prompt
    assert "Step 1" in prompt


def test_build_prompt_caps_past_steps_at_3():
    past = [{"index": i, "thought": f"thought {i}", "action": f"act{i}"} for i in range(1, 6)]
    prompt = _build_prompt("goal", past, 0, "title", "http://url")
    assert "thought 3" in prompt
    assert "thought 4" in prompt
    assert "thought 5" in prompt
    assert "thought 1" not in prompt
    assert "thought 2" not in prompt


# ---- action_set ----

def test_agent_has_action_set(agent):
    """ExpArgs.run() requires agent.action_set.to_python_code"""
    assert hasattr(agent, "action_set")
    assert callable(agent.action_set.to_python_code)


def test_action_set_code_includes_molmoweb_act(agent):
    code = agent.action_set.to_python_code("molmoweb_act('{}') ")
    assert "molmoweb_act" in code


# ---- get_action ----

def _make_mock_response(content: str) -> MagicMock:
    mock = MagicMock()
    mock.choices[0].message.content = content
    return mock


def test_get_action_returns_molmoweb_act_string(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    resp_json = json.dumps({"thought": "click it", "action": {"name": "click", "x": 50.0, "y": 30.0}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(resp_json)):
        action, info = agent.get_action(obs)
    assert action.startswith("molmoweb_act(")
    assert action.endswith(")")


def test_get_action_response_roundtrips_through_repr(agent, raw_obs):
    """eval(inner_arg) must equal the original response string."""
    obs = agent.obs_preprocessor(raw_obs)
    original = json.dumps({"thought": "test \n newline", "action": {"name": "noop"}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(original)):
        action, _ = agent.get_action(obs)
    inner = action[len("molmoweb_act("):-1]
    assert eval(inner) == original


def test_get_action_stores_response_in_agent_info(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    resp_json = json.dumps({"thought": "done", "action": {"name": "send_msg_to_user", "msg": "42"}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(resp_json)):
        _, info = agent.get_action(obs)
    assert info.extra_info["response"] == resp_json


def test_get_action_updates_past_actions(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    resp_json = json.dumps({"thought": "I see an input", "action": {"name": "keyboard_type", "text": "hello"}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(resp_json)):
        agent.get_action(obs)
    assert len(agent._past_actions) == 1
    assert agent._past_actions[0]["thought"] == "I see an input"
    assert agent._past_actions[0]["index"] == 1


def test_get_action_single_turn_message_list(agent, raw_obs):
    """Only one user message; no system message in the list."""
    obs = agent.obs_preprocessor(raw_obs)
    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        return _make_mock_response(json.dumps({"action": {"name": "noop"}}))

    with patch.object(agent._client.chat.completions, "create", side_effect=fake_create):
        agent.get_action(obs)

    assert len(captured["messages"]) == 1
    assert captured["messages"][0]["role"] == "user"


def test_get_action_second_call_prompt_includes_first_step(agent, raw_obs):
    """Step 1 thought must appear in the text prompt of step 2."""
    obs = agent.obs_preprocessor(raw_obs)
    prompts = []

    def fake_create(**kwargs):
        prompts.append(kwargs["messages"][0]["content"][0]["text"])
        return _make_mock_response(
            json.dumps({"thought": "first thought", "action": {"name": "noop"}})
        )

    with patch.object(agent._client.chat.completions, "create", side_effect=fake_create):
        agent.get_action(obs)
        agent.get_action(obs)

    assert "first thought" in prompts[1]
    assert "Step 1" in prompts[1]


def test_get_action_message_has_image_url_block(agent, raw_obs):
    """User message must contain an image_url content block."""
    obs = agent.obs_preprocessor(raw_obs)
    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        return _make_mock_response(json.dumps({"action": {"name": "noop"}}))

    with patch.object(agent._client.chat.completions, "create", side_effect=fake_create):
        agent.get_action(obs)

    content_blocks = captured["messages"][0]["content"]
    image_blocks = [b for b in content_blocks if b.get("type") == "image_url"]
    assert len(image_blocks) == 1
    assert image_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")


# ---- reset ----

def test_reset_clears_past_actions(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    with patch.object(agent._client.chat.completions, "create",
                      return_value=_make_mock_response(json.dumps({"action": {"name": "noop"}}))):
        agent.get_action(obs)
    assert len(agent._past_actions) == 1
    agent.reset()
    assert agent._past_actions == []


# ---- MolmoWebAgentArgs ----

def test_agent_args_make_agent():
    args = MolmoWebAgentArgs(
        model_name="allenai/MolmoWeb-8B",
        base_url="http://localhost:8000/v1",
        api_key="none",
        temperature=0.7,
        top_p=0.8,
        max_tokens=1024,
    )
    agent = args.make_agent()
    assert isinstance(agent, MolmoWebAgent)
    assert agent.model_name == "allenai/MolmoWeb-8B"
    assert agent._temperature == 0.7


def test_screenshot_to_b64_produces_valid_png():
    import base64
    from molmoweb_agent import _screenshot_to_b64
    screenshot = np.zeros((100, 100, 3), dtype=np.uint8)
    b64 = _screenshot_to_b64(screenshot)
    decoded = base64.b64decode(b64)
    assert decoded[:8] == b'\x89PNG\r\n\x1a\n'  # PNG magic bytes
