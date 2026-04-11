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


from agent import EVOCUAOsworldAgent
import json as _json


@pytest.fixture
def evocua_agent():
    return EVOCUAOsworldAgent(
        model_name="meituan/EvoCUA-32B-20260105",
        base_url="http://localhost:8100/v1",
        api_key="none",
    )


def _tool_call(action: str, **kwargs) -> str:
    """Build a raw EVOCUA <tool_call> response string."""
    args = {"action": action, **kwargs}
    return f"Action: do it.\n<tool_call>\n{_json.dumps({'name': 'computer_use', 'arguments': args})}\n</tool_call>"


def test_evocua_parse_left_click(evocua_agent):
    response = _tool_call("left_click", coordinate=[628, 922])
    assert evocua_agent._parse_action(response) == "mouse_click(628, 922)"


def test_evocua_parse_double_click(evocua_agent):
    response = _tool_call("double_click", coordinate=[300, 400])
    assert evocua_agent._parse_action(response) == "mouse_dblclick(300, 400)"


def test_evocua_parse_right_click(evocua_agent):
    response = _tool_call("right_click", coordinate=[100, 200])
    assert evocua_agent._parse_action(response) == "mouse_click(100, 200, button='right')"


def test_evocua_parse_type(evocua_agent):
    response = _tool_call("type", text="hello world")
    assert evocua_agent._parse_action(response) == "keyboard_type('hello world')"


def test_evocua_parse_key(evocua_agent):
    response = _tool_call("key", keys=["ctrl", "l"])
    assert evocua_agent._parse_action(response) == 'keyboard_press("ctrl+l")'


def test_evocua_parse_scroll(evocua_agent):
    response = _tool_call("scroll", coordinate=[500, 300], pixels=200)
    assert evocua_agent._parse_action(response) == "scroll_at(500, 300, 0, -20000)"


def test_evocua_parse_scroll_no_coordinate(evocua_agent):
    """Model sometimes omits coordinate on scroll — must fall back to viewport centre."""
    response = _tool_call("scroll", pixels=-500)
    assert evocua_agent._parse_action(response) == "scroll_at(500, 500, 0, 50000)"


def test_evocua_terminate_retrieved_data_in_args(evocua_agent):
    """terminate with retrieved_data in tool_call args → use it directly, not prose."""
    tc_json = _json.dumps({
        "name": "computer_use",
        "arguments": {"action": "terminate", "status": "success",
                      "retrieved_data": [{"status": "Canceled", "arrival_date": None}]}
    })
    # Model emits stray </think> and Action: line before tool_call — should be ignored
    response = (
        'The order is canceled.\n</think>\n\n'
        'Action: Task completed.\n'
        f'<tool_call>\n{tc_json}\n</tool_call>'
    )
    action = evocua_agent._parse_action(response)
    assert action.startswith("send_msg_to_user(")
    msg = eval(action[len("send_msg_to_user("):-1])
    parsed = _json.loads(msg)
    assert parsed["task_type"] == "RETRIEVE"
    assert parsed["status"] == "SUCCESS"
    assert parsed["retrieved_data"] == [{"status": "Canceled", "arrival_date": None}]


def test_evocua_terminate_retrieved_data_none_in_args(evocua_agent):
    """terminate with retrieved_data=null in args → MUTATE format."""
    tc_json = _json.dumps({
        "name": "computer_use",
        "arguments": {"action": "terminate", "status": "success", "retrieved_data": None}
    })
    response = f"<think>done</think>\n<tool_call>\n{tc_json}\n</tool_call>"
    action = evocua_agent._parse_action(response)
    msg = eval(action[len("send_msg_to_user("):-1])
    parsed = _json.loads(msg)
    assert parsed["task_type"] == "MUTATE"
    assert parsed["retrieved_data"] is None


def test_evocua_terminate_stray_close_think_stripped(evocua_agent):
    """Stray </think> and Action: line before <tool_call> must be stripped from prose answer."""
    tc_json = _json.dumps({"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}})
    response = (
        '<think>reasoning</think>\n'
        'The answer is $42.\n</think>\n'
        'Action: Return the answer.\n'
        f'<tool_call>\n{tc_json}\n</tool_call>'
    )
    action = evocua_agent._parse_action(response)
    msg = eval(action[len("send_msg_to_user("):-1])
    parsed = _json.loads(msg)
    assert parsed["task_type"] == "RETRIEVE"
    # Stray </think> and Action: line must not appear in retrieved_data
    assert parsed["retrieved_data"] == ["The answer is $42."]


def test_evocua_terminate_success_no_prose_outputs_mutate_json(evocua_agent):
    """terminate(success) with no prose before <tool_call> → MUTATE format (no answer to report)."""
    # Bare tool_call with no preceding prose (e.g. only <think> blocks, which are stripped)
    tc_json = _json.dumps({"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}})
    response = f"<think>done</think>\n<tool_call>\n{tc_json}\n</tool_call>"
    action = evocua_agent._parse_action(response)
    assert action.startswith("send_msg_to_user(")
    msg = eval(action[len("send_msg_to_user("):-1])
    parsed = _json.loads(msg)
    assert parsed["task_type"] == "MUTATE"
    assert parsed["status"] == "SUCCESS"
    assert parsed["retrieved_data"] is None


def test_evocua_terminate_success_with_prose_outputs_retrieve_json(evocua_agent):
    """terminate(success) with prose answer → RETRIEVE format with retrieved_data list."""
    tc_json = _json.dumps({"name": "computer_use", "arguments": {"action": "terminate", "status": "success"}})
    answer = "The total cost of the latest order is $754.99."
    response = f"<think>I looked at the orders page.</think>\n{answer}\n<tool_call>\n{tc_json}\n</tool_call>"
    action = evocua_agent._parse_action(response)
    assert action.startswith("send_msg_to_user(")
    msg = eval(action[len("send_msg_to_user("):-1])
    parsed = _json.loads(msg)
    assert parsed["task_type"] == "RETRIEVE"
    assert parsed["status"] == "SUCCESS"
    assert parsed["retrieved_data"] == [answer]


def test_evocua_terminate_failure_reports_infeasible(evocua_agent):
    response = _tool_call("terminate", status="failure")
    assert evocua_agent._parse_action(response) == 'report_infeasible("Task cannot be completed.")'


def test_evocua_uses_s2_system_prompt(evocua_agent):
    """EVOCUAOsworldAgent must use the native S2 tool_call system prompt."""
    assert "<tool_call>" in evocua_agent._system_prompt
    assert "computer_use" in evocua_agent._system_prompt


def test_evocua_system_prompt_matches_osworld_structure(evocua_agent):
    """System prompt must use json.dumps tools_def (OSWorld exact format), full action list."""
    import json as _json
    prompt = evocua_agent._system_prompt
    # Must use json.dumps format (not hand-crafted XML with <tool> tags)
    assert "<tool>" not in prompt, "Prompt uses old hand-crafted XML — should use json.dumps"
    # Full OSWorld action list must be present
    for action in ["mouse_move", "triple_click", "wait", "key_down", "key_up", "left_click_drag"]:
        assert action in prompt, f"Missing OSWorld action: {action}"
    # Must have the desktop→web adaptation
    assert "web browser" in prompt
    assert "desktop GUI" not in prompt


def test_evocua_parse_scroll_magnitude(evocua_agent):
    """Scroll pixels must be scaled by 100: pyautogui clicks → CSS pixels."""
    import json as _json
    tc = _json.dumps({"name": "computer_use", "arguments": {"action": "scroll", "coordinate": [500, 400], "pixels": -3.0}})
    response = f"Action: scroll.\n<tool_call>\n{tc}\n</tool_call>"
    action = evocua_agent._parse_action(response)
    # pixels=-3 → dy = 3*100 = 300 (scroll down 300 CSS px)
    assert action == "scroll_at(500, 400, 0, 300.0)"


def test_evocua_user_message_no_axtree(evocua_agent):
    """EVOCUAOsworldAgent user message must be screenshot-only (no AXTree)."""
    obs = {
        "screenshot": __import__("numpy").zeros((720, 1280, 3), dtype=__import__("numpy").uint8),
        "axtree_txt": "[button] Add to cart [role=button]",
        "goal": "Add item to wishlist",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = evocua_agent._build_user_message(obs)
    text_blocks = [b for b in blocks if b.get("type") == "text"]
    assert all("AXTree" not in b["text"] and "Accessibility" not in b["text"] for b in text_blocks)
