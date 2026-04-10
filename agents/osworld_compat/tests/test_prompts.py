import numpy as np

from prompts import build_system_prompt, build_user_message


def _make_action_set():
    from browsergym.core.action.highlevel import HighLevelActionSet
    from browsergym.core.action import functions
    from click_fix import mouse_click

    return HighLevelActionSet(
        subsets=["nav", "tab", "infeas", "custom"],
        custom_actions=[
            mouse_click,
            functions.keyboard_type,
            functions.keyboard_press,
            functions.scroll_at,
        ],
        strict=False,
        multiaction=False,
    )


def test_system_prompt_contains_mouse_click():
    prompt = build_system_prompt(_make_action_set())
    assert "mouse_click" in prompt


def test_system_prompt_contains_output_format_instruction():
    prompt = build_system_prompt(_make_action_set())
    assert "```action" in prompt or "action" in prompt.lower()


def test_user_message_contains_goal():
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "[button] Submit",
        "goal": "Click the submit button",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = build_user_message(obs)
    text_content = " ".join(
        b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text"
    )
    assert "Click the submit button" in text_content


def test_user_message_contains_axtree():
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "[button] Add to cart",
        "goal": "Add item",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = build_user_message(obs)
    text_content = " ".join(
        b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text"
    )
    assert "Add to cart" in text_content


def test_user_message_includes_screenshot_image_block():
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "",
        "goal": "do something",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = build_user_message(obs)
    image_blocks = [b for b in blocks if isinstance(b, dict) and b.get("type") == "image"]
    assert len(image_blocks) == 1


def test_user_message_includes_last_action_error():
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "",
        "goal": "do something",
        "last_action": "mouse_click(0, 0)",
        "last_action_error": "Element not found",
    }
    blocks = build_user_message(obs)
    text_content = " ".join(
        b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text"
    )
    assert "Element not found" in text_content
