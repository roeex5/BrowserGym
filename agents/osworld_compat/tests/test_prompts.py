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


from prompts import build_user_message_openai, _qwen_smart_resize


def test_smart_resize_output_multiples_of_factor():
    h, w = _qwen_smart_resize(768, 1024)
    assert h % 32 == 0
    assert w % 32 == 0


def test_smart_resize_preserves_approximate_aspect_ratio():
    h, w = _qwen_smart_resize(768, 1024)
    assert abs(w / h - 1024 / 768) < 0.1


def test_smart_resize_respects_max_pixels():
    h, w = _qwen_smart_resize(10000, 10000)
    assert h * w <= 16 * 16 * 4 * 12800


def test_openai_message_has_image_url_block():
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "",
        "goal": "do something",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = build_user_message_openai(obs)
    image_blocks = [b for b in blocks if b.get("type") == "image_url"]
    assert len(image_blocks) == 1
    assert image_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_openai_message_no_anthropic_source_block():
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "",
        "goal": "do something",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = build_user_message_openai(obs)
    assert not any(b.get("type") == "image" for b in blocks)


def test_openai_message_resized_dimensions_are_factor_multiples():
    # 800x600 is not a multiple of 32 — resize_for_qwen=True should fix that
    screenshot = np.zeros((600, 800, 3), dtype=np.uint8)
    obs = {
        "screenshot": screenshot,
        "axtree_txt": "",
        "goal": "test",
        "last_action": "",
        "last_action_error": "",
    }
    import base64, io
    from PIL import Image
    blocks = build_user_message_openai(obs, resize_for_qwen=True)
    url = blocks[0]["image_url"]["url"]
    b64_data = url.split(",", 1)[1]
    img = Image.open(io.BytesIO(base64.b64decode(b64_data)))
    assert img.width % 32 == 0
    assert img.height % 32 == 0


def test_openai_message_contains_goal():
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "",
        "goal": "Find the red button",
        "last_action": "",
        "last_action_error": "",
    }
    blocks = build_user_message_openai(obs)
    text = " ".join(b["text"] for b in blocks if b.get("type") == "text")
    assert "Find the red button" in text
