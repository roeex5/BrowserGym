"""System prompt and user message construction for the OSWorld-compatible agent."""

import base64
import io

import numpy as np
from PIL import Image

from browsergym.core.action.base import AbstractActionSet


def _image_to_base64_png(image: np.ndarray) -> str:
    img = Image.fromarray(image)
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGB")
    with io.BytesIO() as buf:
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()


def build_system_prompt(action_set: AbstractActionSet) -> str:
    """Return the system prompt string for the agent."""
    action_description = action_set.describe(with_long_description=True, with_examples=True)
    fence = "```"
    return f"""\
You are a web agent. You are given a screenshot of a browser and an accessibility tree.
Your task is to complete the goal by taking one action at a time.

The browser viewport resolution is 1000x1000. All (x, y) coordinates you output \
must be in the range 0-999, where (0, 0) is the top-left corner and (999, 999) \
is the bottom-right corner.

# Available Actions

{action_description}

# Output Format

Think step by step, then output your chosen action in a fenced code block tagged `action`:

{fence}action
mouse_click(456, 123)
{fence}

Only one action per response. Use `report_infeasible("reason")` if the task cannot be completed.
"""


def build_user_message(obs: dict) -> list[dict]:
    """Return a list of Claude API content blocks for the current observation."""
    blocks: list[dict] = []

    # Screenshot
    b64 = _image_to_base64_png(obs["screenshot"])
    blocks.append({
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": b64},
    })

    # Text: goal + last action/error + axtree
    text = f"**Task:** {obs['goal']}\n\n"
    if obs.get("last_action"):
        text += f"**Last action:** `{obs['last_action']}`\n"
    if obs.get("last_action_error"):
        text += f"**Last action error:** {obs['last_action_error']}\n"
    text += f"\n**Accessibility Tree:**\n{obs['axtree_txt']}\n\nWhat is your next action?"
    blocks.append({"type": "text", "text": text})

    return blocks


def _qwen_smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    max_pixels: int = 16 * 16 * 4 * 12800,
) -> tuple[int, int]:
    """Resize h/w to multiples of factor, bounded by max_pixels, preserving aspect ratio.

    Implements Qwen3-VL's required input constraint. factor=32 for S2 mode.
    max_pixels default ~98.3MP matches OSWorld EVOCUA config.
    """
    if height * width > max_pixels:
        scale = (max_pixels / (height * width)) ** 0.5
        height = int(height * scale)
        width = int(width * scale)
    height = max(factor, round(height / factor) * factor)
    width = max(factor, round(width / factor) * factor)
    return height, width


_EVOCUA_S2_TOOLS_XML = """\
<tool>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse and keyboard to interact with a computer, and take screenshots.\\n* This is a web browser. All coordinates are in the range 0-999, where (0,0) is the top-left and (999,999) is the bottom-right.\\n* The screen\\'s resolution is 1000x1000.", "parameters": {"properties": {"action": {"description": "* `left_click`: Click the left mouse button at a specified (x, y) coordinate.\\n* `right_click`: Click the right mouse button at a specified (x, y) coordinate.\\n* `double_click`: Double-click the left mouse button at a specified (x, y) coordinate.\\n* `scroll`: Scroll the mouse wheel at a specified (x, y) coordinate. Use `pixels` for scroll amount (positive=down, negative=up).\\n* `type`: Type a string of text on the keyboard.\\n* `key`: Press a key or key combination (e.g. \\'Return\\', \\'ctrl+l\\').\\n* `terminate`: Terminate the task. Use status=\\'success\\' when done, \\'failure\\' if infeasible.", "enum": ["left_click", "right_click", "double_click", "scroll", "type", "key", "terminate"], "type": "string"}, "coordinate": {"description": "Required for mouse actions. [x, y] in 0-999 range.", "type": "array"}, "pixels": {"description": "Scroll amount in pixels. Positive=down, negative=up.", "type": "number"}, "text": {"description": "Required for `type` action.", "type": "string"}, "keys": {"description": "Required for `key` action.", "type": "array"}, "status": {"description": "Required for `terminate`.", "enum": ["success", "failure"], "type": "string"}}, "required": ["action"], "type": "object"}}}
</tool>"""

_EVOCUA_S2_SYSTEM = """\
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
""" + _EVOCUA_S2_TOOLS_XML + """
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

# Response format

Response format for every step:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block containing only the JSON: {"name": <function-name>, "arguments": <args-json-object>}.

Rules:
- Output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything else outside those parts.
- If finishing, use action=terminate in the tool call."""


def build_system_prompt_evocua_s2() -> str:
    """Return the EVOCUA S2 system prompt for use with EvoCUA-32B/8B via vLLM.

    Uses the native OSWorld S2 prompt format with <tool_call> XML output.
    Coordinates are in 0-999 range (relative mode), matching our mouse_click convention.
    """
    return _EVOCUA_S2_SYSTEM


def build_user_message_evocua_s2(obs: dict) -> list[dict]:
    """Return OpenAI-compatible content blocks in EVOCUA S2 format.

    No AXTree — EVOCUA is screenshot-only. Goal is in the text block.
    """
    blocks: list[dict] = []

    # Screenshot (smart_resize for Qwen3-VL)
    img = Image.fromarray(obs["screenshot"])
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGB")
    h, w = _qwen_smart_resize(img.height, img.width)
    img = img.resize((w, h), Image.LANCZOS)
    with io.BytesIO() as buf:
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
    blocks.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{b64}"},
    })

    # Task instruction — no AXTree (EVOCUA is vision-only)
    text = f"Task: {obs['goal']}\n\nPlease generate the next move according to the screenshot and task."
    if obs.get("last_action"):
        text += f"\n\nPrevious action: {obs['last_action']}"
    if obs.get("last_action_error"):
        text += f"\nAction error: {obs['last_action_error']}"
    blocks.append({"type": "text", "text": text})

    return blocks


def build_user_message_openai(obs: dict, resize_for_qwen: bool = True) -> list[dict]:
    """Return OpenAI-compatible content blocks (image_url format).

    Use instead of build_user_message() when calling vLLM, TRL, or any
    OpenAI-compatible endpoint. When resize_for_qwen=True, applies smart_resize
    so image dimensions are multiples of 32 (required by Qwen3-VL tokenizer).
    """
    blocks: list[dict] = []

    # Screenshot — OpenAI image_url format
    img = Image.fromarray(obs["screenshot"])
    if img.mode in ("RGBA", "LA"):
        img = img.convert("RGB")
    if resize_for_qwen:
        h, w = _qwen_smart_resize(img.height, img.width)
        img = img.resize((w, h), Image.LANCZOS)
    with io.BytesIO() as buf:
        img.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
    blocks.append({
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{b64}"},
    })

    # Text: goal + last action/error + axtree  (identical to build_user_message)
    text = f"**Task:** {obs['goal']}\n\n"
    if obs.get("last_action"):
        text += f"**Last action:** `{obs['last_action']}`\n"
    if obs.get("last_action_error"):
        text += f"**Last action error:** {obs['last_action_error']}\n"
    text += f"\n**Accessibility Tree:**\n{obs['axtree_txt']}\n\nWhat is your next action?"
    blocks.append({"type": "text", "text": text})

    return blocks
