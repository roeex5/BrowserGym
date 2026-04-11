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


import json as _json

# ---------------------------------------------------------------------------
# EVOCUA S2 system prompt — mirrors OSWorld's exact structure.
# Only change from the OSWorld original: "desktop GUI" → "web browser" in the
# description, since we're running in a browser context not a desktop OS.
# The full action set (including mouse_move, triple_click, wait, key_down/up)
# is preserved so the model sees the same token distribution it was trained on.
# ---------------------------------------------------------------------------

_EVOCUA_S2_ACTION_DESCRIPTION = """\
* `key`: Performs key down presses on the arguments passed in order, then performs key releases in reverse order.
* `key_down`: Press and HOLD the specified key(s) down in order (no release). Use this for stateful holds like holding Shift while clicking.
* `key_up`: Release the specified key(s) in reverse order.
* `type`: Type a string of text on the keyboard.
* `mouse_move`: Move the cursor to a specified (x, y) pixel coordinate on the screen.
* `left_click`: Click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `left_click_drag`: Click and drag the cursor to a specified (x, y) pixel coordinate on the screen.
* `right_click`: Click the right mouse button at a specified (x, y) pixel coordinate on the screen.
* `middle_click`: Click the middle mouse button at a specified (x, y) pixel coordinate on the screen.
* `double_click`: Double-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `triple_click`: Triple-click the left mouse button at a specified (x, y) pixel coordinate on the screen.
* `scroll`: Performs a scroll of the mouse scroll wheel.
* `wait`: Wait specified seconds for the change to happen.
* `terminate`: Terminate the current task and report its completion status.\
"""

_EVOCUA_S2_DESCRIPTION = """\
Use a mouse and keyboard to interact with a computer, and take screenshots.
* This is a web browser. You must click on links and buttons to navigate pages.
* Some pages may take time to load or process actions, so you may need to wait and take successive screenshots to see the results of your actions. E.g. if you click on a link and a page doesn't load, try waiting and taking another screenshot.
* The screen's resolution is 1000x1000.
* Whenever you intend to move the cursor to click on an element like a link or button, you should consult a screenshot to determine the coordinates of the element before moving the cursor.
* If you tried clicking on a link or button but it failed to load even after waiting, try adjusting your cursor position so that the tip of the cursor visually falls on the element that you want to click.
* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. Don't click boxes on their edges unless asked.\
"""

_EVOCUA_S2_TOOLS_DEF = {
    "type": "function",
    "function": {
        "name_for_human": "computer_use",
        "name": "computer_use",
        "description": _EVOCUA_S2_DESCRIPTION,
        "parameters": {
            "properties": {
                "action": {
                    "description": _EVOCUA_S2_ACTION_DESCRIPTION,
                    "enum": [
                        "key", "type", "mouse_move", "left_click", "left_click_drag",
                        "right_click", "middle_click", "double_click", "triple_click",
                        "scroll", "wait", "terminate", "key_down", "key_up",
                    ],
                    "type": "string",
                },
                "keys": {"description": "Required only by `action=key`.", "type": "array"},
                "text": {"description": "Required only by `action=type`.", "type": "string"},
                "coordinate": {"description": "The x,y coordinates for mouse actions.", "type": "array"},
                "pixels": {"description": "The amount of scrolling.", "type": "number"},
                "time": {"description": "The seconds to wait.", "type": "number"},
                "status": {
                    "description": "The status of the task.",
                    "type": "string",
                    "enum": ["success", "failure"],
                },
            },
            "required": ["action"],
            "type": "object",
        },
        "args_format": "Format the arguments as a JSON object.",
    },
}

# Exact OSWorld S2 prompt template (verbatim), filled with our tools_def JSON.
_EVOCUA_S2_SYSTEM = """\
# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools_xml}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>

# Response format

Response format for every step:
1) Action: a short imperative describing what to do in the UI.
2) A single <tool_call>...</tool_call> block containing only the JSON: {{"name": <function-name>, "arguments": <args-json-object>}}.

Rules:
- Output exactly in the order: Action, <tool_call>.
- Be brief: one sentence for Action.
- Do not output anything else outside those parts.
- If finishing, use action=terminate in the tool call.""".format(
    tools_xml=_json.dumps(_EVOCUA_S2_TOOLS_DEF)
)


def build_system_prompt_evocua_s2() -> str:
    """Return the EVOCUA S2 system prompt for use with EvoCUA-32B/8B via vLLM.

    Mirrors the exact OSWorld S2 prompt structure (json.dumps tools_def, full action
    list, verbatim template) with only the context description changed from
    'desktop GUI' to 'web browser'.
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
