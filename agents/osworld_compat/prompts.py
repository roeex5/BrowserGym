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
