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
