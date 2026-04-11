"""MolmoWeb-8B agent for BrowserGym — privileged reward source for GRPO training.

Implements BrowserGym's Agent ABC. Uses vLLM's OpenAI-compatible endpoint.
Single-turn prompting: step history is embedded in the text template, not in
the OpenAI messages list.

Env vars:
    OPENAI_BASE_URL  — vLLM endpoint (default: http://localhost:8000/v1)
    OPENAI_API_KEY   — API key (default: "none")
"""

import base64
import dataclasses
import io
import json
import logging
import os

import numpy as np
from PIL import Image

from browsergym.core.action.highlevel import HighLevelActionSet
from browsergym.experiments import AbstractAgentArgs, Agent
from browsergym.experiments.agent import AgentInfo

from molmoweb_actions import molmoweb_act

logger = logging.getLogger(__name__)

_MAX_PAST_STEPS = 3
_SYSTEM_TOKEN = "molmo_web_think"


def _build_action_set() -> HighLevelActionSet:
    return HighLevelActionSet(
        subsets=["nav", "tab", "infeas", "chat", "custom"],
        custom_actions=[molmoweb_act],
        strict=False,
        multiaction=False,
    )


def _simplify_goal_schema(goal: str) -> str:
    """Replace a verbose JSON schema block in the goal with a short concrete instruction.

    Some benchmarks (e.g. webarena_verified) append a multi-hundred-line Pydantic
    JSON schema after a '---' separator to describe the required response format.
    MolmoWeb is an action/navigation model — it cannot follow complex schemas, but
    it can follow a short, concrete example.

    This function is benchmark-agnostic: it triggers only when the goal contains
    the '---\\nFinal response format:' separator pattern.  Any benchmark that does
    not use this pattern is returned unchanged.

    For retrieve tasks (schema contains 'retrieved_data'):
        Replaces with: {"task_type": "retrieve", "status": "SUCCESS", "retrieved_data": [...]}
    For action tasks:
        Replaces with: {"task_type": "action", "status": "SUCCESS"}
    """
    import re as _re

    match = _re.search(r"\n-{3,}\nFinal response format:", goal)
    if not match:
        return goal

    intent = goal[: match.start()].strip()
    schema_section = goal[match.start() :]

    if "retrieved_data" in schema_section:
        hint = (
            'When you have found the answer, call send_msg_to_user with a JSON string:\n'
            '{"task_type": "retrieve", "status": "SUCCESS", "retrieved_data": [answer1, answer2, ...]}\n'
            "Put each answer as a separate string element. Use a JSON array even for a single value."
        )
    else:
        hint = (
            'When done, call send_msg_to_user with:\n'
            '{"task_type": "action", "status": "SUCCESS"}'
        )

    return f"{intent}\n\n{hint}"


def _build_prompt(
    goal: str,
    past_actions: list[dict],
    page_index: int,
    page_title: str,
    page_url: str,
) -> str:
    """Build MolmoWeb text prompt with embedded step history."""
    title = (page_title[:97] + "...") if len(page_title) > 100 else page_title
    url = (page_url[:97] + "...") if len(page_url) > 100 else page_url

    lines = [f"{_SYSTEM_TOKEN}: \n# GOAL\n{goal}\n\n# PREVIOUS STEPS"]
    for step in past_actions[-_MAX_PAST_STEPS:]:
        lines.append(
            f"## Step {step['index']}\n"
            f"THOUGHT: {step['thought']}\n"
            f"ACTION: {step['action']}"
        )
    lines.append(
        f"\n# CURRENTLY ACTIVE PAGE\n"
        f"Page {page_index}: {title} | {url}\n\n"
        f"# NEXT STEP\n"
    )
    return "\n".join(lines)


def _screenshot_to_b64(screenshot: np.ndarray) -> str:
    img = Image.fromarray(screenshot)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


class MolmoWebAgent(Agent):
    """BrowserGym agent backed by MolmoWeb-8B via vLLM's OpenAI endpoint.

    Used exclusively as a privileged reward source: runs tasks on
    webarena_verified, scores reward=1 on success, and the resulting
    trajectory feeds GRPO training for EvoCUA.
    """

    def __init__(
        self,
        model_name: str = "allenai/MolmoWeb-8B",
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_tokens: int = 1024,
    ) -> None:
        try:
            import openai as _openai
        except ImportError as e:
            raise ImportError(
                "MolmoWebAgent requires openai: pip install 'openai>=1.0.0'"
            ) from e

        super().__init__()
        self._client = _openai.OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "none"),
        )
        self.model_name = model_name
        self._temperature = temperature
        self._top_p = top_p
        self._max_tokens = max_tokens
        self.action_set = _build_action_set()
        self._past_actions: list[dict] = []

    def reset(self, seed: int | None = None) -> None:
        self._past_actions = []

    def obs_preprocessor(self, obs: dict) -> dict:
        page_index = obs.get("active_page_index", 0)
        if isinstance(page_index, (list, tuple, np.ndarray)):
            page_index = int(page_index[0])
        urls = obs.get("open_pages_urls", [""])
        titles = obs.get("open_pages_titles", [""])
        return {
            "screenshot": obs["screenshot"],
            "goal": _simplify_goal_schema(obs["goal"]),
            "page_url": urls[page_index] if page_index < len(urls) else "",
            "page_title": titles[page_index] if page_index < len(titles) else "",
            "page_index": page_index,
        }

    def get_action(self, obs: dict) -> tuple[str, AgentInfo]:
        prompt = _build_prompt(
            goal=obs["goal"],
            past_actions=self._past_actions,
            page_index=obs["page_index"],
            page_title=obs["page_title"],
            page_url=obs["page_url"],
        )
        screenshot_b64 = _screenshot_to_b64(obs["screenshot"])
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{screenshot_b64}"},
                    },
                ],
            }
        ]

        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            top_p=self._top_p,
        )
        response_text = response.choices[0].message.content

        # Extract thought + action name for the next prompt's PREVIOUS STEPS section
        thought = ""
        step_str = "unknown"
        try:
            pred = json.loads(response_text)
            thought = pred.get("thought", "")
            action_obj = pred.get("action", pred)
            step_str = action_obj.get("name", "unknown")
            if "x" in action_obj and "y" in action_obj:
                step_str += f"(x={float(action_obj['x']):.1f}, y={float(action_obj['y']):.1f})"
        except Exception as e:
            logger.warning("molmoweb_act: failed to parse model response as JSON: %r", e)

        self._past_actions.append(
            {
                "index": len(self._past_actions) + 1,
                "thought": thought,
                "action": step_str,
            }
        )

        return (
            f"molmoweb_act({repr(response_text)})",
            AgentInfo(extra_info={"response": response_text}),
        )


@dataclasses.dataclass
class MolmoWebAgentArgs(AbstractAgentArgs):
    model_name: str = "allenai/MolmoWeb-8B"
    base_url: str = "http://localhost:8000/v1"
    api_key: str = "none"
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 1024

    def make_agent(self) -> MolmoWebAgent:
        return MolmoWebAgent(
            model_name=self.model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
        )
