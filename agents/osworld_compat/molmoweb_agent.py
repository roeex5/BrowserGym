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
import re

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


def _wrap_msg_for_schema(raw_msg, goal: str) -> str | None:
    """Wrap a model's raw send_msg_to_user message in the required JSON schema.

    Some benchmarks (e.g. webarena_verified) require the agent's final message to
    be a JSON string with keys task_type / status / retrieved_data.  MolmoWeb is a
    navigation model that was not trained to produce this format — it outputs plain
    text answers like "[ANSWER] Rachel" or "2022-03-02".

    This function is benchmark-agnostic: it only activates when the goal text
    contains the '---\\nFinal response format:' separator that those benchmarks
    inject.  Goals without this separator (MiniWoB, OSWorld, etc.) are never
    touched.

    Returns the reformatted message string, or None if the raw msg cannot be
    reliably extracted (malformed / schema leak) — callers should fall back to
    their original error handling in that case.
    """
    import re as _re

    if not _re.search(r"\n-{3,}\nFinal response format:", goal):
        # No schema section — pass the raw value through unchanged as a string.
        return str(raw_msg) if not isinstance(raw_msg, dict) else None

    # Extract the plain text answer from whatever the model produced.
    # We unwrap nested dicts (up to 5 levels) looking for a string value.
    value = raw_msg
    for _ in range(5):
        if isinstance(value, str):
            break
        if not isinstance(value, dict):
            return None
        if "$defs" in value:
            # Pure schema leak — no answer inside
            return None
        # Prefer "msg" key; fall back to the first string-valued key
        if "msg" in value:
            value = value["msg"]
        else:
            str_values = [v for v in value.values() if isinstance(v, str) and v.strip()]
            if not str_values:
                return None
            value = str_values[0]

    if not isinstance(value, str):
        return None

    # Strip common prefixes the model adds: "[ANSWER] Rachel", "Answer: ..."
    answer_text = _re.sub(r"^\s*(\[ANSWER\]|Answer:)\s*", "", value).strip()
    if not answer_text:
        return None

    is_retrieve = "retrieved_data" in goal
    if not is_retrieve:
        return json.dumps({"task_type": "action", "status": "SUCCESS"})

    # Split into individual items for retrieved_data.
    # Use ", " as delimiter but only if there are no numbers/URLs that might
    # contain commas inside — keep it conservative.
    if answer_text.startswith("[") and answer_text.endswith("]"):
        # Already looks like a JSON array — try to use it directly
        try:
            items = json.loads(answer_text)
            if isinstance(items, list):
                return json.dumps({
                    "task_type": "retrieve",
                    "status": "SUCCESS",
                    "retrieved_data": [str(x) for x in items],
                })
        except json.JSONDecodeError:
            pass

    # Plain string — wrap as single-element array
    return json.dumps({
        "task_type": "retrieve",
        "status": "SUCCESS",
        "retrieved_data": [answer_text],
    })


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
            "goal": obs["goal"],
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
            stop=['"send_msg_to_user"'],
        )
        response_text = response.choices[0].message.content

        # Extract thought + action name for the next prompt's PREVIOUS STEPS section.
        # Also intercept send_msg_to_user to reformat the answer for benchmarks that
        # require a structured JSON response (detected from the goal text).
        thought = ""
        step_str = "unknown"
        try:
            pred = json.loads(response_text)
            thought = pred.get("thought", "")
            action_obj = pred.get("action", pred)
            step_str = action_obj.get("name", "unknown")
            if "x" in action_obj and "y" in action_obj:
                step_str += f"(x={float(action_obj['x']):.1f}, y={float(action_obj['y']):.1f})"

            # Post-process send_msg_to_user: if the goal has a required JSON schema
            # (benchmark-injected), extract the model's plain-text answer and wrap
            # it in the required format.  Only triggers when _wrap_msg_for_schema
            # detects the '---\nFinal response format:' separator in the goal.
            if action_obj.get("name") == "send_msg_to_user":
                raw_msg = action_obj.get("msg", "")
                wrapped = _wrap_msg_for_schema(raw_msg, obs["goal"])
                if wrapped is not None and wrapped != str(raw_msg):
                    logger.info("molmoweb_agent: reformatted send_msg answer for schema")
                    action_obj = dict(action_obj)
                    action_obj["msg"] = wrapped
                    pred = dict(pred)
                    pred["action"] = action_obj
                    response_text = json.dumps(pred)
        except Exception as e:
            logger.warning("molmoweb_act: failed to parse model response as JSON: %r", e)
            # Salvage truncated send_msg: stop sequence fires before the closing braces,
            # so JSON is incomplete but the thought field is already fully generated.
            if '"send_msg_to_user"' in response_text:
                thought_match = re.search(r'"thought"\s*:\s*"((?:[^"\\]|\\.)*)"', response_text)
                if thought_match:
                    extracted = (
                        thought_match.group(1)
                        .replace('\\"', '"')
                        .replace('\\\\', '\\')
                        .replace('\\n', '\n')
                    )
                    logger.info(
                        "molmoweb_agent: salvaging send_msg from stop-truncated response, "
                        "thought=%r", extracted[:120]
                    )
                    wrapped = _wrap_msg_for_schema(extracted, obs["goal"])
                    msg = wrapped if wrapped is not None else extracted
                    salvaged = {
                        "thought": extracted,
                        "action": {"name": "send_msg_to_user", "msg": msg},
                    }
                    response_text = json.dumps(salvaged)
                    thought = extracted
                    step_str = "send_msg_to_user"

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
