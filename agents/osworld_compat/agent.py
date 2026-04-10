"""OSWorld-compatible agent for BrowserGym."""

import logging
import os
import re

import anthropic
from browsergym.core.action import functions as bgym_functions
from browsergym.core.action.highlevel import HighLevelActionSet
from browsergym.experiments import Agent
from browsergym.experiments.agent import AgentInfo
from browsergym.utils.obs import flatten_axtree_to_str

from click_fix import mouse_click as fixed_mouse_click
from prompts import build_system_prompt, build_user_message, build_user_message_openai

logger = logging.getLogger(__name__)


def _build_action_set() -> HighLevelActionSet:
    """Coord-compatible action set using the elementFromPoint mouse_click fix."""
    return HighLevelActionSet(
        subsets=["nav", "tab", "infeas", "custom"],
        custom_actions=[
            fixed_mouse_click,
            bgym_functions.keyboard_type,
            bgym_functions.keyboard_press,
            bgym_functions.keyboard_down,
            bgym_functions.keyboard_up,
            bgym_functions.scroll_at,
            bgym_functions.mouse_dblclick,
        ],
        strict=False,
        multiaction=False,
    )


class OsworldCompatAgent(Agent):
    """
    Base agent: screenshot + AXTree observations, coordinate actions.
    Subclass and implement `_call_llm` for a specific model backend.
    """

    action_set = _build_action_set()

    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.model_name = model_name
        self._history: list = []
        self._system_prompt = build_system_prompt(self.action_set)

    def reset(self, seed: int | None = None) -> None:
        self._history = []

    def obs_preprocessor(self, obs: dict) -> dict:
        return {
            "screenshot": obs["screenshot"],
            "axtree_txt": flatten_axtree_to_str(obs["axtree_object"]),
            "goal": obs["goal"],
            "last_action": obs.get("last_action", ""),
            "last_action_error": obs.get("last_action_error", ""),
        }

    def _build_user_message(self, obs: dict) -> list[dict]:
        return build_user_message(obs)

    def get_action(self, obs: dict) -> tuple[str, AgentInfo]:
        user_content = self._build_user_message(obs)
        messages = list(self._history) + [{"role": "user", "content": user_content}]

        response_text = self._call_llm(messages)
        action = self._parse_action(response_text)

        self._history.append({"role": "user", "content": user_content})
        self._history.append({"role": "assistant", "content": response_text})

        return action, AgentInfo(extra_info={"response": response_text})

    def _parse_action(self, response: str) -> str:
        match = re.search(r"```(?:action)?\s*\n(.*?)\n```", response, re.DOTALL)
        if match:
            # Take only the first line — multiaction=False requires a single action string
            first_line = match.group(1).strip().splitlines()[0].strip()
            return first_line if first_line else "noop()"
        lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
        return lines[-1] if lines else "noop()"

    def _call_llm(self, messages: list) -> str:
        raise NotImplementedError


class ClaudeOsworldAgent(OsworldCompatAgent):
    """OSWorld-compatible agent backed by the Anthropic Claude API."""

    def __init__(self, model_name: str = "claude-sonnet-4-6") -> None:
        super().__init__(model_name=model_name)
        self._client = anthropic.Anthropic()

    def _call_llm(self, messages: list) -> str:
        response = self._client.messages.create(
            model=self.model_name,
            max_tokens=1024,
            system=self._system_prompt,
            messages=messages,
        )
        return response.content[0].text


class VLLMOsworldAgent(OsworldCompatAgent):
    """OpenAI-compatible agent — works with vLLM, TRL inference, and any local model server.

    Reads OPENAI_BASE_URL and OPENAI_API_KEY from the environment (same vars as EVOCUA/OSWorld).
    Prepends the system prompt as messages[0] (OpenAI convention vs Anthropic's system= param).
    Uses build_user_message_openai() with smart_resize for Qwen3-VL compatibility.

    For training loops (TRL/LoRA), replace this class with one that calls
    processor.apply_chat_template(messages) + model.generate() — the messages payload
    is identical; only the transport changes.
    """

    def __init__(
        self,
        model_name: str = "evocua-32b",
        base_url: str | None = None,
        api_key: str | None = None,
        resize_for_qwen: bool = True,
        max_tokens: int = 32768,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ) -> None:
        try:
            import openai as _openai
        except ImportError as e:
            raise ImportError(
                "VLLMOsworldAgent requires the openai package: pip install 'openai>=1.0.0'"
            ) from e
        super().__init__(model_name=model_name)
        self._client = _openai.OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8000/v1"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "none"),
        )
        self._resize_for_qwen = resize_for_qwen
        self._max_tokens = max_tokens
        self._temperature = temperature
        self._top_p = top_p

    def _build_user_message(self, obs: dict) -> list[dict]:
        return build_user_message_openai(obs, resize_for_qwen=self._resize_for_qwen)

    def _call_llm(self, messages: list) -> str:
        # Prepend system prompt as first message (OpenAI convention)
        full_messages = [{"role": "system", "content": self._system_prompt}] + messages
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=full_messages,
            max_tokens=self._max_tokens,  # vLLM uses max_tokens; openai>=1.35 prefers max_completion_tokens
            temperature=self._temperature,
            top_p=self._top_p,
        )
        return response.choices[0].message.content
