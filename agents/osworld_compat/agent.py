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

from click_fix import mouse_click as efp_mouse_click
from click_fix import mouse_click_direct
from prompts import (
    build_system_prompt,
    build_user_message,
    build_user_message_openai,
    build_system_prompt_evocua_s2,
    build_user_message_evocua_s2,
)

logger = logging.getLogger(__name__)


def _build_action_set(use_element_from_point: bool = True) -> HighLevelActionSet:
    """Coord-compatible action set with 0–999 → viewport coordinate translation.

    Args:
        use_element_from_point: If True (default), clicks via document.elementFromPoint
            to bypass BrowserGym's deviceScaleFactor coordinate scaling bug.
            If False, uses page.mouse.click directly (useful for comparison/debugging).
    """
    click_fn = efp_mouse_click if use_element_from_point else mouse_click_direct
    return HighLevelActionSet(
        subsets=["nav", "tab", "infeas", "chat", "custom"],
        custom_actions=[
            click_fn,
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

    def __init__(self, model_name: str, use_element_from_point: bool = True) -> None:
        super().__init__()
        self.model_name = model_name
        self.action_set = _build_action_set(use_element_from_point=use_element_from_point)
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
        # 1. Preferred: ```action ... ``` block (our native format)
        match = re.search(r"```(?:action)?\s*\n(.*?)\n```", response, re.DOTALL)
        if match:
            first_line = match.group(1).strip().splitlines()[0].strip()
            return first_line if first_line else "noop()"

        # 2. Fallback: ```json {"action": "...", "action_args": {...}} ``` block
        #    EVOCUA-32B outputs this format when it ignores the ```action tag.
        json_match = re.search(r"```(?:json)?\s*\n(\{.*?\})\s*\n```", response, re.DOTALL)
        if json_match:
            action = self._json_block_to_action(json_match.group(1))
            if action:
                return action

        # 3. Last resort: last non-empty line of the response
        lines = [line.strip() for line in response.strip().splitlines() if line.strip()]
        return lines[-1] if lines else "noop()"

    @staticmethod
    def _json_block_to_action(json_str: str) -> str | None:
        """Convert EVOCUA-style JSON action block to a BrowserGym action string.

        Handles two formats:

        1. Action format:
           {"action": "mouse_click", "action_args": {"x": [658.0], "y": [26.0]}}
           → "mouse_click(658.0, 26.0)"

        2. RETRIEVE completion format (model reports answer directly):
           {"task_type": "RETRIEVE", "status": "SUCCESS", "retrieved_data": ["180"]}
           → 'send_msg_to_user("180")'
        """
        try:
            import json as _json
            obj = _json.loads(json_str)

            # RETRIEVE / task completion format
            if obj.get("task_type") == "RETRIEVE" and obj.get("status") == "SUCCESS":
                data = obj.get("retrieved_data", [])
                answer = ", ".join(str(x) for x in data) if data else ""
                return f'send_msg_to_user("{answer}")'

            # Standard action format
            name = obj.get("action", "")
            if not name:
                return None
            args = obj.get("action_args", {})
            # Flatten single-element lists (model wraps scalars in lists)
            flat = {k: (v[0] if isinstance(v, list) and len(v) == 1 else v)
                    for k, v in args.items()}
            # Build positional arg string in declaration order; string args get quotes
            parts = []
            for v in flat.values():
                parts.append(f'"{v}"' if isinstance(v, str) else str(v))
            return f"{name}({', '.join(parts)})"
        except Exception:
            return None

    def _call_llm(self, messages: list) -> str:
        raise NotImplementedError


class ClaudeOsworldAgent(OsworldCompatAgent):
    """OSWorld-compatible agent backed by the Anthropic Claude API."""

    def __init__(self, model_name: str = "claude-sonnet-4-6", use_element_from_point: bool = True) -> None:
        super().__init__(model_name=model_name, use_element_from_point=use_element_from_point)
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
        use_element_from_point: bool = True,
    ) -> None:
        try:
            import openai as _openai
        except ImportError as e:
            raise ImportError(
                "VLLMOsworldAgent requires the openai package: pip install 'openai>=1.0.0'"
            ) from e
        super().__init__(model_name=model_name, use_element_from_point=use_element_from_point)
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


class EVOCUAOsworldAgent(VLLMOsworldAgent):
    """EVOCUA-specific agent using the native OSWorld S2 prompt and <tool_call> output format.

    EvoCUA-32B/8B was trained with S2 prompt (tool_call XML) in coordinate_type="relative"
    mode — coordinates are 0-999 matching our mouse_click convention exactly.

    Differences from VLLMOsworldAgent:
    - Uses build_system_prompt_evocua_s2() (S2 tool_call format, no AXTree)
    - Uses build_user_message_evocua_s2() (screenshot + task only, no AXTree)
    - Overrides _parse_action() to parse <tool_call> XML instead of ```action blocks
    - Maps EVOCUA actions → BrowserGym action strings
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Override the system prompt with the native EVOCUA S2 prompt
        self._system_prompt = build_system_prompt_evocua_s2()

    def _build_user_message(self, obs: dict) -> list[dict]:
        return build_user_message_evocua_s2(obs)

    def _parse_action(self, response: str) -> str:
        """Parse EVOCUA S2 <tool_call> XML output into a BrowserGym action string."""
        import json as _json
        import re as _re

        # Extract all <tool_call>...</tool_call> blocks
        tool_calls = _re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", response, _re.DOTALL)

        for raw in tool_calls:
            try:
                obj = _json.loads(raw)
            except Exception:
                continue
            if obj.get("name") != "computer_use":
                continue
            args = obj.get("arguments", {})
            action = args.get("action", "")
            coord = args.get("coordinate", [])

            if action in ("left_click", "click") and len(coord) == 2:
                x, y = coord
                return f"mouse_click({x}, {y})"
            elif action == "double_click" and len(coord) == 2:
                x, y = coord
                return f"mouse_dblclick({x}, {y})"
            elif action == "right_click" and len(coord) == 2:
                x, y = coord
                # BrowserGym mouse_click supports button arg
                return f"mouse_click({x}, {y}, button='right')"
            elif action == "type":
                text = args.get("text", "")
                return f'keyboard_type({repr(text)})'
            elif action == "key":
                keys = args.get("keys", args.get("key", []))
                if isinstance(keys, list):
                    key_str = "+".join(keys)
                else:
                    key_str = str(keys)
                return f'keyboard_press("{key_str}")'
            elif action == "scroll":
                pixels = args.get("pixels", 0)
                # EvoCUA outputs `pixels` in pyautogui scroll-click units (not CSS px).
                # pyautogui.scroll(N) sends N wheel clicks; each browser wheel click
                # generates ~100 CSS px of scroll. Multiply to match OSWorld behaviour.
                # Direction: EvoCUA negative pixels = scroll up → positive dy = scroll down.
                dy = -pixels * 100 if pixels else -300
                if len(coord) == 2:
                    x, y = coord
                else:
                    # Model omitted coordinate — scroll at viewport centre (0-999 space)
                    x, y = 500, 500
                return f"scroll_at({x}, {y}, 0, {dy})"
            elif action == "terminate":
                status = args.get("status", "success")
                if status == "success":
                    # Priority 1: model put retrieved_data directly in the tool_call args.
                    # This is the cleanest signal — use it verbatim when present.
                    if "retrieved_data" in args:
                        retrieved = args["retrieved_data"]
                        task_type = "RETRIEVE" if retrieved is not None else "MUTATE"
                        final_json = _json.dumps({
                            "task_type": task_type,
                            "status": "SUCCESS",
                            "retrieved_data": retrieved,
                        })
                        return f'send_msg_to_user({repr(final_json)})'

                    # Priority 2: extract answer from prose text before <tool_call>.
                    # Strip ALL <think>...</think> blocks (greedy inner match handles
                    # multiple close tags), then take whatever non-empty text remains
                    # before the <tool_call> tag.
                    clean = _re.sub(r"<think>.*?</think>", "", response, flags=_re.DOTALL)
                    # Also strip any stray closing </think> tags not matched above.
                    clean = _re.sub(r"</think>", "", clean).strip()
                    # Strip the "Action: ..." sentence the model always prepends.
                    clean = _re.sub(r"^Action:.*$", "", clean, flags=_re.MULTILINE).strip()
                    tool_call_idx = clean.find("<tool_call>")
                    answer_text = clean[:tool_call_idx].strip() if tool_call_idx > 0 else ""

                    if answer_text:
                        # RETRIEVE task: model stated the answer in prose before terminating.
                        final_json = _json.dumps({
                            "task_type": "RETRIEVE",
                            "status": "SUCCESS",
                            "retrieved_data": [answer_text],
                        })
                    else:
                        # MUTATE/NAVIGATE task: no prose answer, only network trace matters.
                        final_json = _json.dumps({
                            "task_type": "MUTATE",
                            "status": "SUCCESS",
                            "retrieved_data": None,
                        })
                    return f'send_msg_to_user({repr(final_json)})'
                else:
                    return 'report_infeasible("Task cannot be completed.")'

        # Fallback: no valid tool_call found — try parent parser on response
        return super()._parse_action(response)
