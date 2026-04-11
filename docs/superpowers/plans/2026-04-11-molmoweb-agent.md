# MolmoWeb-8B BrowserGym Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a `MolmoWebAgent` that runs `allenai/MolmoWeb-8B` inside BrowserGym's experiment loop to produce scored trajectories (reward=1/0) for use as privileged GRPO training signal for EvoCUA.

**Architecture:** A standalone `MolmoWebAgent(Agent)` — no OSWorld-compat inheritance — that queries vLLM's OpenAI endpoint with MolmoWeb's Jinja-free prompt format (single-turn, screenshot + page metadata + step history embedded in text), then emits `molmoweb_act(raw_json)` as its action string. A companion `molmoweb_act()` function registered as a BrowserGym custom action dispatches the model's JSON directly to Playwright calls (`page.mouse.click`, `page.keyboard.type`, etc.), converting MolmoWeb's 0–100% coordinates to viewport pixels at execution time.

**Tech Stack:** Python 3.12, `openai>=1.0.0` (vLLM OpenAI endpoint), `Pillow` (screenshot encoding), `numpy`, BrowserGym's `Agent` ABC + `HighLevelActionSet`, Playwright (injected by BrowserGym into action namespace), `pytest`.

---

## File Map

| Action | Path | Responsibility |
|---|---|---|
| Create | `agents/osworld_compat/molmoweb_actions.py` | `molmoweb_act()` custom BrowserGym action — Playwright dispatch, % coord conversion |
| Create | `agents/osworld_compat/molmoweb_agent.py` | `MolmoWebAgent(Agent)`, `_build_prompt()`, `_screenshot_to_b64()`, `MolmoWebAgentArgs` |
| Create | `agents/osworld_compat/tests/test_molmoweb_agent.py` | Unit tests (mock LLM, no browser) |
| Modify | `agents/osworld_compat/run.py` | Add `--backend molmoweb` CLI option |

---

## Coordinate system reference

MolmoWeb outputs `x`, `y` as **percentages 0–100** (not pixels, not 0–999).

Conversion (mirrors MolmoWeb's own `_pct_to_coord`):
```python
px = max(1.0, min(float(pct) / 100.0 * viewport_dim, viewport_dim - 2.0))
```
For scroll deltas (unclamped):
```python
delta_px = float(pct) / 100.0 * viewport_dim
```
Viewport size is read at action-time via `page.evaluate("() => [window.innerWidth, window.innerHeight]")`.

---

## Task 1: `molmoweb_actions.py` — Playwright dispatch function

**Files:**
- Create: `agents/osworld_compat/molmoweb_actions.py`

This file contains one function that BrowserGym registers as a custom action. BrowserGym executes it with `exec()` in a namespace where `page`, `send_message_to_user`, and `report_infeasible_instructions` are pre-injected module-level variables (same pattern as `click_fix.py`). Therefore: all non-builtin imports go **inside the function body**; `page`, `send_message_to_user`, `report_infeasible_instructions` are used as free variables.

There is no separate unit test for the Playwright calls (requires a live browser); the function's correctness is verified in Task 3's smoke test. We do write one import-time test to catch syntax errors early.

- [ ] **Step 1: Write the import test**

Create `agents/osworld_compat/tests/test_molmoweb_actions.py`:

```python
def test_molmoweb_act_importable():
    """Smoke: module imports without error and function exists."""
    from molmoweb_actions import molmoweb_act
    assert callable(molmoweb_act)


def test_molmoweb_act_signature():
    """Function takes a single str positional arg."""
    import inspect
    from molmoweb_actions import molmoweb_act
    sig = inspect.signature(molmoweb_act)
    params = list(sig.parameters.keys())
    assert params == ["action_json_str"]
```

- [ ] **Step 2: Run test to confirm it fails**

```bash
cd agents/osworld_compat && python -m pytest tests/test_molmoweb_actions.py -v
```
Expected: `ModuleNotFoundError: No module named 'molmoweb_actions'`

- [ ] **Step 3: Create `molmoweb_actions.py`**

```python
"""MolmoWeb-specific BrowserGym action function.

BrowserGym injects `page`, `send_message_to_user`, and
`report_infeasible_instructions` into the execution namespace at runtime
(same mechanism as click_fix.py). All other imports must be inside the
function body.

Coordinate system: MolmoWeb outputs x/y as percentages 0–100. Converted to
CSS pixel coordinates at execution time via window.innerWidth/innerHeight.
"""


def molmoweb_act(action_json_str: str):
    """Execute a MolmoWeb model action from its raw JSON output string.

    Accepts the full model response, e.g.:
        '{"thought": "click the button", "action": {"name": "click", "x": 50.0, "y": 30.0}}'
    or a bare action dict:
        '{"name": "click", "x": 50.0, "y": 30.0}'

    Coordinates are percentages (0–100); converted to viewport pixels at
    execution time using window.innerWidth / window.innerHeight.

    Examples:
        molmoweb_act('{"action": {"name": "click", "x": 50.0, "y": 30.0}}')
        molmoweb_act('{"action": {"name": "send_msg_to_user", "msg": "42"}}')
    """
    import json as _json
    import time as _time

    ALLOWED_KEYS = {
        "enter": "Enter",
        "escape": "Escape",
        "backspace": "Backspace",
        "tab": "Tab",
        "arrowup": "ArrowUp",
        "arrowdown": "ArrowDown",
        "arrowleft": "ArrowLeft",
        "arrowright": "ArrowRight",
        "controlormeta+a": "ControlOrMeta+a",
        "controlormeta+c": "ControlOrMeta+c",
        "controlormeta+v": "ControlOrMeta+v",
        "f5": "F5",
    }

    try:
        obj = _json.loads(action_json_str)
    except Exception:
        report_infeasible_instructions(
            f"molmoweb_act: could not parse JSON: {action_json_str[:200]}"
        )
        return

    # Handle wrapper format: {"thought": "...", "action": {...}}
    action = obj.get("action", obj) if isinstance(obj, dict) else obj
    if not isinstance(action, dict):
        report_infeasible_instructions(
            f"molmoweb_act: unexpected action format: {action}"
        )
        return

    name = action.get("name", "noop")

    # Coordinate helpers — read viewport once per action
    def _dims():
        d = page.evaluate("() => [window.innerWidth, window.innerHeight]")
        return float(d[0]), float(d[1])

    def _cx(pct, w):
        return max(1.0, min(float(pct) / 100.0 * w, w - 2.0))

    def _cy(pct, h):
        return max(1.0, min(float(pct) / 100.0 * h, h - 2.0))

    def _dx(pct, w):
        return float(pct) / 100.0 * w

    def _dy(pct, h):
        return float(pct) / 100.0 * h

    if name in ("click", "dblclick", "mouse_click"):
        w, h = _dims()
        x = _cx(action.get("x", 0), w)
        y = _cy(action.get("y", 0), h)
        btn = action.get("button", "left")
        if name == "dblclick":
            page.mouse.dblclick(x, y)
        else:
            page.mouse.click(x, y, button=btn)
        _time.sleep(1)

    elif name == "scroll":
        w, h = _dims()
        page.mouse.wheel(
            _dx(action.get("delta_x", 0), w),
            _dy(action.get("delta_y", 0), h),
        )

    elif name == "scroll_at":
        w, h = _dims()
        page.mouse.move(
            _cx(action.get("x", 0), w),
            _cy(action.get("y", 0), h),
        )
        page.mouse.wheel(
            _dx(action.get("delta_x", 0), w),
            _dy(action.get("delta_y", 0), h),
        )

    elif name in ("type", "keyboard_type"):
        page.keyboard.type(action.get("text", ""))

    elif name in ("keypress", "keyboard_press"):
        key = action.get("key", "")
        mapped = ALLOWED_KEYS.get(key.lower())
        if mapped:
            page.keyboard.press(mapped)
            _time.sleep(1)
        else:
            report_infeasible_instructions(f"molmoweb_act: unsupported key: {key!r}")

    elif name == "goto":
        page.goto(
            action.get("url", ""),
            wait_until="domcontentloaded",
            timeout=60000,
        )

    elif name == "send_msg_to_user":
        send_message_to_user(action.get("msg", ""))

    elif name == "report_infeasible":
        report_infeasible_instructions(
            action.get("infeasibility_reason", "Task infeasible")
        )

    elif name == "noop":
        page.wait_for_timeout(5000)

    elif name == "browser_nav":
        nav = action.get("nav_type", "go_back")
        if nav == "go_back":
            page.go_back(timeout=30000)
        elif nav == "new_tab":
            page.context.new_page()

    else:
        report_infeasible_instructions(f"molmoweb_act: unsupported action: {name!r}")
```

- [ ] **Step 4: Run test to confirm it passes**

```bash
cd agents/osworld_compat && python -m pytest tests/test_molmoweb_actions.py -v
```
Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/osworld_compat/molmoweb_actions.py agents/osworld_compat/tests/test_molmoweb_actions.py
git commit -m "feat: add molmoweb_act custom BrowserGym action (Playwright dispatch, % coords)"
```

---

## Task 2: `molmoweb_agent.py` — Agent class

**Files:**
- Create: `agents/osworld_compat/molmoweb_agent.py`
- Create: `agents/osworld_compat/tests/test_molmoweb_agent.py`

- [ ] **Step 1: Write the failing tests**

Create `agents/osworld_compat/tests/test_molmoweb_agent.py`:

```python
import json
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from molmoweb_agent import MolmoWebAgent, MolmoWebAgentArgs, _build_prompt


# ---- Fixtures ----

@pytest.fixture
def agent():
    return MolmoWebAgent(
        model_name="allenai/MolmoWeb-8B",
        base_url="http://localhost:8000/v1",
        api_key="none",
    )


@pytest.fixture
def raw_obs():
    return {
        "screenshot": np.zeros((720, 1280, 3), dtype=np.uint8),
        "goal": "Find the price of the red shirt",
        "last_action": "",
        "last_action_error": "",
        "axtree_object": {},
        "dom_object": {},
        "chat_messages": [],
        "goal_object": [],
        "open_pages_urls": ["http://localhost:7770/catalog/product/view/id/1"],
        "open_pages_titles": ["Shopping"],
        "active_page_index": 0,
        "elapsed_time": 0.0,
        "focused_element_bid": None,
    }


# ---- obs_preprocessor ----

def test_obs_preprocessor_keeps_screenshot(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["screenshot"] is raw_obs["screenshot"]


def test_obs_preprocessor_extracts_page_url(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_url"] == "http://localhost:7770/catalog/product/view/id/1"


def test_obs_preprocessor_extracts_page_title(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_title"] == "Shopping"


def test_obs_preprocessor_extracts_page_index(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_index"] == 0


def test_obs_preprocessor_handles_numpy_page_index(agent, raw_obs):
    raw_obs["active_page_index"] = np.array([0])
    result = agent.obs_preprocessor(raw_obs)
    assert result["page_index"] == 0


def test_obs_preprocessor_no_axtree_key(agent, raw_obs):
    result = agent.obs_preprocessor(raw_obs)
    assert "axtree_txt" not in result
    assert "axtree_object" not in result


# ---- _build_prompt ----

def test_build_prompt_starts_with_system_token():
    prompt = _build_prompt("goal", [], 0, "title", "http://url")
    assert prompt.startswith("molmo_web_think:")


def test_build_prompt_contains_goal():
    prompt = _build_prompt("Find the red shirt", [], 0, "Shop", "http://shop.com")
    assert "Find the red shirt" in prompt


def test_build_prompt_contains_page_info():
    prompt = _build_prompt("goal", [], 1, "My Shop", "http://shop.com/page")
    assert "My Shop" in prompt
    assert "http://shop.com/page" in prompt
    assert "Page 1:" in prompt


def test_build_prompt_no_prior_steps_has_empty_previous_steps():
    prompt = _build_prompt("goal", [], 0, "title", "http://url")
    assert "# PREVIOUS STEPS" in prompt
    assert "Step 1" not in prompt


def test_build_prompt_includes_prior_steps():
    past = [{"index": 1, "thought": "I see a button", "action": "click(x=50.0, y=30.0)"}]
    prompt = _build_prompt("goal", past, 0, "title", "http://url")
    assert "I see a button" in prompt
    assert "click(x=50.0, y=30.0)" in prompt
    assert "Step 1" in prompt


def test_build_prompt_caps_past_steps_at_3():
    past = [{"index": i, "thought": f"thought {i}", "action": f"act{i}"} for i in range(1, 6)]
    prompt = _build_prompt("goal", past, 0, "title", "http://url")
    # Only last 3 steps (3, 4, 5) should appear
    assert "thought 3" in prompt
    assert "thought 4" in prompt
    assert "thought 5" in prompt
    assert "thought 1" not in prompt
    assert "thought 2" not in prompt


# ---- action_set ----

def test_agent_has_action_set(agent):
    """ExpArgs.run() requires agent.action_set.to_python_code"""
    assert hasattr(agent, "action_set")
    assert callable(agent.action_set.to_python_code)


def test_action_set_code_includes_molmoweb_act(agent):
    code = agent.action_set.to_python_code("molmoweb_act('{}') ")
    assert "molmoweb_act" in code


# ---- get_action ----

def _make_mock_response(content: str) -> MagicMock:
    mock = MagicMock()
    mock.choices[0].message.content = content
    return mock


def test_get_action_returns_molmoweb_act_string(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    resp_json = json.dumps({"thought": "click it", "action": {"name": "click", "x": 50.0, "y": 30.0}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(resp_json)):
        action, info = agent.get_action(obs)
    assert action.startswith("molmoweb_act(")
    assert action.endswith(")")


def test_get_action_response_roundtrips_through_repr(agent, raw_obs):
    """eval(inner_arg) must equal the original response string."""
    obs = agent.obs_preprocessor(raw_obs)
    original = json.dumps({"thought": "test \n newline", "action": {"name": "noop"}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(original)):
        action, _ = agent.get_action(obs)
    inner = action[len("molmoweb_act("):-1]
    assert eval(inner) == original


def test_get_action_stores_response_in_agent_info(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    resp_json = json.dumps({"thought": "done", "action": {"name": "send_msg_to_user", "msg": "42"}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(resp_json)):
        _, info = agent.get_action(obs)
    assert info.extra_info["response"] == resp_json


def test_get_action_updates_past_actions(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    resp_json = json.dumps({"thought": "I see an input", "action": {"name": "keyboard_type", "text": "hello"}})
    with patch.object(agent._client.chat.completions, "create", return_value=_make_mock_response(resp_json)):
        agent.get_action(obs)
    assert len(agent._past_actions) == 1
    assert agent._past_actions[0]["thought"] == "I see an input"
    assert agent._past_actions[0]["index"] == 1


def test_get_action_single_turn_message_list(agent, raw_obs):
    """Only one user message; no system message in the list."""
    obs = agent.obs_preprocessor(raw_obs)
    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        return _make_mock_response(json.dumps({"action": {"name": "noop"}}))

    with patch.object(agent._client.chat.completions, "create", side_effect=fake_create):
        agent.get_action(obs)

    assert len(captured["messages"]) == 1
    assert captured["messages"][0]["role"] == "user"


def test_get_action_second_call_prompt_includes_first_step(agent, raw_obs):
    """Step 1 thought must appear in the text prompt of step 2."""
    obs = agent.obs_preprocessor(raw_obs)
    prompts = []

    def fake_create(**kwargs):
        prompts.append(kwargs["messages"][0]["content"][0]["text"])
        return _make_mock_response(
            json.dumps({"thought": "first thought", "action": {"name": "noop"}})
        )

    with patch.object(agent._client.chat.completions, "create", side_effect=fake_create):
        agent.get_action(obs)
        agent.get_action(obs)

    assert "first thought" in prompts[1]
    assert "Step 1" in prompts[1]


def test_get_action_message_has_image_url_block(agent, raw_obs):
    """User message must contain an image_url content block."""
    obs = agent.obs_preprocessor(raw_obs)
    captured = {}

    def fake_create(**kwargs):
        captured["messages"] = kwargs["messages"]
        return _make_mock_response(json.dumps({"action": {"name": "noop"}}))

    with patch.object(agent._client.chat.completions, "create", side_effect=fake_create):
        agent.get_action(obs)

    content_blocks = captured["messages"][0]["content"]
    image_blocks = [b for b in content_blocks if b.get("type") == "image_url"]
    assert len(image_blocks) == 1
    assert image_blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")


# ---- reset ----

def test_reset_clears_past_actions(agent, raw_obs):
    obs = agent.obs_preprocessor(raw_obs)
    with patch.object(agent._client.chat.completions, "create",
                      return_value=_make_mock_response(json.dumps({"action": {"name": "noop"}}))):
        agent.get_action(obs)
    assert len(agent._past_actions) == 1
    agent.reset()
    assert agent._past_actions == []


# ---- MolmoWebAgentArgs ----

def test_agent_args_make_agent():
    args = MolmoWebAgentArgs(
        model_name="allenai/MolmoWeb-8B",
        base_url="http://localhost:8000/v1",
        api_key="none",
        temperature=0.7,
        top_p=0.8,
        max_tokens=1024,
    )
    agent = args.make_agent()
    assert isinstance(agent, MolmoWebAgent)
    assert agent.model_name == "allenai/MolmoWeb-8B"
    assert agent._temperature == 0.7
```

- [ ] **Step 2: Run tests to confirm they all fail**

```bash
cd agents/osworld_compat && python -m pytest tests/test_molmoweb_agent.py -v 2>&1 | head -20
```
Expected: `ModuleNotFoundError: No module named 'molmoweb_agent'`

- [ ] **Step 3: Create `molmoweb_agent.py`**

```python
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


def _build_prompt(
    goal: str,
    past_actions: list[dict],
    page_index: int,
    page_title: str,
    page_url: str,
) -> str:
    """Build MolmoWeb text prompt with embedded step history."""
    # Truncate long titles/URLs so the prompt stays manageable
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
        except Exception:
            pass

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
```

- [ ] **Step 4: Run tests**

```bash
cd agents/osworld_compat && python -m pytest tests/test_molmoweb_agent.py tests/test_molmoweb_actions.py -v
```
Expected: all tests pass. If any fail, fix before proceeding.

- [ ] **Step 5: Commit**

```bash
git add agents/osworld_compat/molmoweb_agent.py agents/osworld_compat/tests/test_molmoweb_agent.py
git commit -m "feat: add MolmoWebAgent — BrowserGym agent backed by MolmoWeb-8B via vLLM"
```

---

## Task 3: Wire into `run.py`

**Files:**
- Modify: `agents/osworld_compat/run.py`

- [ ] **Step 1: Add `molmoweb` backend to `run.py`**

In `run.py`, add the import at the top of the file (after the existing agent imports):

```python
from molmoweb_agent import MolmoWebAgent, MolmoWebAgentArgs
```

Add `"molmoweb"` to the `--backend` choices list (find the `choices=["claude", "vllm", "evocua"]` line):

```python
    parser.add_argument(
        "--backend",
        type=str,
        choices=["claude", "vllm", "evocua", "molmoweb"],
        default="claude",
        help="Inference backend",
    )
```

Add the `molmoweb` branch in `main()` after the `evocua` branch (before the final `else:`):

```python
    elif args.backend == "molmoweb":
        model_name = args.model_name or "allenai/MolmoWeb-8B"
        agent_args = MolmoWebAgentArgs(
            model_name=model_name,
            base_url=args.vllm_base_url,
            api_key=args.vllm_api_key,
            temperature=0.7,
            top_p=0.8,
            max_tokens=1024,
        )
```

- [ ] **Step 2: Verify the CLI parses correctly**

```bash
cd agents/osworld_compat && python run.py --backend molmoweb --help
```
Expected: no `argparse` error; `molmoweb` appears in the choices.

- [ ] **Step 3: Run full test suite**

```bash
cd agents/osworld_compat && python -m pytest tests/ -v
```
Expected: all existing tests still pass, plus the new ones.

- [ ] **Step 4: Commit**

```bash
git add agents/osworld_compat/run.py
git commit -m "feat: add --backend molmoweb to run.py CLI"
```

---

## Task 4: Smoke test — 12 probe tasks

**Goal:** Verify MolmoWeb-8B scores >0 on the 12 shopping tasks. This requires:
1. vLLM serving `allenai/MolmoWeb-8B` at `http://localhost:8100/v1`
2. WebArena Verified Docker stack running
3. `.env` with WA_SHOPPING, WA_REDDIT, etc.

**Files:**
- Modify: `agents/osworld_compat/sweep.py` (add MolmoWeb probe sweep)

- [ ] **Step 1: Start vLLM with MolmoWeb-8B**

In a separate terminal:
```bash
CUDA_VISIBLE_DEVICES=0 /opt/vllm/bin/python -m vllm.entrypoints.openai.api_server \
  --model allenai/MolmoWeb-8B \
  --port 8100 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85
```
Wait until you see `INFO: Application startup complete.`

Verify it's up:
```bash
curl http://localhost:8100/v1/models | python3 -m json.tool
```
Expected: JSON with `"id": "allenai/MolmoWeb-8B"` (or similar).

- [ ] **Step 2: Add MolmoWeb probe sweep entry in `sweep.py`**

Find the existing probe task list pattern in `sweep.py` and add a new function (or look for `PROBE_TASKS` / `run_sweep` patterns already there and follow the same structure). Add:

```python
MOLMOWEB_PROBE_TASKS = [
    "webarena_verified.666.384.2",
    "webarena_verified.666.385.2",
    "webarena_verified.1356.387.2",
    "webarena_verified.1355.386.2",
    "webarena_verified.134.313.2",
    "webarena_verified.159.124.2",
    "webarena_verified.370.226.2",
    "webarena_verified.370.227.2",
    "webarena_verified.193.96.2",
    "webarena_verified.197.49.2",
    "webarena_verified.155.150.2",
    "webarena_verified.162.141.2",
]
```

Add a `run_molmoweb_probe` function following the same structure as any existing sweep function. Use `MolmoWebAgentArgs` with `base_url="http://localhost:8100/v1"`, `max_steps=15`, `results_dir="./results/molmoweb_probe"`.

- [ ] **Step 3: Run the probe sweep**

```bash
cd agents/osworld_compat && python sweep.py molmoweb_probe
```
(Adjust the invocation to match how `sweep.py` dispatches named sweeps in your codebase.)

Expected: 12 tasks run; print reward per task. Target: ≥1 task with reward=1.0 on first attempt. If all are 0, check:
- Is the model generating `send_msg_to_user` to terminate? (Check `results/molmoweb_probe/*/exp_record.json` for `action_history`)
- Is the vLLM endpoint returning valid JSON? (`curl http://localhost:8100/v1/chat/completions -d ...`)

- [ ] **Step 4: Record results and commit**

```bash
git add agents/osworld_compat/sweep.py
git commit -m "feat: add MolmoWeb probe sweep for 12 webarena_verified shopping tasks"
```

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Covered by |
|---|---|
| `MolmoWebOsworldAgent` subclass (renamed to `MolmoWebAgent(Agent)`) | Task 2 |
| Coordinate conversion: % → pixels | Task 1, `molmoweb_act()` `_cx`/`_cy` helpers |
| Action string translation → BrowserGym actions | Task 1, all action branches |
| Tests: coordinate conversion | Test `test_build_prompt_*` covers prompt; coordinate math lives in `molmoweb_act` (no unit test for Playwright calls — tested in smoke) |
| Tests: each action type | `test_molmoweb_actions.py` covers import/signature; full action dispatch tested in Task 4 smoke |
| Smoke test: 12 probe tasks | Task 4 |
| Reward recording (terminal, via HAR/trace) | Automatic — BrowserGym's `ExpArgs.run()` handles this; no extra code needed |
| `AgentArgs` for `ExpArgs` wiring | `MolmoWebAgentArgs` in `molmoweb_agent.py`, wired in `run.py` |
| `agent.action_set` (required by `loop.py:403`) | `self.action_set = _build_action_set()` in `__init__` |

**No placeholders found.**

**Type consistency:** `_build_prompt` signature matches all call sites. `MolmoWebAgentArgs.make_agent()` returns `MolmoWebAgent`. `molmoweb_act` is imported from `molmoweb_actions` in both `molmoweb_agent.py` and registered in `_build_action_set()`.
