# OSWorld-Compatible Agent (Phase 1) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an agent extending BrowserGym's `Agent` ABC that takes screenshot + linearized AXTree observations and outputs coordinate-based actions, so the same model weights run on both BrowserGym (webarena-verified tasks) and OSWorld.

**Architecture:** The agent lives in `agents/osworld_compat/` as an independent Python package. A base `OsworldCompatAgent` handles observation preprocessing and action parsing. A `ClaudeOsworldAgent` subclass adds Claude API integration. A `click_fix.py` module provides a replacement `mouse_click` function that uses `document.elementFromPoint(x, y).click()` via CDP instead of `page.mouse.click(x, y)`, bypassing BrowserGym's known `deviceScaleFactor` coordinate scaling bug.

**Tech Stack:** Python 3.12+, `browsergym-experiments`, `browsergym-webarena-verified`, `anthropic` SDK, `pytest`

> **Out of scope for this plan:** Privileged RL reward (Phase 2) and multi-benchmark generalization (Phase 3) are separate plans.

---

## File Map

| File | Responsibility |
|------|---------------|
| `agents/osworld_compat/pyproject.toml` | Package metadata and dependencies |
| `agents/osworld_compat/click_fix.py` | Fixed `mouse_click` using `elementFromPoint` |
| `agents/osworld_compat/prompts.py` | System prompt + user message construction |
| `agents/osworld_compat/agent.py` | `OsworldCompatAgent` base + `ClaudeOsworldAgent` |
| `agents/osworld_compat/run.py` | CLI entry point using `ExpArgs`/`EnvArgs` |
| `agents/osworld_compat/tests/conftest.py` | Shared test fixtures |
| `agents/osworld_compat/tests/test_click_fix.py` | Tests for elementFromPoint behavior |
| `agents/osworld_compat/tests/test_agent.py` | Tests for obs_preprocessor, action parsing, get_action |
| `agents/osworld_compat/tests/test_prompts.py` | Tests for prompt construction |

---

## Task 1: Package Scaffolding

**Files:**
- Create: `agents/osworld_compat/pyproject.toml`
- Create: `agents/osworld_compat/requirements.txt`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "browsergym-agent-osworld-compat"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "browsergym-experiments",
    "browsergym-webarena-verified",
    "anthropic>=0.40.0",
]

[project.optional-dependencies]
dev = ["pytest", "pytest-mock"]

[tool.hatch.build.targets.wheel]
# flat layout — no src/ subdirectory
packages = ["."]
include = ["agent.py", "prompts.py", "click_fix.py", "run.py"]
```

- [ ] **Step 2: Create `requirements.txt`**

```
browsergym-experiments
browsergym-webarena-verified
anthropic>=0.40.0
```

- [ ] **Step 3: Install the package in editable mode**

```bash
cd /Users/roee/src/auto/BrowserGym/agents/osworld_compat
pip install -e ".[dev]"
```

Expected: `Successfully installed browsergym-agent-osworld-compat-0.1.0`

- [ ] **Step 4: Commit**

```bash
git add agents/osworld_compat/pyproject.toml agents/osworld_compat/requirements.txt
git commit -m "feat: scaffold osworld-compat agent package"
```

---

## Task 2: elementFromPoint Click Fix

**Files:**
- Create: `agents/osworld_compat/click_fix.py`
- Create: `agents/osworld_compat/tests/__init__.py`
- Create: `agents/osworld_compat/tests/test_click_fix.py`

**Background:** BrowserGym upscales screenshots via `deviceScaleFactor` then divides coordinates back in `map_coordinates()` (`core/action/utils.py:314`). This division is unreliable in headless mode. The fix: call `document.elementFromPoint(x, y).click()` via `page.evaluate()` — the browser resolves coordinates in its own space, bypassing the division entirely.

The `mouse_click` function source is `inspect.getsource()`'d into exec'd code where `page` is an injected global (see `core/action/base.py:74`). Our replacement must follow the same pattern.

- [ ] **Step 1: Write the failing test**

`agents/osworld_compat/tests/test_click_fix.py`:
```python
import inspect
from unittest.mock import MagicMock

from click_fix import mouse_click


def test_mouse_click_uses_element_from_point():
    """When exec'd with a mock page, mouse_click should call page.evaluate with elementFromPoint."""
    mock_page = MagicMock()
    exec_globals = {
        "page": mock_page,
        "demo_mode": "off",
        "retry_with_force": False,
    }
    exec(inspect.getsource(mouse_click) + "\nmouse_click(456.0, 123.0)", exec_globals)

    mock_page.evaluate.assert_called_once()
    call_arg = mock_page.evaluate.call_args[0][0]
    assert "elementFromPoint" in call_arg
    assert "456" in call_arg
    assert "123" in call_arg


def test_mouse_click_does_not_call_raw_playwright_click():
    """Must not fall through to page.mouse.click (the buggy path)."""
    mock_page = MagicMock()
    exec_globals = {
        "page": mock_page,
        "demo_mode": "off",
        "retry_with_force": False,
    }
    exec(inspect.getsource(mouse_click) + "\nmouse_click(100.0, 200.0)", exec_globals)

    mock_page.mouse.click.assert_not_called()


def test_mouse_click_docstring_has_examples():
    """BrowserGym's action parser reads examples from docstrings to register the action."""
    assert "Examples:" in mouse_click.__doc__
    assert "mouse_click(" in mouse_click.__doc__
```

- [ ] **Step 2: Run to confirm failure**

```bash
cd agents/osworld_compat
pytest tests/test_click_fix.py -v
```

Expected: `ImportError: No module named 'click_fix'`

- [ ] **Step 3: Create `click_fix.py`**

```python
"""
Replacement mouse_click using document.elementFromPoint().

BrowserGym captures screenshots at deviceScaleFactor > 1.0 and divides coordinates
back in map_coordinates() before calling page.mouse.click(). This division is
unreliable in headless configurations. elementFromPoint() operates in the browser's
own coordinate space, bypassing the division entirely.

Scope: WebArena-Verified (flat DOM) — works cleanly.
WorkArena (iframes): elementFromPoint stops at iframe boundaries; recursive frame
traversal is needed (see core/observation.py BID assignment for reference). Leave
for Phase 3.
"""

from typing import Literal


def mouse_click(x: float, y: float, button: Literal["left", "middle", "right"] = "left"):
    """
    Click the element at the given screenshot coordinates via elementFromPoint.
    Bypasses BrowserGym's deviceScaleFactor coordinate scaling bug.

    Examples:
        mouse_click(456, 123)
        mouse_click(56, 712)
    """
    page.evaluate(f"document.elementFromPoint({x}, {y}).click()")
```

- [ ] **Step 4: Run tests — confirm pass**

```bash
pytest tests/test_click_fix.py -v
```

Expected: `3 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/osworld_compat/click_fix.py agents/osworld_compat/tests/
git commit -m "feat: add elementFromPoint mouse_click to bypass scaling bug"
```

---

## Task 3: Prompt Construction

**Files:**
- Create: `agents/osworld_compat/prompts.py`
- Create: `agents/osworld_compat/tests/test_prompts.py`

- [ ] **Step 1: Write the failing tests**

`agents/osworld_compat/tests/test_prompts.py`:
```python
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
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_prompts.py -v
```

Expected: `ImportError: No module named 'prompts'`

- [ ] **Step 3: Create `prompts.py`**

```python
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
    return f"""\
You are a web agent. You are given a screenshot of a browser and an accessibility tree.
Your task is to complete the goal by taking one action at a time.

# Available Actions

{action_description}

# Output Format

Think step by step, then output your chosen action in a fenced code block tagged `action`:

```action
mouse_click(456, 123)
```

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
```

- [ ] **Step 4: Run tests — confirm pass**

```bash
pytest tests/test_prompts.py -v
```

Expected: `6 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/osworld_compat/prompts.py agents/osworld_compat/tests/test_prompts.py
git commit -m "feat: add prompt construction for screenshot+axtree observations"
```

---

## Task 4: Agent Base Class and Claude Integration

**Files:**
- Create: `agents/osworld_compat/agent.py`
- Create: `agents/osworld_compat/tests/test_agent.py`

- [ ] **Step 1: Write the failing tests**

`agents/osworld_compat/tests/test_agent.py`:
```python
import numpy as np
import pytest
from unittest.mock import MagicMock, patch

from agent import ClaudeOsworldAgent


@pytest.fixture
def agent():
    return ClaudeOsworldAgent(model_name="claude-sonnet-4-6")


@pytest.fixture
def raw_obs():
    return {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_object": {},
        "dom_object": {},
        "goal": "Find the price of the red shirt",
        "last_action": "",
        "last_action_error": "",
        "chat_messages": [],
        "goal_object": [],
        "open_pages_urls": ["http://localhost:7770"],
        "open_pages_titles": ["Shopping"],
        "active_page_index": 0,
        "elapsed_time": 0.0,
        "focused_element_bid": None,
    }


def test_obs_preprocessor_includes_screenshot(agent, raw_obs):
    with patch("agent.flatten_axtree_to_str", return_value="[button] Add to cart"):
        result = agent.obs_preprocessor(raw_obs)
    assert result["screenshot"] is raw_obs["screenshot"]


def test_obs_preprocessor_linearizes_axtree(agent, raw_obs):
    with patch("agent.flatten_axtree_to_str", return_value="[button] Add to cart"):
        result = agent.obs_preprocessor(raw_obs)
    assert result["axtree_txt"] == "[button] Add to cart"


def test_obs_preprocessor_excludes_dom_object(agent, raw_obs):
    with patch("agent.flatten_axtree_to_str", return_value=""):
        result = agent.obs_preprocessor(raw_obs)
    assert "dom_object" not in result
    assert "axtree_object" not in result


def test_parse_action_from_code_block(agent):
    response = "I'll click the button.\n```action\nmouse_click(456, 123)\n```"
    assert agent._parse_action(response) == "mouse_click(456, 123)"


def test_parse_action_fallback_last_line(agent):
    assert agent._parse_action("thinking...\nmouse_click(100, 200)") == "mouse_click(100, 200)"


def test_parse_action_noop_on_empty(agent):
    assert agent._parse_action("") == "noop()"


def test_get_action_calls_llm_and_returns_parsed_action(agent):
    obs = {
        "screenshot": np.zeros((768, 1024, 3), dtype=np.uint8),
        "axtree_txt": "[button] Submit",
        "goal": "Click submit",
        "last_action": "",
        "last_action_error": "",
    }
    with patch.object(agent, "_call_llm", return_value="```action\nmouse_click(512, 400)\n```"):
        action, info = agent.get_action(obs)
    assert action == "mouse_click(512, 400)"
    assert "response" in info


def test_reset_clears_history(agent):
    agent._history = [{"role": "user", "content": "something"}]
    agent.reset()
    assert agent._history == []
```

- [ ] **Step 2: Run to confirm failure**

```bash
pytest tests/test_agent.py -v
```

Expected: `ImportError: No module named 'agent'`

- [ ] **Step 3: Create `agent.py`**

```python
"""OSWorld-compatible agent for BrowserGym."""

import logging
import re
from typing import Any

import anthropic
import numpy as np
from browsergym.core.action import functions as bgym_functions
from browsergym.core.action.highlevel import HighLevelActionSet
from browsergym.experiments import Agent
from browsergym.experiments.agent import AgentInfo
from browsergym.utils.obs import flatten_axtree_to_str

from click_fix import mouse_click as fixed_mouse_click
from prompts import build_system_prompt, build_user_message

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

    def get_action(self, obs: dict) -> tuple[str, AgentInfo]:
        user_content = build_user_message(obs)
        messages = list(self._history) + [{"role": "user", "content": user_content}]

        response_text = self._call_llm(messages)
        action = self._parse_action(response_text)

        self._history.append({"role": "user", "content": user_content})
        self._history.append({"role": "assistant", "content": response_text})

        return action, AgentInfo(extra_info={"response": response_text})

    def _parse_action(self, response: str) -> str:
        match = re.search(r"```(?:action)?\s*\n(.*?)\n```", response, re.DOTALL)
        if match:
            return match.group(1).strip()
        lines = [l.strip() for l in response.strip().splitlines() if l.strip()]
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
```

- [ ] **Step 4: Run tests — confirm pass**

```bash
pytest tests/test_agent.py -v
```

Expected: `9 passed`

- [ ] **Step 5: Commit**

```bash
git add agents/osworld_compat/agent.py agents/osworld_compat/tests/test_agent.py
git commit -m "feat: add OsworldCompatAgent and ClaudeOsworldAgent"
```

---

## Task 5: CLI Runner

**Files:**
- Create: `agents/osworld_compat/run.py`

No unit tests — this wires BrowserGym's `ExpArgs`/`EnvArgs` together. Verified by the smoke test in Task 6.

- [ ] **Step 1: Create `run.py`**

```python
"""CLI runner for the OSWorld-compatible agent on BrowserGym tasks."""

import argparse
import dataclasses

from browsergym.experiments import EnvArgs, ExpArgs, get_exp_result

from agent import ClaudeOsworldAgent
from browsergym.experiments.agent import AbstractAgentArgs


@dataclasses.dataclass
class ClaudeAgentArgs(AbstractAgentArgs):
    model_name: str = "claude-sonnet-4-6"

    def make_agent(self):
        return ClaudeOsworldAgent(model_name=self.model_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Run OSWorld-compatible agent on a BrowserGym task")
    parser.add_argument(
        "--task_name",
        type=str,
        default="openended",
        help="BrowserGym task ID, e.g. 'webarena_verified.0.108.0'",
    )
    parser.add_argument("--model_name", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--max_steps", type=int, default=15)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--start_url", type=str, default="https://www.example.com",
                        help="Start URL for openended task only")
    return parser.parse_args()


def main():
    args = parse_args()

    env_args = EnvArgs(
        task_name=args.task_name,
        task_seed=42,
        max_steps=args.max_steps,
        headless=args.headless,
        task_kwargs={"start_url": args.start_url} if args.task_name == "openended" else {},
    )

    exp_args = ExpArgs(
        env_args=env_args,
        agent_args=ClaudeAgentArgs(model_name=args.model_name),
    )

    exp_args.prepare(args.results_dir)
    exp_args.run()

    result = get_exp_result(exp_args.exp_dir)
    record = result.get_exp_record()
    for key, val in record.items():
        print(f"{key}: {val}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Commit**

```bash
git add agents/osworld_compat/run.py
git commit -m "feat: add CLI runner for osworld-compat agent"
```

---

## Task 6: Smoke Test (Openended Task — No Docker Required)

Verify the full agent loop runs end-to-end on a live browser without needing WA containers.

**Prerequisite:** `ANTHROPIC_API_KEY` must be set.

- [ ] **Step 1: Run against openended task**

```bash
cd agents/osworld_compat
python run.py \
  --task_name openended \
  --start_url "https://www.example.com" \
  --max_steps 3 \
  --headless
```

Expected output (approximate):
```
cum_reward: 0.0
n_steps: 3
terminated: True
```
No crash = the agent loop, observation preprocessing, Claude API call, action parsing, and elementFromPoint click all work.

- [ ] **Step 2: Inspect a result file to confirm trajectory was saved**

```bash
ls results/*/
```

Expected: directory containing `exp_args.json`, `steps/`, `summary_info.json`

- [ ] **Step 3: Run against a single webarena-verified task (requires WA Docker containers)**

First start containers from the webarena-verified repo:
```bash
cd /Users/roee/src/auto/webarena-verified
uv run inv compose up
```

Then set env vars:
```bash
export WA_SHOPPING="http://localhost:7770"
export WA_SHOPPING_ADMIN="http://localhost:7780/admin"
export WA_REDDIT="http://localhost:9999"
export WA_GITLAB="http://localhost:8023"
export WA_WIKIPEDIA="http://localhost:8888/wikipedia_en_all_maxi_2022-05/A/User:The_other_Kiwix_guy/Landing"
export WA_MAP="http://localhost:3000"
export WA_HOMEPAGE="http://localhost:4399"
```

Run task 108 (a simple RETRIEVE task on the shopping site):
```bash
cd agents/osworld_compat
python run.py \
  --task_name "webarena_verified.0.108.0" \
  --max_steps 15 \
  --headless
```

Expected: run completes, `cum_reward` is printed (0.0 or 1.0 depending on agent performance).

- [ ] **Step 4: Commit**

```bash
git add agents/osworld_compat/
git commit -m "feat: osworld-compat agent phase 1 complete — smoke tested on openended + webarena_verified"
```

---

## Self-Review

**Spec coverage:**
- ✅ Agent extends `browsergym.experiments.Agent` ABC
- ✅ Observations: screenshot (numpy) + linearized AXTree (string) — same as OSWorld `PromptAgent`
- ✅ Actions: coordinate-based via `HighLevelActionSet` with `coord`-compatible custom actions
- ✅ elementFromPoint click fix implemented and tested
- ✅ Claude API integration via `anthropic` SDK
- ✅ CLI runner using `ExpArgs`/`EnvArgs`
- ✅ End-to-end smoke test (no-container + WA container paths)
- ✅ OSWorld portability: agent predicts (x,y) from screenshot; swapping execution layer to PyAutoGUI requires only changing `_call_llm` return value format
- ⚠️ WorkArena iframe support explicitly deferred (noted in click_fix.py docstring)

**Placeholder scan:** No TBDs, no "implement later", no "add error handling" vagueness. All test and implementation code is complete.

**Type consistency:**
- `_parse_action` → `str` throughout
- `get_action` returns `tuple[str, AgentInfo]` — matches `Agent` ABC signature
- `build_user_message` returns `list[dict]` — used consistently in `agent.py` and tests
- `_build_action_set()` returns `HighLevelActionSet` — used as `action_set` class attr
