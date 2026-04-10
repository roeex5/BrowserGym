# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Package Manager & Environment

This is a Python mono-repo managed with `uv`. Each sub-package under `browsergym/` has its own `pyproject.toml`.

**REQUIRED: Create and activate a virtual environment before installing anything.**

```bash
# 0. Install uv if not present
curl -LsSf https://astral.sh/uv/install.sh | sh
# Reload shell or: export PATH="$HOME/.local/bin:$PATH"

# 1. Create venv (run once, from repo root)
uv venv .venv --python 3.12

# 2. Activate (every new shell session)
source .venv/bin/activate

# 3. Install sub-packages
uv pip install -e browsergym/core -e browsergym/experiments -e browsergym/webarena_verified
# Or install the meta-package (all benchmarks)
uv pip install -e .

# 4. Playwright (required after any install)
playwright install chromium
```

> Never run `pip install` or `uv pip install` outside the activated venv — it will modify the system Python.

## Common Commands

```bash
# Run a demo agent against an openended task
cd demo_agent && python run_demo.py --task_name openended --use_axtree true

# Run demo against webarena_verified task
cd demo_agent && python run_demo.py \
  --task_name "webarena_verified.0.0.0" \
  --use_axtree true --use_screenshot true

# Code formatting (black)
black .

# Tests
pytest tests/
```

## Repository Structure

```
BrowserGym/
├── browsergym/               # All packages share the browsergym.* namespace
│   ├── core/                 # Base Gym env, observation/action spaces
│   ├── experiments/          # Agent ABC, experiment loop, benchmark runners
│   ├── webarena_verified/    # WebArena Verified integration (primary benchmark)
│   ├── webarena/             # Original WebArena (base for webarena_verified)
│   ├── miniwob/              # MiniWoB++
│   ├── visualwebarena/       # VisualWebArena
│   └── assistantbench/       # AssistantBench
├── demo_agent/               # Reference agent implementation — read this first
│   ├── agent.py              # DemoAgent: shows how to extend Agent ABC
│   └── run_demo.py           # Runner: shows how to use EnvArgs + ExpArgs
└── agents/                   # [to be created] OSWorld-compatible agents
    └── osworld_compat/       # Screenshot+AXTree+coord agent (see plan below)
```

## Architecture

### Core Gym Interface (`browsergym/core/`)

**`BrowserEnv`** (in `src/browsergym/core/env.py`) is the main `gym.Env`. Key observation fields:
- `obs["screenshot"]` — numpy array (H×W×3), captured via CDP `Page.captureScreenshot`
- `obs["axtree_object"]` — merged AXTree from all frames; use `flatten_axtree_to_str(obs["axtree_object"])` to linearize
- `obs["dom_object"]` — full DOM snapshot (avoid for web tasks — too large)
- `obs["goal"]` / `obs["goal_object"]` — task instruction

**Action space** is string-based. Use `HighLevelActionSet` to define and parse actions:
```python
from browsergym.core.action.highlevel import HighLevelActionSet
action_set = HighLevelActionSet(subsets=["coord", "nav", "tab", "infeas"], strict=False)
```
Available subsets: `"bid"` (element-ID), `"coord"` (pixel coordinates), `"nav"`, `"tab"`, `"chat"`, `"infeas"`.

### Experiment Infrastructure (`browsergym/experiments/`)

The standard pattern (see `demo_agent/`):
```python
from browsergym.experiments import AbstractAgentArgs, Agent, EnvArgs, ExpArgs

class MyAgent(Agent):
    def obs_preprocessor(self, obs): ...   # select/transform obs fields
    def get_action(self, obs) -> str: ...  # return action string

exp_args = ExpArgs(
    env_args=EnvArgs(task_name="webarena_verified.0.0.0", max_steps=15),
    agent_args=MyAgentArgs(...),
)
exp_args.prepare("./results")
exp_args.run()
```

### WebArena Verified Integration (`browsergym/webarena_verified/`)

- Task IDs: `webarena_verified.{intent_template_id}.{task_id}.{revision}` (812 tasks, IDs 0–811)
- Evaluation uses HAR network traces from Playwright — captured automatically, no manual submission needed
- `evaluators.py` calls `webarena_verified.api.WebArenaVerifiedEvaluator` at episode end
- Environment URLs configured via env vars: `WA_SHOPPING`, `WA_REDDIT`, `WA_GITLAB`, `WA_WIKIPEDIA`, `WA_MAP`, `WA_HOMEPAGE`
- Run Docker containers from `/Users/roee/src/auto/webarena-verified/` (the eval oracle repo)

## OSWorld-Compat Agent (Planned Work)

See [docs/osworld_compat/PLAN.md](docs/osworld_compat/PLAN.md) for full implementation plan.

**Goal:** An agent that:
1. Takes screenshot + linearized AXTree as input (same as OSWorld's `PromptAgent`)
2. Outputs coordinate-based actions — runs unchanged on OSWorld
3. Enables privileged RL reward via webarena-verified's HAR oracle

**Known issue — coordinate click scaling bug:**
BrowserGym upscales screenshots via `deviceScaleFactor`. Raw `mouse_click(x, y)` can land in the wrong position due to imprecise coordinate division. Use `document.elementFromPoint(x, y)` → `element.click()` via CDP instead. This works for WebArena-Verified (flat DOM). For WorkArena (iframes), recursive frame traversal is needed (BrowserGym's BID assignment code already does this — see `observation.py`).

## Key Utilities

```python
from browsergym.utils.obs import flatten_axtree_to_str, flatten_dom_to_str, prune_html

# Convert AXTree to linearized string (tab-separated: role, name, value, position...)
axtree_str = flatten_axtree_to_str(obs["axtree_object"])

# Screenshot is already a numpy array — convert for vision models:
from PIL import Image
img = Image.fromarray(obs["screenshot"])
```
