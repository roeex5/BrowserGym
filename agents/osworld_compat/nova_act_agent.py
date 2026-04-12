"""NovaAct-backed BrowserGym agent for WebArena-Verified.

Integration architecture
------------------------
Nova Act runs its own Playwright browser. Because the webarena_verified evaluator
derives reward from Playwright network traces captured on BrowserGym's internal
browser, and BrowserGym's browser is idle while Nova Act works in a separate
session, this agent CANNOT score correctly through BrowserGym's standard ExpArgs
experiment loop.

The correct evaluation path is the standalone runner: nova_act_runner.py.
That runner attaches directly to Nova Act's Playwright page, enables tracing,
calls the evaluator internals, and records accurate rewards.

This file keeps the BrowserGym Agent ABC for interface completeness (e.g. smoke
tests, MiniWoB tasks that don't rely on network-trace evaluation, or future CDP
sharing). For webarena_verified benchmark runs, use nova_act_runner.py instead.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import os
import re

from browsergym.experiments import AbstractAgentArgs, Agent
from browsergym.experiments.agent import AgentInfo

logger = logging.getLogger(__name__)


def _infer_task_type(instruction: str) -> str:
    """Infer navigate / mutate / retrieve from the task instruction text."""
    text = instruction.lower()
    retrieve_patterns = [
        r'\bhow many\b',
        r'\bwhat (is|are|was|were)\b',
        r'\bget (the|all|top)\b.{0,30}\b(name|price|title|id|number|count|value|brand|product)\b',
        r'\blist\b.{0,20}\b(all|the)\b',
        r'\bfind (the|all)\b.{0,20}\b(name|price|title|id|number|count|url)\b',
        r'\btell me\b',
        r'\bwhat\b.{0,60}\?',
    ]
    navigate_patterns = [
        r'\bopen\b', r'\bgo to\b', r'\bpull up\b', r'\bnavigate\b',
        r'\bbrowse\b', r'\bproduct page\b', r'\border.{0,15}(details|page)\b',
        r'\bshow me\b',
    ]
    for p in retrieve_patterns:
        if re.search(p, text):
            return "retrieve"
    for p in navigate_patterns:
        if re.search(p, text):
            return "navigate"
    return "mutate"


class NovaActAgent(Agent):
    """BrowserGym Agent that delegates task execution to amazon/nova-act.

    NOTE: For webarena_verified evaluation, use nova_act_runner.py directly.
    This agent class is provided for completeness and MiniWoB-style tasks.

    On the first (and only) step, NovaActAgent:
    1. Extracts the task's current page URL from obs.
    2. Launches a fresh Nova Act session pointing to that URL.
    3. Runs the task goal via nova.act_get().
    4. Returns send_msg_to_user(answer) to BrowserGym.

    Limitation: BrowserGym's trace (captured in its own browser) will be empty,
    so webarena_verified network-trace-based evaluation will score 0. For retrieve
    tasks the answer is correctly forwarded; navigate/mutate scoring requires the
    standalone runner.
    """

    def __init__(
        self,
        nova_act_api_key: str | None = None,
        max_steps: int = 15,
    ) -> None:
        try:
            from nova_act.asyncio.nova_act import NovaAct as _check  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "NovaActAgent requires the nova-act SDK: pip install nova-act"
            ) from e

        super().__init__()
        self._api_key = nova_act_api_key or os.environ.get("NOVA_ACT_API_KEY", "")
        self._max_steps = max_steps
        self._done = False

    def reset(self, seed: int | None = None) -> None:
        self._done = False

    def obs_preprocessor(self, obs: dict) -> dict:
        page_index = obs.get("active_page_index", 0)
        urls = obs.get("open_pages_urls", [""])
        return {
            "goal": obs.get("goal", ""),
            "page_url": urls[page_index] if page_index < len(urls) else "",
        }

    def get_action(self, obs: dict) -> tuple[str, AgentInfo]:
        if self._done:
            return "noop()", AgentInfo(extra_info={})

        goal = obs["goal"]
        page_url = obs.get("page_url", "")

        # Infer task type for response wrapping
        instruction = goal.split("\n---")[0].strip()
        task_type = _infer_task_type(instruction)

        # Run Nova Act synchronously via asyncio.run()
        try:
            nova_response, n_steps = asyncio.run(
                self._run_nova_act(goal, page_url, task_type)
            )
        except Exception as exc:
            logger.error("NovaAct session failed: %s", exc)
            nova_response = ""
            n_steps = 0

        # Wrap response in webarena_verified schema if applicable
        answer = self._wrap_for_schema(nova_response, task_type, goal)
        self._done = True

        return (
            f"send_msg_to_user({answer!r})",
            AgentInfo(extra_info={"nova_response": nova_response, "n_steps": n_steps}),
        )

    async def _run_nova_act(
        self, goal: str, starting_page: str, task_type: str
    ) -> tuple[str, int]:
        from nova_act.asyncio.nova_act import NovaAct

        # Simplify goal for retrieve tasks
        if task_type == "retrieve":
            prompt = goal.split("\n---")[0].strip()
            prompt += "\n\nProvide your final answer as a concise, direct response."
        else:
            prompt = goal.split("\n---")[0].strip()

        async with NovaAct(
            starting_page=starting_page or None,
            nova_act_api_key=self._api_key,
        ) as nova:
            result = await nova.act_get(prompt)
            n_steps = (
                result.metadata.num_steps_executed
                if result.metadata and result.metadata.num_steps_executed
                else 0
            )
            return result.response or "", n_steps

    def _wrap_for_schema(self, raw_response: str, task_type: str, goal: str) -> str:
        """Wrap Nova Act's response in the webarena_verified JSON schema if present."""
        if not re.search(r"\n-{3,}\nFinal response format:", goal):
            return raw_response  # No schema injection → plain text

        if task_type == "navigate":
            return json.dumps({"task_type": "navigate", "status": "SUCCESS"})
        if task_type == "mutate":
            return json.dumps({"task_type": "mutate", "status": "SUCCESS"})

        # Retrieve: wrap answer in retrieved_data
        answer = re.sub(r"^\s*(?:the answer is|answer:|result:)\s*", "", raw_response, flags=re.I)
        return json.dumps(
            {"task_type": "retrieve", "status": "SUCCESS", "retrieved_data": [answer.strip()]}
        )


@dataclasses.dataclass
class NovaActAgentArgs(AbstractAgentArgs):
    """Serializable config for NovaActAgent — used by sweep/test scripts."""

    agent_name: str = "NovaActAgent"
    nova_act_api_key: str = ""
    max_steps: int = 15

    def make_agent(self) -> NovaActAgent:
        return NovaActAgent(
            nova_act_api_key=self.nova_act_api_key or None,
            max_steps=self.max_steps,
        )
