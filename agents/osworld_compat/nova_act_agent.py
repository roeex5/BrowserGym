"""
NovaAct-backed BrowserGym agent for WebArena-Verified and other BrowserGym benchmarks.

Uses the amazon/nova-act SDK. Each task runs as a single NovaAct session starting
from the task's start_url. NovaAct drives the browser autonomously; BrowserGym is
used for task setup, observation plumbing, and reward evaluation.

Integration options — see TODO below.
"""

from __future__ import annotations

# TODO: install amazon-nova-act and uncomment
# from nova_act import NovaAct, NovaActResult

from dataclasses import dataclass, field
from typing import Optional

from browsergym.experiments import Agent, AbstractAgentArgs

# ---------------------------------------------------------------------------
# TODO: Choose and implement ONE of the two integration strategies below.
#
# Option A — Standalone runner (bypass the BrowserGym step loop entirely):
#   * Instantiate NovaAct with the task's start_url.
#   * Let NovaAct run the full task in its own browser session.
#   * After NovaAct finishes, call the webarena_verified evaluator directly
#     (e.g. webarena_verified.api.WebArenaVerifiedEvaluator) using the HAR
#     network traces captured during the NovaAct session.
#   Pros: clean separation; no BrowserGym loop overhead.
#   Cons: requires wiring the evaluator outside of ExpArgs/ExpArgs.run().
#
# Option B — BrowserGym wrapper (use the normal BrowserGym step loop):
#   * On step 1, NovaActAgent creates a NovaAct session for the task URL,
#     calls nova_act.run(<full task instruction>), waits for completion.
#   * Returns send_msg_to_user(<nova_act result summary>) as the action so
#     BrowserGym records a terminal step and triggers its own evaluator.
#   Pros: zero changes to experiment infra; evaluation happens automatically.
#   Cons: BrowserGym's browser and NovaAct's browser are separate instances
#         (two browser sessions per task); HAR oracle may not see NovaAct's traffic.
# ---------------------------------------------------------------------------


class NovaActAgent(Agent):
    """BrowserGym Agent that delegates task execution to amazon/nova-act."""

    def __init__(self, nova_act_model: str = "amazon.nova-act-v1:0") -> None:
        # TODO: store config; initialize any state needed across steps
        self.nova_act_model = nova_act_model

    # ------------------------------------------------------------------
    # BrowserGym Agent interface
    # ------------------------------------------------------------------

    def obs_preprocessor(self, obs: dict) -> dict:
        """Select and transform observation fields passed to get_action().

        TODO: decide what to pass — start_url for Option A, or screenshot +
        goal for Option B if NovaAct needs a hint about current state.
        """
        return {
            "goal": obs.get("goal", ""),
            "screenshot": obs.get("screenshot"),
            # TODO: add start_url extraction from obs if needed
        }

    def get_action(self, obs: dict) -> tuple[str, dict]:
        """Return a BrowserGym action string and agent_info dict.

        TODO: implement based on chosen integration option:
          Option A — run NovaAct standalone, return send_msg_to_user() immediately.
          Option B — run NovaAct via SDK, translate result to BrowserGym action.
        """
        # Placeholder: do nothing and signal task end
        # Replace with actual NovaAct invocation
        raise NotImplementedError("NovaActAgent.get_action() is not yet implemented")


@dataclass
class NovaActAgentArgs(AbstractAgentArgs):
    """Serializable config for NovaActAgent — used by ExpArgs and sweep scripts."""

    agent_name: str = "NovaActAgent"
    nova_act_model: str = "amazon.nova-act-v1:0"

    # TODO: add any additional Nova Act SDK parameters here
    # e.g. max_steps, temperature, system_prompt_override, etc.

    def make_agent(self) -> NovaActAgent:
        return NovaActAgent(nova_act_model=self.nova_act_model)
