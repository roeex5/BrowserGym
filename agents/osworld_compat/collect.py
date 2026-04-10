# agents/osworld_compat/collect.py
"""
Trajectory collection for BrowserGym offline RL.

RecordingEVOCUAAgent wraps EVOCUAOsworldAgent, adding logprob capture and
full message recording into AgentInfo.extra_info. collect_episodes() runs
episodes and serialises BrowserGymTrajectory JSON files to disk.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import logging
import pickle
from pathlib import Path
from typing import Sequence

from browsergym.experiments import EnvArgs, ExpArgs

from agent import EVOCUAOsworldAgent
from run import EVOCUAAgentArgs
from trajectory import BrowserGymStep, BrowserGymTrajectory, new_episode_id

logger = logging.getLogger("collect")


class RecordingEVOCUAAgent(EVOCUAOsworldAgent):
    """
    EVOCUAOsworldAgent that also records messages + token log-probs per step.

    The parent class _call_llm() is bypassed; this class uses its own
    _call_llm_with_logprobs() that sets logprobs=True on the API call.
    The full messages list and the summed log-prob are stored in AgentInfo.extra_info
    alongside the existing "response" key, so they land in the step pickle files
    that BrowserGym writes to disk.
    """

    def get_action(self, obs: dict):
        from browsergym.experiments.agent import AgentInfo

        user_content = self._build_user_message(obs)
        messages = list(self._history) + [{"role": "user", "content": user_content}]

        response_text, action_logprob = self._call_llm_with_logprobs(messages)
        action = self._parse_action(response_text)

        self._history.append({"role": "user", "content": user_content})
        self._history.append({"role": "assistant", "content": response_text})

        # Store full messages (system + history + user) for training
        full_messages = [{"role": "system", "content": self._system_prompt}] + messages

        return action, AgentInfo(extra_info={
            "response": response_text,
            "messages": full_messages,
            "action_logprob": action_logprob,
        })

    def _call_llm_with_logprobs(self, messages: list) -> tuple[str, float]:
        """Call vLLM with logprobs=True; return (response_text, summed_logprob)."""
        full_messages = [{"role": "system", "content": self._system_prompt}] + messages
        response = self._client.chat.completions.create(
            model=self.model_name,
            messages=full_messages,
            max_tokens=self._max_tokens,
            temperature=self._temperature,
            top_p=self._top_p,
            logprobs=True,
            top_logprobs=1,
        )
        text = response.choices[0].message.content
        token_logprobs = response.choices[0].logprobs.content or []
        logprob = sum(tl.logprob for tl in token_logprobs)
        return text, logprob

    def _call_llm(self, messages: list) -> str:
        """Fallback for parent code paths; delegates to _call_llm_with_logprobs."""
        text, _ = self._call_llm_with_logprobs(messages)
        return text


@dataclasses.dataclass
class RecordingEVOCUAAgentArgs(EVOCUAAgentArgs):
    """AgentArgs that produces a RecordingEVOCUAAgent."""

    def make_agent(self) -> RecordingEVOCUAAgent:
        return RecordingEVOCUAAgent(
            model_name=self.model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
            use_element_from_point=self.use_element_from_point,
        )


def _parse_step_index(pkl_path: Path) -> int:
    """Extract the integer step index from a filename like step_1.pkl.gz.

    Path.stem on 'step_1.pkl.gz' yields 'step_1.pkl' (only the last suffix
    is stripped), so we parse from the filename directly.
    """
    # e.g. "step_1.pkl.gz" → "1"
    return int(pkl_path.name.split("_")[1].split(".")[0])


def extract_trajectory_from_exp_dir(
    exp_dir: str,
    task_name: str,
    task_seed: int,
) -> BrowserGymTrajectory:
    """
    Build a BrowserGymTrajectory from a completed BrowserGym experiment directory.

    Reads:
    - summary_info.json → cum_reward, n_steps, truncated
    - step_N.pkl.gz     → messages, response, action_logprob, action, action_error

    Step pickles are written by BrowserGym's experiment loop. The step index N in
    step_N.pkl.gz is 1-based: step_1.pkl.gz is the first agent action.
    Step 0 (step_0.pkl.gz) is the initial observation before any agent action — skip it.
    """
    exp_path = Path(exp_dir)

    with open(exp_path / "summary_info.json", encoding="utf-8") as f:
        summary = json.load(f)

    cum_reward = float(summary.get("cum_reward", 0.0))
    n_steps = int(summary.get("n_steps", 0))
    truncated = bool(summary.get("truncated", False))

    steps: list[BrowserGymStep] = []
    # Collect step_1.pkl.gz, step_2.pkl.gz, ... in order
    pkl_files = sorted(
        exp_path.glob("step_*.pkl.gz"),
        key=_parse_step_index,
    )

    for pkl_path in pkl_files:
        step_idx_raw = _parse_step_index(pkl_path)

        with gzip.open(pkl_path, "rb") as f:
            step_data = pickle.load(f)

        # Support both dict (tests) and StepInfo dataclass (real BrowserGym).
        # Step files are 0-indexed: step_0.pkl.gz is the first agent action.
        # Skip terminal steps that have no agent action (action is None).
        if isinstance(step_data, dict):
            if step_data.get("action") is None:
                continue
            extra = step_data.get("agent_info", {}).get("extra_info", {})
            action = step_data.get("action", "")
            action_error = step_data.get("action_exec_result", "")
        else:
            # BrowserGym StepInfo dataclass:
            # - agent_info is an AgentInfo object (use .extra_info attribute)
            # - action_error is in obs['last_action_error'] (reflects previous step's error)
            if step_data.action is None:
                continue
            ai = step_data.agent_info
            extra = ai.extra_info if hasattr(ai, "extra_info") else {}
            action = step_data.action
            action_error = (step_data.obs or {}).get("last_action_error", "") or ""

        steps.append(BrowserGymStep(
            step_idx=step_idx_raw,
            messages=extra.get("messages", []),
            response=extra.get("response", ""),
            action=action,
            action_logprob=float(extra.get("action_logprob", 0.0)),
            action_error=str(action_error),
        ))

    return BrowserGymTrajectory(
        episode_id=new_episode_id(),
        task_name=task_name,
        task_seed=task_seed,
        steps=steps,
        cum_reward=cum_reward,
        n_steps=n_steps,
        truncated=truncated,
    )


def collect_episodes(
    task_names: Sequence[str],
    base_url: str,
    api_key: str,
    model_name: str,
    n_repeat: int,
    output_dir: str,
    max_steps: int = 15,
    temperature: float = 0.5,
    max_tokens: int = 4096,
    headless: bool = True,
    results_dir: str = "./results",
    wa_env: dict | None = None,
) -> list[BrowserGymTrajectory]:
    """
    Run BrowserGym episodes and save BrowserGymTrajectory JSON files.

    Args:
        task_names:  List of task IDs e.g. ["webarena_verified.196.516.2", ...]
        n_repeat:    Number of rollouts per task (G in GRPO; use temperature > 0)
        output_dir:  Directory where trajectory JSON files are saved
        wa_env:      WebArena environment variables. If None, reads from os.environ.

    Returns:
        List of BrowserGymTrajectory objects (also written to output_dir/*.json).
    """
    import os

    if wa_env:
        for k, v in wa_env.items():
            os.environ[k] = v

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    agent_args = RecordingEVOCUAAgentArgs(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=temperature,
    )

    trajectories: list[BrowserGymTrajectory] = []
    for task_name in task_names:
        for repeat_idx in range(n_repeat):
            env_args = EnvArgs(
                task_name=task_name,
                task_seed=42 + repeat_idx,  # different seed → different page state
                max_steps=max_steps,
                headless=headless,
            )
            exp_args = ExpArgs(env_args=env_args, agent_args=agent_args)
            exp_args.prepare(results_dir)

            logger.info(f"Collecting {task_name} repeat={repeat_idx} → {exp_args.exp_dir}")
            try:
                exp_args.run()
            except Exception as e:
                logger.warning(f"Episode failed: {e}")

            traj = extract_trajectory_from_exp_dir(
                exp_dir=exp_args.exp_dir,
                task_name=task_name,
                task_seed=42 + repeat_idx,
            )

            traj_filename = f"{traj.episode_id}.json"
            traj.save(str(output_path / traj_filename))
            trajectories.append(traj)
            logger.info(
                f"  reward={traj.cum_reward:.1f} steps={traj.n_steps} → {traj_filename}"
            )

    return trajectories
