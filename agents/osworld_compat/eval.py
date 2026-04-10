"""
Phase 4a evaluation harness.

Usage:
    # Evaluate base model (vLLM already running on port 8100):
    WA_SHOPPING=http://localhost:7770 ... python eval.py \
        --task_split_path ./train_runs/task_split.json \
        --output_dir ./train_runs/eval_results/round_000 \
        --round_id 0

    # Evaluate after training (redeploy checkpoint to vLLM first):
    WA_SHOPPING=http://localhost:7770 ... python eval.py \
        --task_split_path ./train_runs/task_split.json \
        --output_dir ./train_runs/eval_results/round_001 \
        --round_id 1

Runs the fixed eval split from task_split.json using the vLLM endpoint.
Writes per-task results and aggregate success_rate to output_dir.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from browsergym.experiments import EnvArgs, ExpArgs, get_exp_result

from run import EVOCUAAgentArgs
from tasks import load_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
)
logger = logging.getLogger("eval")


def run_eval(
    eval_task_ids: list[str],
    output_dir: str,
    round_id: int,
    base_url: str = "http://localhost:8100/v1",
    api_key: str = "none",
    model_name: str = "meituan/EvoCUA-32B-20260105",
    max_steps: int = 15,
    max_tokens: int = 4096,
    headless: bool = True,
    results_dir: str = "./results",
) -> dict:
    """
    Run eval split and return aggregate metrics.

    Returns:
        dict with keys: round_id, success_rate, n_tasks, per_task (list of dicts)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    agent_args = EVOCUAAgentArgs(
        model_name=model_name,
        base_url=base_url,
        api_key=api_key,
        max_tokens=max_tokens,
        temperature=0.0,   # deterministic for evaluation
    )

    per_task = []
    for task_name in eval_task_ids:
        env_args = EnvArgs(
            task_name=task_name,
            task_seed=42,
            max_steps=max_steps,
            headless=headless,
        )
        exp_args = ExpArgs(env_args=env_args, agent_args=agent_args)
        exp_args.prepare(results_dir)

        logger.info(f"Evaluating {task_name} → {exp_args.exp_dir}")
        try:
            exp_args.run()
            result = get_exp_result(exp_args.exp_dir)
            record = result.get_exp_record()
            cum_reward = record.get("cum_reward", 0.0)
        except Exception as e:
            logger.warning(f"Eval episode failed for {task_name}: {e}")
            cum_reward = 0.0

        per_task.append({"task_name": task_name, "cum_reward": cum_reward})
        logger.info(f"  {task_name}: reward={cum_reward:.1f}")

    n_tasks = len(per_task)
    success_rate = sum(t["cum_reward"] for t in per_task) / n_tasks if n_tasks else 0.0

    report = {
        "round_id": round_id,
        "success_rate": success_rate,
        "n_tasks": n_tasks,
        "per_task": per_task,
    }

    report_path = output_path / "eval_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info(
        f"Eval complete: success_rate={success_rate:.3f} "
        f"({sum(1 for t in per_task if t['cum_reward'] > 0)}/{n_tasks} tasks) "
        f"→ {report_path}"
    )
    return report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4a evaluation harness")
    p.add_argument("--task_split_path", required=True,
                   help="Path to task_split.json from tasks.py save_split()")
    p.add_argument("--output_dir", required=True,
                   help="Directory for eval_report.json")
    p.add_argument("--round_id", type=int, default=0,
                   help="Training round number (for tracking)")
    p.add_argument("--base_url", default="http://localhost:8100/v1")
    p.add_argument("--api_key", default="none")
    p.add_argument("--model_name", default="meituan/EvoCUA-32B-20260105")
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--results_dir", default="./results")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    _, eval_ids = load_split(args.task_split_path)
    run_eval(
        eval_task_ids=eval_ids,
        output_dir=args.output_dir,
        round_id=args.round_id,
        base_url=args.base_url,
        api_key=args.api_key,
        model_name=args.model_name,
        max_steps=args.max_steps,
        max_tokens=args.max_tokens,
        results_dir=args.results_dir,
    )
