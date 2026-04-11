"""Quick MiniWoB++ evaluation for EVOCUAOsworldAgent.

Runs a set of MiniWoB tasks with multiple seeds and reports success rates.
No Docker needed — MiniWoB uses local HTML pages.

Usage:
    python eval_miniwob.py --base_url http://localhost:8100/v1 --n_seeds 3
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from browsergym.experiments import AbstractAgentArgs, EnvArgs, ExpArgs, get_exp_result
from agent import EVOCUAOsworldAgent

logging.basicConfig(level=logging.WARNING, format="%(asctime)s [eval_miniwob] %(message)s")
logger = logging.getLogger("eval_miniwob")
logger.setLevel(logging.INFO)

# Tasks chosen to cover: pure click, click+type, scroll, multi-step navigation
TASKS = [
    # Pure click — simplest possible
    "miniwob.click-button",
    "miniwob.click-link",
    "miniwob.click-dialog",
    # Click + type
    "miniwob.enter-text",
    "miniwob.login-user",
    # Scroll
    "miniwob.scroll-text",
    "miniwob.click-scroll-list",
    # Multi-step / tab navigation
    "miniwob.click-tab-2",
    "miniwob.email-inbox",
    # Search / autocomplete
    "miniwob.search-engine",
]


@dataclasses.dataclass
class EVOCUAAgentArgs(AbstractAgentArgs):
    model_name: str = "meituan/EvoCUA-32B-20260105"
    base_url: str = "http://localhost:8100/v1"
    api_key: str = "none"
    max_tokens: int = 4096
    temperature: float = 0.0
    top_p: float = 0.9

    def make_agent(self):
        return EVOCUAOsworldAgent(
            model_name=self.model_name,
            base_url=self.base_url,
            api_key=self.api_key,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )


def _run_one(task_name: str, seed: int, agent_args, results_dir: str, max_steps: int) -> dict:
    exp_args = ExpArgs(
        env_args=EnvArgs(task_name=task_name, max_steps=max_steps, headless=True),
        agent_args=agent_args,
        exp_id=f"miniwob_{task_name.split('.')[-1]}_seed{seed}",
    )
    exp_args.prepare(results_dir)
    t0 = time.time()
    try:
        exp_args.run()
        result = get_exp_result(exp_args.exp_dir)
        info = result.summary_info
        reward = info.get("cum_reward", 0.0)
        steps = info.get("n_steps", -1)
        err = info.get("err_msg", None)
    except Exception as e:
        reward = 0.0
        steps = -1
        err = str(e)[:120]
    elapsed = time.time() - t0
    return {"task": task_name, "seed": seed, "reward": reward, "steps": steps,
            "time": round(elapsed), "err": err}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_url", default="http://localhost:8100/v1")
    p.add_argument("--model_name", default="meituan/EvoCUA-32B-20260105")
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--n_seeds", type=int, default=3, help="Seeds per task")
    p.add_argument("--n_workers", type=int, default=2)
    p.add_argument("--results_dir", default="/mnt/data/roee/benchmark_results/browsergym/miniwob")
    p.add_argument("--output", default="/mnt/data/roee/train_runs/browsergym/miniwob_results.json")
    args = p.parse_args()

    agent_args = EVOCUAAgentArgs(
        model_name=args.model_name,
        base_url=args.base_url,
    )

    jobs = [(task, seed) for task in TASKS for seed in range(args.n_seeds)]
    logger.info(f"Running {len(jobs)} jobs ({len(TASKS)} tasks × {args.n_seeds} seeds) | {args.n_workers} workers")

    all_results = []
    with ProcessPoolExecutor(max_workers=args.n_workers) as pool:
        futures = {
            pool.submit(_run_one, task, seed, agent_args, args.results_dir, args.max_steps): (task, seed)
            for task, seed in jobs
        }
        for fut in as_completed(futures):
            r = fut.result()
            all_results.append(r)
            status = "✓" if r["reward"] > 0 else "✗"
            logger.info(f"  {status} {r['task'].split('.')[-1]} seed={r['seed']} | "
                        f"reward={r['reward']:.1f} steps={r['steps']} time={r['time']}s")

    # Summary
    print("\n=== MINIWOB RESULTS ===")
    by_task: dict[str, list] = {}
    for r in all_results:
        by_task.setdefault(r["task"], []).append(r["reward"])

    for task in TASKS:
        rewards = by_task.get(task, [])
        rate = sum(1 for r in rewards if r > 0) / len(rewards) if rewards else 0
        avg = sum(rewards) / len(rewards) if rewards else 0
        short = task.split(".")[-1]
        print(f"  {short:30s}  {rate*100:5.1f}% ({sum(1 for r in rewards if r>0)}/{len(rewards)})")

    total_success = sum(1 for r in all_results if r["reward"] > 0)
    print(f"\nOverall: {total_success}/{len(all_results)} ({total_success/len(all_results)*100:.1f}%)")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
