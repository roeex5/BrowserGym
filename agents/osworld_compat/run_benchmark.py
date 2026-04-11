#!/usr/bin/env python3
"""Run MolmoWebAgent against the full webarena_verified benchmark sequentially.

Resumes automatically: tasks whose result directory already exists are skipped.

Usage (from repo root, venv active):
    cd agents/osworld_compat
    WA_SHOPPING=http://localhost:7770 \\
    WA_SHOPPING_ADMIN=http://localhost:7771 \\
    WA_REDDIT=http://localhost:9999 \\
    WA_GITLAB=http://localhost:9999 \\
    WA_WIKIPEDIA=http://localhost:9999 \\
    WA_MAP=http://localhost:9999 \\
    WA_HOMEPAGE=http://localhost:9999 \\
    python run_benchmark.py \\
        --base_url http://localhost:8101/v1 \\
        --results_dir /mnt/data/roee/benchmark_results/browsergym/molmoweb_full_bench \\
        --output /mnt/data/roee/benchmark_results/browsergym/molmoweb_full_bench/results.json
"""

from __future__ import annotations

import argparse
import importlib.resources as _res
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [bench] %(message)s",
)
logger = logging.getLogger("bench")


def _load_all_task_ids() -> list[str]:
    data_path = _res.files("webarena_verified") / "assets" / "dataset" / "webarena-verified.json"
    with data_path.open() as f:
        tasks = json.load(f)
    return [
        f"webarena_verified.{t['intent_template_id']}.{t['task_id']}.{t['revision']}"
        for t in tasks
    ]


def _result_exists(results_dir: str, task_name: str) -> bool:
    """Return True if a completed summary_info.json already exists for this task."""
    p = Path(results_dir)
    # ExpArgs uses a directory name that encodes the task name
    suffix = task_name.replace("webarena_verified.", "webarena_verified.")
    for d in p.glob(f"*{task_name.split('webarena_verified.')[-1]}*"):
        if (d / "summary_info.json").exists():
            return True
    return False


def run_one(
    task_name: str,
    base_url: str,
    model_name: str,
    results_dir: str,
    max_steps: int,
) -> dict:
    from browsergym.experiments import EnvArgs, ExpArgs, get_exp_result
    from molmoweb_agent import MolmoWebAgentArgs

    agent_args = MolmoWebAgentArgs(
        model_name=model_name,
        base_url=base_url,
        api_key="none",
    )
    env_args = EnvArgs(
        task_name=task_name,
        task_seed=42,
        max_steps=max_steps,
        headless=True,
    )
    exp_args = ExpArgs(env_args=env_args, agent_args=agent_args)
    exp_args.prepare(results_dir)

    t0 = time.time()
    reward, n_steps, error = 0.0, 0, None

    _RETRYABLE = (
        "connectionerror", "apiconnection", "connection reset",
        "connection refused", "remotedisconnected", "500",
    )

    for attempt in range(3):
        try:
            exp_args.run()
            result = get_exp_result(exp_args.exp_dir)
            record = result.get_exp_record()
            reward = float(record.get("cum_reward", 0.0))
            n_steps = int(record.get("n_steps", 0))
            error = None
            break
        except Exception as exc:
            exc_str = str(exc)
            exc_type = type(exc).__name__
            is_retryable = any(
                kw in exc_str.lower() or kw in exc_type.lower()
                for kw in _RETRYABLE
            )
            if is_retryable and attempt < 2:
                logger.warning("Retryable error on attempt %d: %s", attempt + 1, exc_str[:80])
                time.sleep(15 * (attempt + 1))
                continue
            error = exc_str[:120]
            break

    return {
        "task_name": task_name,
        "reward": reward,
        "n_steps": n_steps,
        "duration_s": round(time.time() - t0, 1),
        "error": error,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Full webarena_verified benchmark for MolmoWebAgent")
    p.add_argument("--base_url", default="http://localhost:8101/v1")
    p.add_argument("--model_name", default="allenai/MolmoWeb-8B")
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument(
        "--results_dir",
        default="/mnt/data/roee/benchmark_results/browsergym/molmoweb_full_bench",
    )
    p.add_argument(
        "--output",
        default="/mnt/data/roee/benchmark_results/browsergym/molmoweb_full_bench/results.json",
    )
    p.add_argument(
        "--sites",
        default=None,
        help="Comma-separated site filter, e.g. 'shopping,shopping_admin'. Default: all sites.",
    )
    args = p.parse_args()

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output)

    # Load dataset to optionally filter by site and to get per-task metadata
    data_path = _res.files("webarena_verified") / "assets" / "dataset" / "webarena-verified.json"
    with data_path.open() as f:
        all_tasks_data = json.load(f)

    site_filter = set(args.sites.split(",")) if args.sites else None
    if site_filter:
        all_tasks_data = [
            t for t in all_tasks_data
            if set(t.get("sites", [])).issubset(site_filter)
        ]

    all_task_names = [
        f"webarena_verified.{t['intent_template_id']}.{t['task_id']}.{t['revision']}"
        for t in all_tasks_data
    ]

    # Load existing results for resume
    existing: dict[str, dict] = {}
    if output_path.exists():
        with output_path.open() as f:
            existing = json.load(f)
        logger.info("Resuming: %d tasks already in results file", len(existing))

    pending = [t for t in all_task_names if t not in existing]
    logger.info(
        "Total tasks: %d | Done: %d | Pending: %d",
        len(all_task_names), len(existing), len(pending),
    )
    if site_filter:
        logger.info("Site filter: %s", site_filter)

    # Estimate time
    avg_s = 180  # ~3 min per task
    eta_h = len(pending) * avg_s / 3600
    logger.info("Estimated time at ~3 min/task: %.1f hours", eta_h)

    results = dict(existing)
    t_start = time.time()
    n_success = sum(1 for r in results.values() if r.get("reward", 0) > 0)

    for i, task_name in enumerate(pending):
        logger.info(
            "[%d/%d] Starting %s", i + 1, len(pending), task_name
        )
        res = run_one(
            task_name=task_name,
            base_url=args.base_url,
            model_name=args.model_name,
            results_dir=args.results_dir,
            max_steps=args.max_steps,
        )
        results[task_name] = res
        if res["reward"] > 0:
            n_success += 1

        status = "✓" if res["reward"] > 0 else "✗"
        logger.info(
            "  %s reward=%.2f steps=%d time=%.0fs%s",
            status, res["reward"], res["n_steps"], res["duration_s"],
            f"  ERR={res['error']}" if res.get("error") else "",
        )

        # Running stats
        done_so_far = len(existing) + i + 1
        total_done = done_so_far
        overall_success = sum(1 for r in results.values() if r.get("reward", 0) > 0)
        logger.info(
            "  Running total: %d/%d = %.1f%%",
            overall_success, total_done,
            100 * overall_success / max(total_done, 1),
        )

        # Save after every task
        with output_path.open("w") as f:
            json.dump(results, f, indent=2)

    elapsed = time.time() - t_start
    total_done = len(results)
    overall_success = sum(1 for r in results.values() if r.get("reward", 0) > 0)
    logger.info(
        "\n=== BENCHMARK COMPLETE ===\n"
        "Tasks: %d  |  Successes: %d  |  Rate: %.1f%%\n"
        "Elapsed: %.1f min  |  Results: %s",
        total_done, overall_success,
        100 * overall_success / max(total_done, 1),
        elapsed / 60,
        args.output,
    )


if __name__ == "__main__":
    # Each worker process needs the script dir on sys.path
    _script_dir = str(Path(__file__).parent.resolve())
    if _script_dir not in sys.path:
        sys.path.insert(0, _script_dir)
    main()
