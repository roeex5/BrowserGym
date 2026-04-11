#!/usr/bin/env python3
"""
sweep.py — Temperature sweep for GRPO task calibration.

Finds which tasks have "calibrated difficulty": the model sometimes succeeds
and sometimes fails, making them useful for GRPO (non-zero reward variance).

Algorithm:
  Pass 1 (T=0.10): sample N shopping tasks, 1 rollout each
  Pass 2 (T=0.30): tasks that succeeded at T=0.10
  Pass 3 (T=0.50): tasks still succeeding at T=0.30

T_critical: the lowest temperature where the task first fails.
  - "trivial"  → succeeds even at T=0.50  (exclude from GRPO — always succeeds)
  - "easy"     → fails at T=0.30-0.50     (GRPO candidate at T=0.30-0.40)
  - "hard"     → fails at T=0.10-0.30     (GRPO candidate at T=0.10-0.20)
  - "unsolved" → fails even at T=0.10     (exclude from GRPO — model can't do it)

Usage:
    cd /home/roee/src/auto/BrowserGym/agents/osworld_compat
    WA_SHOPPING=http://localhost:7770 WA_SHOPPING_ADMIN=http://localhost:7771 \\
    python sweep.py \\
        --n_tasks 100 --n_workers 4 \\
        --base_url http://localhost:8100/v1 \\
        --output ../../train_runs/sweep_results.json
"""
from __future__ import annotations

import argparse
import importlib.resources as _res
import json
import logging
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [sweep] %(message)s",
)
logger = logging.getLogger("sweep")

# ---------------------------------------------------------------------------
# Shopping task pool (loaded at import time — fast, no GPU needed)
# ---------------------------------------------------------------------------

def _load_shopping_task_ids() -> list[str]:
    data_path = _res.files("webarena_verified") / "assets" / "dataset" / "webarena-verified.json"
    with data_path.open() as f:
        tasks = json.load(f)
    return [
        f"webarena_verified.{t['intent_template_id']}.{t['task_id']}.{t['revision']}"
        for t in tasks
        if set(t.get("sites", [])).issubset({"shopping", "shopping_admin"})
    ]

SHOPPING_TASK_IDS: list[str] = _load_shopping_task_ids()

# ---------------------------------------------------------------------------
# MolmoWeb probe task list (12 webarena_verified shopping tasks)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Worker function (runs in a subprocess — must be top-level for pickling)
# ---------------------------------------------------------------------------

def _run_one_episode(
    task_name: str,
    temperature: float,
    base_url: str,
    model_name: str,
    results_dir: str,
    max_steps: int,
) -> dict:
    """Run a single BrowserGym episode. Executed in a worker process."""
    import sys, time
    from pathlib import Path

    # Each subprocess needs its own sys.path entry
    _script_dir = str(Path(__file__).parent.resolve())
    if _script_dir not in sys.path:
        sys.path.insert(0, _script_dir)

    from browsergym.experiments import EnvArgs, ExpArgs, get_exp_result
    from run import EVOCUAAgentArgs

    agent_args = EVOCUAAgentArgs(
        model_name=model_name,
        base_url=base_url,
        api_key="none",
        max_tokens=4096,
        temperature=temperature,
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

    _RETRYABLE = ("connectionerror", "apiconnection", "connection reset",
                  "connection refused", "remotedisconnected", "500")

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
                time.sleep(10 * (attempt + 1))
                continue
            error = exc_str[:120]
            break

    return {
        "task_name": task_name,
        "temperature": temperature,
        "reward": reward,
        "n_steps": n_steps,
        "duration_s": round(time.time() - t0, 1),
        "error": error,
    }


# ---------------------------------------------------------------------------
# MolmoWeb worker function (runs in a subprocess — top-level for pickling)
# ---------------------------------------------------------------------------

def _run_one_episode_molmoweb(
    task_name: str,
    base_url: str,
    model_name: str,
    results_dir: str,
    max_steps: int,
) -> dict:
    """Run a single BrowserGym episode with MolmoWebAgent. Executed in a worker process."""
    import sys, time
    from pathlib import Path

    _script_dir = str(Path(__file__).parent.resolve())
    if _script_dir not in sys.path:
        sys.path.insert(0, _script_dir)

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

    _RETRYABLE = ("connectionerror", "apiconnection", "connection reset",
                  "connection refused", "remotedisconnected", "500")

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
                time.sleep(10 * (attempt + 1))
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


# ---------------------------------------------------------------------------
# MolmoWeb probe sweep
# ---------------------------------------------------------------------------

def run_molmoweb_probe(
    base_url: str = "http://localhost:8100/v1",
    model_name: str = "allenai/MolmoWeb-8B",
    max_steps: int = 15,
    n_workers: int = 2,
    results_dir: str = "./results/molmoweb_probe",
) -> list[dict]:
    """Run MolmoWeb against the 12-task probe set and print a summary."""
    logger.info(
        f"--- MolmoWeb probe | {len(MOLMOWEB_PROBE_TASKS)} tasks | {n_workers} workers ---"
    )
    logger.info(f"  base_url={base_url}  model={model_name}  max_steps={max_steps}")
    t_start = time.time()
    results = []

    futures_map = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for i, task_name in enumerate(MOLMOWEB_PROBE_TASKS):
            if i > 0 and i < n_workers:
                time.sleep(8)
            fut = pool.submit(
                _run_one_episode_molmoweb,
                task_name, base_url, model_name, results_dir, max_steps,
            )
            futures_map[fut] = task_name

        for fut in as_completed(futures_map):
            task_name = futures_map[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {
                    "task_name": task_name,
                    "reward": 0.0,
                    "n_steps": 0,
                    "duration_s": 0.0,
                    "error": str(exc)[:120],
                }
            results.append(res)
            status = "✓" if res["reward"] > 0 else "✗"
            logger.info(
                f"  {status} {task_name} | reward={res['reward']:.1f} "
                f"steps={res['n_steps']} time={res['duration_s']:.0f}s"
                + (f" ERR={res['error']}" if res.get("error") else "")
            )

    elapsed = time.time() - t_start
    n_success = sum(1 for r in results if r["reward"] > 0)
    logger.info(
        f"Probe complete in {elapsed/60:.1f} min | "
        f"{n_success}/{len(results)} succeeded ({100*n_success/max(len(results),1):.0f}%) | "
        f"avg {elapsed/max(len(results),1):.0f}s per task"
    )
    return results


# ---------------------------------------------------------------------------
# Parallel runner
# ---------------------------------------------------------------------------

def run_pass(
    task_names: list[str],
    temperature: float,
    n_workers: int,
    base_url: str,
    model_name: str,
    results_dir: str,
    max_steps: int,
    pass_label: str,
) -> list[dict]:
    """Run all tasks in this pass with n_workers parallel workers."""
    logger.info(
        f"--- {pass_label} | T={temperature} | {len(task_names)} tasks | {n_workers} workers ---"
    )
    t_pass_start = time.time()
    results = []

    futures_map = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for i, task_name in enumerate(task_names):
            if i > 0 and i < n_workers:
                # Stagger initial submissions to avoid thundering herd on vLLM:
                # all workers would otherwise complete browser setup simultaneously
                # and fire their first LLM request at exactly the same moment.
                time.sleep(8)
            fut = pool.submit(
                _run_one_episode,
                task_name, temperature, base_url, model_name, results_dir, max_steps,
            )
            futures_map[fut] = task_name

        for fut in as_completed(futures_map):
            task_name = futures_map[fut]
            try:
                res = fut.result()
            except Exception as exc:
                res = {
                    "task_name": task_name,
                    "temperature": temperature,
                    "reward": 0.0,
                    "n_steps": 0,
                    "duration_s": 0.0,
                    "error": str(exc)[:120],
                }
            results.append(res)
            status = "✓" if res["reward"] > 0 else "✗"
            logger.info(
                f"  {status} {task_name} | reward={res['reward']:.1f} "
                f"steps={res['n_steps']} time={res['duration_s']:.0f}s"
                + (f" ERR={res['error']}" if res.get("error") else "")
            )

    elapsed = time.time() - t_pass_start
    n_success = sum(1 for r in results if r["reward"] > 0)
    logger.info(
        f"Pass complete in {elapsed/60:.1f} min | "
        f"{n_success}/{len(results)} succeeded ({100*n_success/max(len(results),1):.0f}%) | "
        f"avg {elapsed/max(len(results),1):.0f}s per task"
    )
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Temperature sweep for GRPO task calibration")
    p.add_argument("sweep", nargs="?", default="temperature",
                   choices=["temperature", "molmoweb_probe"],
                   help="Which sweep to run (default: temperature)")
    p.add_argument("--n_tasks",   type=int, default=100, help="Tasks for pass 1")
    p.add_argument("--n_workers", type=int, default=2,   help="Parallel workers")
    p.add_argument("--base_url",  default="http://localhost:8100/v1")
    p.add_argument("--model_name", default="meituan/EvoCUA-32B-20260105")
    p.add_argument("--max_steps", type=int, default=15)
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument("--results_dir", default="./results")
    p.add_argument("--output",    default="../../train_runs/sweep_results.json")
    p.add_argument("--temperatures", default="0.1,0.3,0.5",
                   help="Comma-separated temperature schedule")
    args = p.parse_args()

    if args.sweep == "molmoweb_probe":
        # Use MolmoWeb-specific defaults unless the user explicitly overrides them
        probe_base_url = args.base_url
        probe_model = (
            "allenai/MolmoWeb-8B"
            if args.model_name == "meituan/EvoCUA-32B-20260105"  # still the default
            else args.model_name
        )
        probe_results_dir = (
            "./results/molmoweb_probe"
            if args.results_dir == "./results"  # still the default
            else args.results_dir
        )
        run_molmoweb_probe(
            base_url=probe_base_url,
            model_name=probe_model,
            max_steps=args.max_steps,
            n_workers=args.n_workers,
            results_dir=probe_results_dir,
        )
        return

    temperatures = [float(t) for t in args.temperatures.split(",")]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Stratified sample: 1 task per intent template, then fill up to n_tasks
    data_path = _res.files("webarena_verified") / "assets" / "dataset" / "webarena-verified.json"
    with data_path.open() as f:
        all_tasks_data = json.load(f)

    shopping_tasks_data = [
        t for t in all_tasks_data
        if set(t.get("sites", [])).issubset({"shopping", "shopping_admin"})
    ]

    rng = random.Random(args.seed)
    rng.shuffle(shopping_tasks_data)

    # One task per template first, then fill remaining slots
    seen_templates: set[int] = set()
    stratified: list[dict] = []
    remaining: list[dict] = []
    for t in shopping_tasks_data:
        tid = t["intent_template_id"]
        if tid not in seen_templates:
            seen_templates.add(tid)
            stratified.append(t)
        else:
            remaining.append(t)

    sampled_data = (stratified + remaining)[: args.n_tasks]
    task_names = [
        f"webarena_verified.{t['intent_template_id']}.{t['task_id']}.{t['revision']}"
        for t in sampled_data
    ]

    logger.info(f"Shopping task pool: {len(SHOPPING_TASK_IDS)} tasks")
    logger.info(f"Sampled: {len(task_names)} tasks across "
                f"{len(set(t['intent_template_id'] for t in sampled_data))} intent templates")
    logger.info(f"Temperature schedule: {temperatures}")
    logger.info(f"Workers: {args.n_workers}")

    # Per-task result tracking: task_name → {temp: reward}
    by_task: dict[str, dict] = {t: {} for t in task_names}

    t_total_start = time.time()

    current_tasks = list(task_names)  # starts as all tasks
    for i, temp in enumerate(temperatures):
        if not current_tasks:
            logger.info(f"No tasks left for T={temp} — stopping early.")
            break

        pass_label = f"Pass {i+1}"
        pass_results = run_pass(
            task_names=current_tasks,
            temperature=temp,
            n_workers=args.n_workers,
            base_url=args.base_url,
            model_name=args.model_name,
            results_dir=args.results_dir,
            max_steps=args.max_steps,
            pass_label=pass_label,
        )

        for res in pass_results:
            by_task[res["task_name"]][temp] = {
                "reward": res["reward"],
                "n_steps": res["n_steps"],
                "duration_s": res["duration_s"],
            }

        # Next pass: only tasks that succeeded this pass
        current_tasks = [
            r["task_name"] for r in pass_results if r["reward"] > 0
        ]
        logger.info(f"Tasks advancing to next pass: {len(current_tasks)}")

        # Save intermediate results after each pass
        _save_results(by_task, temperatures, output_path, time.time() - t_total_start)

    _save_results(by_task, temperatures, output_path, time.time() - t_total_start)
    _print_summary(by_task, temperatures, task_names)


def _save_results(by_task: dict, temperatures: list[float], output_path: Path, elapsed_s: float) -> None:
    # Add T_critical annotation
    annotated = {}
    for task_name, temp_results in by_task.items():
        entry = dict(temp_results)
        # T_critical: lowest temp where the task first failed
        t_critical = None
        for temp in sorted(temperatures):
            if temp in entry and entry[temp]["reward"] == 0.0:
                t_critical = temp
                break

        if t_critical is None and len(entry) > 0:
            # Succeeded at all temperatures tested so far
            max_tested = max(t for t in temperatures if t in entry)
            category = "trivial" if max_tested >= 0.5 else "pending"
        elif t_critical == min(temperatures):
            category = "unsolved"
        elif t_critical is not None:
            category = f"T_crit={t_critical}"
        else:
            category = "unknown"

        annotated[task_name] = {"results": entry, "T_critical": t_critical, "category": category}

    output = {
        "temperatures": temperatures,
        "n_tasks": len(by_task),
        "elapsed_min": round(elapsed_s / 60, 1),
        "tasks": annotated,
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)


def _print_summary(by_task: dict, temperatures: list[float], all_tasks: list[str]) -> None:
    logger.info("\n=== SWEEP SUMMARY ===")
    counts: dict = {t: {"success": 0, "fail": 0} for t in temperatures}
    for task_name, temp_results in by_task.items():
        for temp, r in temp_results.items():
            if r["reward"] > 0:
                counts[temp]["success"] += 1
            else:
                counts[temp]["fail"] += 1

    for temp in sorted(temperatures):
        s = counts[temp]["success"]
        f = counts[temp]["fail"]
        total = s + f
        pct = 100 * s / max(total, 1)
        logger.info(f"  T={temp:.2f}: {s}/{total} succeeded ({pct:.0f}%)")

    # Categorise tasks
    unsolved = trivial = 0
    t_critical_tasks = []
    for task_name, temp_results in by_task.items():
        all_fail = all(r["reward"] == 0.0 for r in temp_results.values())
        all_pass = all(r["reward"] > 0.0 for r in temp_results.values()) and len(temp_results) == len(temperatures)
        if all_fail:
            unsolved += 1
        elif all_pass:
            trivial += 1
        else:
            # Has a transition point
            for temp in sorted(temperatures):
                if temp in temp_results and temp_results[temp]["reward"] == 0.0:
                    t_critical_tasks.append((task_name, temp))
                    break

    logger.info(f"\nTask categories:")
    logger.info(f"  Unsolved (fail at all temps):  {unsolved}")
    logger.info(f"  Trivial  (pass at all temps):  {trivial}")
    logger.info(f"  Has T_critical:                {len(t_critical_tasks)}")
    logger.info(f"\nGRPO candidates (tasks with T_critical):")
    for task_name, t_crit in t_critical_tasks[:20]:
        logger.info(f"  T_crit={t_crit:.2f} | {task_name}")
    if len(t_critical_tasks) > 20:
        logger.info(f"  ... and {len(t_critical_tasks) - 20} more")


if __name__ == "__main__":
    main()
