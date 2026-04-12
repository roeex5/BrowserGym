#!/usr/bin/env python3
"""Nova Act MiniWoB++ evaluation runner.

Bypasses BrowserGym's step loop. For each task:
  1. Open Nova Act's Playwright browser at the MiniWoB task URL.
  2. Initialize the episode with a fixed seed (JS injection).
  3. Retrieve the goal utterance from the page.
  4. Call nova.act(goal) — Nova Act performs click/type actions autonomously.
  5. Read WOB_RAW_REWARD_GLOBAL from the page to determine success.

No Docker, no network traces needed. MiniWoB reward is pure in-page JavaScript.

Usage:
    # Set NOVA_ACT_API_KEY (or NOVA_API_KEY) and MINIWOB_URL, then:
    python nova_act_miniwob.py

    # Or supply directly:
    NOVA_ACT_API_KEY=<key> \\
    MINIWOB_URL="file:///path/to/miniwob-plusplus/miniwob/html/miniwob/" \\
    python nova_act_miniwob.py --tasks click-button,login-user --seeds 1
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [nova_miniwob] %(message)s",
)
logger = logging.getLogger("nova_miniwob")

# Default smoke-test task list — same as MolmoWeb evaluation for comparability
DEFAULT_TASKS = [
    "click-button",
    "click-button-sequence",
    "click-color",
    "click-link",
    "click-checkboxes",
    "focus-text",
    "login-user",
    "navigate-tree",
    "enter-text",
    "use-autocomplete",
]

# MiniWoB seed for each run (deterministic)
_EPISODE_MAX_TIME = 100_000_000  # effectively unlimited (ms)


def _get_api_key(explicit: str | None = None) -> str:
    """Return Nova Act API key, checking NOVA_ACT_API_KEY then NOVA_API_KEY."""
    return (
        explicit
        or os.environ.get("NOVA_ACT_API_KEY")
        or os.environ.get("NOVA_API_KEY")
        or ""
    )


def _get_miniwob_url() -> str:
    url = os.environ.get("MINIWOB_URL", "")
    if not url:
        # Fallback: file:// path relative to this repo
        default = Path(__file__).parents[4] / "miniwob-plusplus/miniwob/html/miniwob/"
        url = default.as_uri() + "/"
    # Ensure trailing slash
    return url if url.endswith("/") else url + "/"


async def run_one(subdomain: str, seed: int, api_key: str, miniwob_url: str) -> dict:
    """Run one MiniWoB task/seed with Nova Act.

    Returns {task, seed, reward, n_steps, duration_s, error}.
    """
    from nova_act.asyncio.nova_act import NovaAct

    task_url = miniwob_url + subdomain + ".html"
    t0 = time.time()
    reward = 0.0
    n_steps = 0
    error = None
    goal = ""

    try:
        async with NovaAct(
            starting_page=task_url,
            nova_act_api_key=api_key,
            headless=True,
            ignore_https_errors=True,  # allows http://localhost URLs
        ) as nova:
            page = nova.page

            # Initialize the MiniWoB episode with a deterministic seed
            await page.evaluate(
                f"Math.seedrandom({seed}); "
                f"core.EPISODE_MAX_TIME = {_EPISODE_MAX_TIME}; "
                f"core.startEpisodeReal();"
            )
            await page.wait_for_function("() => WOB_TASK_READY", timeout=10_000)

            # Get the goal utterance
            utterance = await page.evaluate("core.getUtterance()")
            goal = utterance.get("utterance", utterance) if isinstance(utterance, dict) else str(utterance)
            logger.debug("  goal: %r", goal[:100])

            # Run Nova Act — it takes screenshots and performs click/type actions
            result = await nova.act(goal)
            n_steps = (
                result.metadata.num_steps_executed
                if result.metadata and result.metadata.num_steps_executed
                else 0
            )

            # Read reward from MiniWoB JavaScript state
            raw_reward = await page.evaluate("typeof WOB_RAW_REWARD_GLOBAL !== 'undefined' ? WOB_RAW_REWARD_GLOBAL : 0")
            reward = 1.0 if (raw_reward is not None and float(raw_reward) > 0) else 0.0

    except Exception as exc:
        error = str(exc)[:200]
        logger.warning("  Task %s seed=%d failed: %s", subdomain, seed, error[:80])

    return {
        "task": f"miniwob.{subdomain}",
        "seed": seed,
        "goal": goal[:120],
        "reward": reward,
        "n_steps": n_steps,
        "duration_s": round(time.time() - t0, 1),
        "error": error,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Nova Act MiniWoB++ evaluation")
    p.add_argument(
        "--tasks",
        default=",".join(DEFAULT_TASKS),
        help="Comma-separated MiniWoB subdomains (without 'miniwob.' prefix)",
    )
    p.add_argument("--seeds", type=int, default=1, help="Number of seeds per task")
    p.add_argument(
        "--nova_act_api_key",
        default="",
        help="Nova Act API key (default: $NOVA_ACT_API_KEY or $NOVA_API_KEY)",
    )
    p.add_argument(
        "--output",
        default="/mnt/data/roee/benchmark_results/browsergym/nova_act_miniwob_results.json",
    )
    args = p.parse_args()

    api_key = _get_api_key(args.nova_act_api_key)
    if not api_key:
        print("ERROR: Nova Act API key not found. Set NOVA_ACT_API_KEY or NOVA_API_KEY.", file=sys.stderr)
        sys.exit(1)

    miniwob_url = _get_miniwob_url()
    logger.info("MiniWoB URL: %s", miniwob_url)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    jobs = [(task, seed) for task in tasks for seed in range(args.seeds)]
    logger.info(
        "Running %d jobs (%d tasks × %d seeds) sequentially",
        len(jobs), len(tasks), args.seeds,
    )
    logger.info(
        "Rate limit estimate: ~%d API sessions (300 RPM / 5000 RPD free tier, well within limits)",
        len(jobs),
    )

    all_results: list[dict] = []

    async def run_all():
        for i, (subdomain, seed) in enumerate(jobs):
            logger.info("[%d/%d] %s seed=%d", i + 1, len(jobs), subdomain, seed)
            res = await run_one(subdomain, seed, api_key, miniwob_url)
            all_results.append(res)
            status = "✓" if res["reward"] > 0 else "✗"
            logger.info(
                "  %s reward=%.1f steps=%d time=%.0fs%s",
                status,
                res["reward"],
                res.get("n_steps", 0),
                res["duration_s"],
                f"  ERR={res['error'][:60]}" if res.get("error") else "",
            )

    asyncio.run(run_all())

    # Summary
    print("\n=== NOVA ACT MINIWOB RESULTS ===")
    by_task: dict[str, list] = {}
    for r in all_results:
        by_task.setdefault(r["task"], []).append(r)

    for task in tasks:
        task_key = f"miniwob.{task}"
        recs = by_task.get(task_key, [])
        n_ok = sum(1 for r in recs if r["reward"] > 0)
        rate = n_ok / len(recs) if recs else 0.0
        print(f"  {task:35s}  {rate*100:5.1f}%  ({n_ok}/{len(recs)})")

    total_ok = sum(1 for r in all_results if r["reward"] > 0)
    print(f"\nOverall: {total_ok}/{len(all_results)} ({100*total_ok/max(len(all_results),1):.1f}%)")

    # Save results
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Results saved to %s", args.output)


if __name__ == "__main__":
    _script_dir = str(Path(__file__).parent.resolve())
    if _script_dir not in sys.path:
        sys.path.insert(0, _script_dir)
    main()
