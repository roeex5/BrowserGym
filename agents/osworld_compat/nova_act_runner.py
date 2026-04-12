#!/usr/bin/env python3
"""Standalone Nova Act benchmark runner for webarena_verified.

Bypasses BrowserGym's step loop entirely. For each task:
  1. Launch a Nova Act session (Nova Act's own Playwright browser).
  2. Authenticate to the required webarena sites via async Playwright.
  3. Enable Playwright network tracing on Nova Act's page context.
  4. Call nova.act_get(goal) — Nova Act runs the task autonomously.
  5. Stop tracing, save trace.zip.
  6. Feed trace to WebArenaVerifiedEvaluatorAPI.evaluate_task() directly.
  7. Record reward.

Rate limits (free tier): 300 RPM / 5000 RPD. Automatic retry with backoff on 429.

Usage:
    NOVA_ACT_API_KEY=<key> \\
    WA_SHOPPING=http://localhost:7770 \\
    WA_SHOPPING_ADMIN=http://localhost:7780/admin \\
    WA_REDDIT=http://localhost:9999 \\
    WA_GITLAB=http://localhost:9090 \\
    WA_WIKIPEDIA=http://localhost:9999 \\
    WA_MAP=http://localhost:9999 \\
    WA_HOMEPAGE=http://localhost:9999 \\
    python nova_act_runner.py \\
        --sites shopping,shopping_admin \\
        --results_dir /mnt/data/roee/benchmark_results/browsergym/nova_act_bench \\
        --output    /mnt/data/roee/benchmark_results/browsergym/nova_act_bench/results.json
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.resources as _res
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [nova_bench] %(message)s",
)
logger = logging.getLogger("nova_bench")

# ── URL placeholder → env-var mapping ───────────────────────────────────────
_URL_PLACEHOLDERS = {
    "__SHOPPING__": "WA_SHOPPING",
    "__SHOPPING_ADMIN__": "WA_SHOPPING_ADMIN",
    "__REDDIT__": "WA_REDDIT",
    "__GITLAB__": "WA_GITLAB",
    "__WIKIPEDIA__": "WA_WIKIPEDIA",
    "__MAP__": "WA_MAP",
}

# Standard webarena credentials.
# Each entry: login_url_suffix, and a list of (css_selector, value) pairs for form fill.
# Using CSS selectors (not ARIA labels) for robustness across Magento/Reddit/GitLab forms.
_CREDENTIALS: dict[str, dict] = {
    "shopping": {
        "login_url_suffix": "/customer/account/login/",
        # Magento 2: #email / #pass are stable IDs on the login form
        "selectors": [("#email", "emma.lopez@gmail.com"), ("#pass", "Password.123")],
        "verify_selector": ".customer-name",  # visible only when logged in
    },
    "shopping_admin": {
        "login_url_suffix": "",  # base URL is already the admin panel
        "selectors": [("#username", "admin"), ("#login", "admin1234!")],
        "verify_selector": ".admin-user",
    },
    "reddit": {
        "login_url_suffix": "/login",
        "selectors": [("input[name='username']", "MarvelsGrantMan136"), ("input[name='password']", "temp_name")],
        "verify_selector": None,
    },
    "gitlab": {
        "login_url_suffix": "/users/sign_in",
        "selectors": [("#user_login", "byteblaze"), ("#user_password", "hello1234")],
        "verify_selector": None,
    },
}

# Keywords that signal rate-limit errors from Nova Act API
_RATE_LIMIT_KEYWORDS = ("ratelimit", "rate limit", "rate_limit", "429", "throttl", "too many")


def _substitute_urls(text: str) -> str:
    """Replace __SHOPPING__ etc. with actual service URLs from env vars."""
    for placeholder, env_var in _URL_PLACEHOLDERS.items():
        text = text.replace(placeholder, os.environ.get(env_var, ""))
    return text


def _build_evaluator():
    """Build WebArenaVerifiedEvaluatorAPI from env vars. Call once per runner process."""
    from webarena_verified.api import WebArenaVerifiedDataReader
    from webarena_verified.api import WebArenaVerifiedEvaluator as _EvalAPI
    from webarena_verified.types.config import (
        EnvironmentConfig,
        WebArenaSite,
        WebArenaVerifiedConfig,
    )

    test_data_file = _res.files("webarena_verified").joinpath(
        "assets/dataset/webarena-verified.json"
    )

    site_env_map = {
        WebArenaSite.SHOPPING: "WA_SHOPPING",
        WebArenaSite.SHOPPING_ADMIN: "WA_SHOPPING_ADMIN",
        WebArenaSite.REDDIT: "WA_REDDIT",
        WebArenaSite.GITLAB: "WA_GITLAB",
    }
    environments: dict = {
        site: EnvironmentConfig(urls=[os.environ[env_var]])
        for site, env_var in site_env_map.items()
        if env_var in os.environ and os.environ[env_var]
    }
    environments[WebArenaSite.HOMEPAGE] = EnvironmentConfig(
        urls=[os.environ.get("WA_HOMEPAGE", "http://localhost:9999")]
    )

    config = WebArenaVerifiedConfig(test_data_file=test_data_file, environments=environments)
    reader = WebArenaVerifiedDataReader(config)
    return _EvalAPI(config=config, reader=reader), config


async def _login_site(page, site: str) -> None:
    """Authenticate to a webarena site using Nova Act's async Playwright page."""
    cred = _CREDENTIALS.get(site)
    base_url = os.environ.get(f"WA_{site.upper()}", "")
    if not cred or not base_url:
        logger.debug("No credentials configured for site %s, skipping login", site)
        return

    login_url = base_url.rstrip("/") + cred["login_url_suffix"]
    try:
        await page.goto(login_url, wait_until="domcontentloaded", timeout=20_000)
        for selector, value in cred["selectors"]:
            locator = page.locator(selector).first
            await locator.wait_for(state="visible", timeout=10_000)
            await locator.fill(value)
        await page.keyboard.press("Enter")
        await page.wait_for_load_state("networkidle", timeout=20_000)
        # Verify login succeeded by checking URL (login page = failure)
        current_url = page.url
        if "login" in current_url.lower() or "sign_in" in current_url.lower():
            logger.warning("Login to %s may have failed — still on login page: %s", site, current_url)
        else:
            logger.info("Logged in to %s (now at %s)", site, current_url)
    except Exception as e:
        logger.warning("Login to %s failed (will attempt task anyway): %s", site, e)


def _build_agent_response(task_obj, nova_response: str | None) -> str:
    """Construct the schema-formatted agent response expected by webarena_verified.

    For navigate/mutate tasks: return {task_type, status: SUCCESS} — the evaluator
    checks network trace, not the text answer.
    For retrieve tasks: wrap Nova Act's plain-text response in retrieved_data.
    """
    if task_obj.is_navigate_task:
        return json.dumps({"task_type": "navigate", "status": "SUCCESS"})
    if task_obj.is_mutate_task:
        return json.dumps({"task_type": "mutate", "status": "SUCCESS"})
    # Retrieve task: extract answer from Nova Act's response
    answer = (nova_response or "").strip()
    # Strip common prefixes Nova Act might produce
    import re
    answer = re.sub(r"^\s*(?:the answer is|answer:|result:|retrieved:)\s*", "", answer, flags=re.I)
    return json.dumps({"task_type": "retrieve", "status": "SUCCESS", "retrieved_data": [answer]})


async def run_one(
    task_data: dict,
    nova_act_api_key: str,
    evaluator_api,
    eval_config,
) -> dict:
    """Run one webarena_verified task with Nova Act.

    Returns {task_name, task_id, reward, n_steps, duration_s, error}.
    """
    from nova_act.asyncio.nova_act import NovaAct
    from webarena_verified.types import WebArenaVerifiedTask as _WAVTask
    from webarena_verified.types.eval import TaskEvalContext
    from webarena_verified.types.tracing import NetworkTrace

    # Substitute URL placeholders (e.g. __SHOPPING__ → http://localhost:7770)
    task_str = _substitute_urls(json.dumps(task_data))
    task_dict = json.loads(task_str)

    task_name = (
        f"webarena_verified.{task_dict['intent_template_id']}"
        f".{task_dict['task_id']}.{task_dict['revision']}"
    )
    goal = task_dict["intent"]
    sites = task_dict.get("sites", [])
    start_urls = task_dict.get("start_urls", [])
    starting_page = start_urls[0] if start_urls else None

    task_obj = _WAVTask.model_validate(task_dict)

    # For retrieve tasks, hint Nova Act to provide a direct answer
    if task_obj.is_retrieve_task:
        goal = goal + "\n\nProvide your final answer as a concise, direct response."

    t0 = time.time()
    reward = 0.0
    n_steps = 0
    error = None

    for attempt in range(3):
        try:
            async with NovaAct(
                starting_page=starting_page,
                nova_act_api_key=nova_act_api_key,
                replayable=False,  # faster; trajectory file not needed for eval
                headless=True,
                ignore_https_errors=True,  # allows http://localhost webarena URLs
            ) as nova:
                page = nova.page

                # Authenticate to each required site
                for site in sites:
                    await _login_site(page, site)

                # Navigate back to the task starting URL (login may have redirected)
                if starting_page:
                    await page.goto(starting_page, wait_until="domcontentloaded", timeout=30_000)

                # Start Playwright tracing — captures network events for the evaluator
                await page.context.tracing.start(snapshots=True)

                # Run the task autonomously
                result = await nova.act_get(goal)
                nova_response = result.response
                n_steps = (
                    result.metadata.num_steps_executed
                    if result.metadata and result.metadata.num_steps_executed
                    else 0
                )

                # Build schema-formatted agent response for the evaluator
                agent_response_raw = _build_agent_response(task_obj, nova_response)

                # Stop tracing and evaluate
                with tempfile.TemporaryDirectory() as tmpdir:
                    trace_path = Path(tmpdir) / "trace.zip"
                    await page.context.tracing.stop(path=trace_path)

                    context = TaskEvalContext(
                        task=task_obj,
                        agent_response_raw=agent_response_raw,
                        network_trace=NetworkTrace.from_content(trace_path),
                        config=eval_config,
                    )
                    results = evaluator_api.evaluate_task(context=context)
                    if results.evaluators_results:
                        reward = sum(r.score for r in results.evaluators_results) / len(
                            results.evaluators_results
                        )
                    else:
                        reward = float(results.score or 0.0)

            error = None
            break

        except Exception as exc:
            # Check for ActAgentFailed — Nova Act ran but explicitly declared task uncompletable.
            # This is a graceful 0-reward outcome, not a bug; don't log as error.
            try:
                from nova_act.types.act_errors import ActAgentFailed as _ActAgentFailed
                if isinstance(exc, _ActAgentFailed):
                    n_steps = (
                        exc.metadata.num_steps_executed
                        if hasattr(exc, "metadata") and exc.metadata
                        else n_steps
                    )
                    logger.info(
                        "Task %s: Nova Act declared task uncompletable (reward=0): %s",
                        task_name, str(exc)[:120],
                    )
                    error = None
                    break
            except ImportError:
                pass

            exc_str = str(exc)
            is_rate_limit = any(kw in exc_str.lower() for kw in _RATE_LIMIT_KEYWORDS)
            if is_rate_limit and attempt < 2:
                wait_s = 60 * (attempt + 1)  # 60s, then 120s
                logger.warning(
                    "Rate-limited on attempt %d for %s, sleeping %ds: %s",
                    attempt + 1, task_name, wait_s, exc_str[:80],
                )
                await asyncio.sleep(wait_s)
                continue
            error = exc_str[:200]
            logger.error("Task %s failed (attempt %d): %s", task_name, attempt + 1, error)
            break

    return {
        "task_name": task_name,
        "task_id": task_dict["task_id"],
        "reward": reward,
        "n_steps": n_steps,
        "duration_s": round(time.time() - t0, 1),
        "error": error,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Nova Act benchmark runner for webarena_verified")
    p.add_argument(
        "--nova_act_api_key",
        default=os.environ.get("NOVA_ACT_API_KEY", ""),
        help="Nova Act API key (default: $NOVA_ACT_API_KEY)",
    )
    p.add_argument(
        "--results_dir",
        default="/mnt/data/roee/benchmark_results/browsergym/nova_act_bench",
    )
    p.add_argument(
        "--output",
        default="/mnt/data/roee/benchmark_results/browsergym/nova_act_bench/results.json",
    )
    p.add_argument(
        "--sites",
        default=None,
        help="Comma-separated site filter, e.g. 'shopping,shopping_admin'",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after N tasks (useful for smoke tests)",
    )
    args = p.parse_args()

    if not args.nova_act_api_key:
        print("ERROR: NOVA_ACT_API_KEY not set (use --nova_act_api_key or env var)", file=sys.stderr)
        sys.exit(1)

    Path(args.results_dir).mkdir(parents=True, exist_ok=True)
    output_path = Path(args.output)

    # Load dataset
    data_path = _res.files("webarena_verified") / "assets" / "dataset" / "webarena-verified.json"
    with data_path.open() as f:
        all_tasks = json.load(f)

    site_filter = set(args.sites.split(",")) if args.sites else None
    if site_filter:
        all_tasks = [t for t in all_tasks if set(t.get("sites", [])).issubset(site_filter)]
    if args.limit:
        all_tasks = all_tasks[: args.limit]

    # Resume from existing results
    existing: dict = {}
    if output_path.exists():
        with output_path.open() as f:
            existing = json.load(f)
        logger.info("Resuming: %d tasks already done", len(existing))

    done_names = set(existing.keys())
    pending = [
        t for t in all_tasks
        if (
            f"webarena_verified.{t['intent_template_id']}.{t['task_id']}.{t['revision']}"
            not in done_names
        )
    ]
    logger.info(
        "Total: %d | Done: %d | Pending: %d",
        len(all_tasks), len(existing), len(pending),
    )
    if site_filter:
        logger.info("Site filter: %s", site_filter)
    logger.info(
        "Estimated time at ~2 min/task: %.1f hours",
        len(pending) * 120 / 3600,
    )

    # Build evaluator once (reads dataset file once)
    evaluator_api, eval_config = _build_evaluator()

    results = dict(existing)

    async def run_all():
        for i, task in enumerate(pending):
            task_name = (
                f"webarena_verified.{task['intent_template_id']}"
                f".{task['task_id']}.{task['revision']}"
            )
            logger.info("[%d/%d] Starting %s", i + 1, len(pending), task_name)
            res = await run_one(task, args.nova_act_api_key, evaluator_api, eval_config)
            results[task_name] = res

            status = "✓" if res["reward"] > 0 else "✗"
            logger.info(
                "  %s reward=%.2f steps=%d time=%.0fs%s",
                status,
                res["reward"],
                res.get("n_steps", 0),
                res["duration_s"],
                f"  ERR={res['error'][:60]}" if res.get("error") else "",
            )

            total_done = len(existing) + i + 1
            n_success = sum(1 for r in results.values() if r.get("reward", 0) > 0)
            logger.info(
                "  Running total: %d/%d = %.1f%%",
                n_success,
                total_done,
                100 * n_success / max(total_done, 1),
            )

            # Persist after every task
            with output_path.open("w") as f:
                json.dump(results, f, indent=2)

    asyncio.run(run_all())

    total_done = len(results)
    n_success = sum(1 for r in results.values() if r.get("reward", 0) > 0)
    logger.info(
        "\n=== BENCHMARK COMPLETE ===\n"
        "Tasks: %d  |  Successes: %d  |  Rate: %.1f%%\n"
        "Results: %s",
        total_done,
        n_success,
        100 * n_success / max(total_done, 1),
        args.output,
    )


if __name__ == "__main__":
    _script_dir = str(Path(__file__).parent.resolve())
    if _script_dir not in sys.path:
        sys.path.insert(0, _script_dir)
    main()
