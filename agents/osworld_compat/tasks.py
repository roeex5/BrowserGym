# agents/osworld_compat/tasks.py
"""Train/eval split management for webarena_verified tasks."""
from __future__ import annotations

import json
import random


def _load_all_task_ids() -> list[str]:
    """Load all 812 webarena_verified task IDs from the installed dataset."""
    import importlib.resources as _res
    data_path = _res.files("webarena_verified") / "assets" / "dataset" / "webarena-verified.json"
    with data_path.open("r", encoding="utf-8") as f:
        tasks = json.load(f)
    return [
        f"webarena_verified.{t['intent_template_id']}.{t['task_id']}.{t['revision']}"
        for t in tasks
    ]


ALL_TASK_IDS: list[str] = _load_all_task_ids()


def make_split(
    seed: int = 42,
    eval_fraction: float = 0.2,
) -> tuple[list[str], list[str]]:
    """Return (train_task_ids, eval_task_ids) shuffled by seed.

    The split is deterministic: same seed always gives the same partition.
    eval_fraction is applied to the full 812-task pool.
    """
    rng = random.Random(seed)
    ids = list(ALL_TASK_IDS)
    rng.shuffle(ids)
    n_eval = round(len(ids) * eval_fraction)
    eval_ids = ids[:n_eval]
    train_ids = ids[n_eval:]
    return train_ids, eval_ids


def save_split(train_ids: list[str], eval_ids: list[str], path: str) -> None:
    """Persist split to JSON so the same partition is used across all runs."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"train": train_ids, "eval": eval_ids}, f, indent=2)


def load_split(path: str) -> tuple[list[str], list[str]]:
    """Load a previously saved split."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return data["train"], data["eval"]
