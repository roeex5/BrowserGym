# agents/osworld_compat/tests/test_tasks.py
import json
import os
import tempfile
import pytest

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tasks import make_split, save_split, load_split, ALL_TASK_IDS


def test_split_sizes():
    train, eval_ = make_split(seed=42, eval_fraction=0.2)
    assert len(train) + len(eval_) == len(ALL_TASK_IDS)
    # 20% eval ± 1 (rounding)
    assert abs(len(eval_) - round(0.2 * len(ALL_TASK_IDS))) <= 1


def test_split_no_overlap():
    train, eval_ = make_split(seed=42)
    assert len(set(train) & set(eval_)) == 0


def test_split_covers_all():
    train, eval_ = make_split(seed=42)
    assert sorted(train + eval_) == sorted(ALL_TASK_IDS)


def test_split_reproducible():
    a_train, a_eval = make_split(seed=42)
    b_train, b_eval = make_split(seed=42)
    assert a_train == b_train
    assert a_eval == b_eval


def test_split_different_seeds():
    _, eval_42 = make_split(seed=42)
    _, eval_7 = make_split(seed=7)
    assert eval_42 != eval_7


def test_save_load_roundtrip(tmp_path):
    train, eval_ = make_split(seed=42)
    path = str(tmp_path / "split.json")
    save_split(train, eval_, path)
    loaded_train, loaded_eval = load_split(path)
    assert loaded_train == train
    assert loaded_eval == eval_
