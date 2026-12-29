"""The reference solutions in solutions/ agree with src/. No model; a few seconds.

The tests import solutions/ by default. Set CHECK=exercises to import your
files from exercises/ instead:

    CHECK=exercises uv run pytest tests/test_solutions.py -v
"""

from __future__ import annotations

import importlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
CHECK = os.environ.get("CHECK", "solutions")
if CHECK not in ("solutions", "exercises"):
    raise ValueError("CHECK must be 'solutions' or 'exercises'")
sys.path.insert(0, str(ROOT / CHECK))

import common  # noqa: E402
import database  # noqa: E402
import sandbox  # noqa: E402
import task  # noqa: E402


def load(name: str):
    """Import e.g. solution_a_pack, or exercise_a_pack when CHECK=exercises."""
    prefix = "solution" if CHECK == "solutions" else "exercise"
    return importlib.import_module(f"{prefix}_{name}")


def test_pack_matches_task():
    sa = load("a_pack")
    for name in ("evolve", "shift"):
        for (sizes, cap), fn in [(inst, f) for inst in task.instances(name)[:2]
                                 for f in (task.first_fit, task.best_fit)]:
            assert sa.l1_bound(sizes, cap) == task.l1_bound(sizes, cap)
            assert sa.pack(sizes, cap, fn) == len(task.pack(sizes, cap, fn))


def test_pack_excess_of_best_fit():
    sa = load("a_pack")
    bins = [sa.pack(s, c, task.best_fit) for s, c in task.instances("evolve")]
    mean = np.mean([sa.excess(s, c, b) for (s, c), b in zip(task.instances("evolve"), bins)])
    assert mean == pytest.approx(task.excess(task.bins_used(task.best_fit, "evolve"), "evolve"))


@pytest.mark.parametrize("temperature", [0.25, 2.5, math.inf])
def test_sample_matches_database(temperature):
    sb = load("b_sample")
    db = database.Database(1, temperature, 10)
    excess = [4.781, 5.34, 4.159, 6.0]
    for i, x in enumerate(excess):
        db.add(database.Program(i, f"p{i}", x, (i,), 10), 0)
    _, probs = db.cluster_probs(0)
    assert np.allclose(probs, sb.cluster_probs(excess, temperature))


def test_sample_prediction():
    sb = load("b_sample")
    p = sb.cluster_probs([4.781, 5.340], 0.25)
    assert p[0] == pytest.approx(1 / (1 + math.exp(-(5.340 - 4.781) / 0.25)))


def test_dedupe_matches_sandbox():
    sc = load("c_dedupe")
    a = 'def priority(item, bins):\n    """Doc."""\n    # note\n    return -(bins - item)\n'
    b = "def priority(item, bins):\n    return -(bins-item)\n"
    assert sc.normalize(a) == sandbox.normalize(a) == sc.normalize(b)


def test_dedupe_counts_a_run():
    sc = load("c_dedupe")
    rows = common.read_jsonl(common.RUNS / "evolve_s0.jsonl")
    codes = [task.FIRST_FIT, task.BEST_FIT] + [r["code"] for r in rows if r["hash"]]
    assert sc.count_repeats(codes) == sum(r["status"] == "duplicate" for r in rows)
