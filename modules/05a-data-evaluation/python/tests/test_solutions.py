"""Check exercises A, B and C.

By default the tests check the reference solutions, so they pass on a fresh
checkout. Set CHECK=exercises to check your files in exercises/ instead:

    CHECK=exercises uv run pytest tests/test_solutions.py -v
"""

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest

CHECK = os.environ.get("CHECK", "solutions")
if CHECK not in ("solutions", "exercises"):
    raise ValueError("CHECK must be 'solutions' or 'exercises'")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / CHECK))


def load(name: str):
    """Import e.g. solution_a_threshold, or ex_a_threshold when CHECK=exercises."""
    prefix = "solution" if CHECK == "solutions" else "ex"
    return importlib.import_module(f"{prefix}_{name}")


def test_threshold():
    best_f1_threshold = load("a_threshold").best_f1_threshold
    y = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    p = np.array([0.1, 0.45, 0.48, 0.61, 0.9, 0.3, 0.72, 0.55])
    assert best_f1_threshold(y, p, [0.3, 0.5, 0.7]) == 0.5
    # 0.56 and 0.6 pick the same examples: a tie, so the smaller one
    assert best_f1_threshold(y, p, [0.6, 0.56, 0.3]) == 0.56
    # one positive in five: 0.7 finds nothing and has the best accuracy, 0.3 has the best F1
    y, p = np.array([1, 0, 0, 0, 0]), np.array([0.4, 0.6, 0.5, 0.1, 0.1])
    assert best_f1_threshold(y, p, [0.3, 0.7]) == 0.3


def test_leakage():
    overlapping_ids = load("b_leakage").overlapping_ids
    assert overlapping_ids(["b", "a", "b"], ["c", "b"]) == ["b"]


def test_calibration():
    ece = load("c_calibration").ece
    y = np.array([0, 0, 1, 1])
    assert ece(y, np.array([0.0, 0.0, 1.0, 1.0]), 5) == 0


def test_calibration_names_hold_on_ten_examples():
    ece = load("c_calibration").ece
    y = np.array([0, 0, 0, 0, 1, 0, 1, 1, 1, 1])
    assert ece(y, np.array([0.2] * 5 + [0.8] * 5)) == pytest.approx(0.0)
    assert ece(y, np.array([0.02] * 5 + [0.98] * 5)) == pytest.approx(0.18)
