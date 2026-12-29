"""Check exercise (a), and that solution (c) runs.

By default the tests check the reference solutions, so they pass on a fresh
checkout. Set CHECK=exercises to check your files in exercises/ instead:

    CHECK=exercises uv run pytest tests/test_solutions.py -v

Exercises (b) and (c) show their own result, so no test imports your files for
them. The (c) solution actually spins up the HF Trainer on a downloaded dataset,
so it is marked slow and trains only a couple of steps here. Run everything with:
    uv run pytest
or skip the slow one with:
    uv run pytest -m "not slow"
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
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / CHECK))


def load(name: str):
    """Import e.g. solution_a_patchify, or exercise_a_patchify when CHECK=exercises."""
    prefix = "solution" if CHECK == "solutions" else "exercise"
    return importlib.import_module(f"{prefix}_{name}")


def test_patchify_matches_reference():
    patchify = load("a_patchify").patchify
    img = np.arange(48 * 32 * 3).reshape(48, 32, 3)
    seq = patchify(img, 16)
    assert seq.shape == (6, 768)
    assert np.array_equal(seq[0], img[:16, :16, :].reshape(-1))
    # row-major patch order: second patch is the next block to the right
    assert np.array_equal(seq[1], img[:16, 16:32, :].reshape(-1))


def test_patchify_agrees_with_src():
    import vit_anatomy

    patchify = load("a_patchify").patchify
    img = np.random.default_rng(0).integers(0, 255, (32, 48, 3))
    a = patchify(img, 16)
    b = vit_anatomy.patch_sequence(img, 16)
    assert np.array_equal(a, b)


@pytest.mark.skipif(CHECK == "exercises", reason="checks our solution (c), not your files")
@pytest.mark.slow
def test_solution_c_trains_a_few_steps():
    """Smoke-test the dataset swap: it must start and take a few train steps."""
    sol_c = pytest.importorskip("solution_c_swap_dataset")
    acc = sol_c.main(epochs=1, max_steps=3)
    assert 0.0 <= acc <= 1.0
