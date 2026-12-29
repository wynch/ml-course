"""The three reference solutions against the module's own code. CPU only, a few seconds.

The tests import solutions/ by default. Set CHECK=exercises to import your
files from exercises/ instead:

    CHECK=exercises uv run pytest tests/test_solutions.py -v
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "src"))
CHECK = os.environ.get("CHECK", "solutions")
if CHECK not in ("solutions", "exercises"):
    raise ValueError("CHECK must be 'solutions' or 'exercises'")
sys.path.insert(0, str(ROOT / CHECK))

import scores  # noqa: E402


def load(name: str):
    """Import e.g. solution_a_truth, or exercise_a_truth when CHECK=exercises."""
    prefix = "solution" if CHECK == "solutions" else "exercise"
    return importlib.import_module(f"{prefix}_{name}")


def test_a_best_cosines_and_matching():
    sa = load("a_truth")
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(16, 40)), rng.normal(size=(16, 40))
    assert np.allclose(sa.best_cosines(a, b), scores.best_cosines(a, b))
    assert np.allclose(sa.seed_match(a, b), scores.seed_match(a, b))
    perm = rng.permutation(40)
    assert np.allclose(sa.seed_match(a, a[:, perm] * 3.0), 1.0)          # scale and order do not matter


def test_a_on_the_model():
    from common import ARTIFACTS
    from model import load as load_model

    sa = load("a_truth")

    W = load_model(ARTIFACTS / "sparse.pt").blocks[1].mlp.W_out.weight.detach().numpy()
    rng = np.random.default_rng(1)
    assert sa.best_cosines(W, W[:, rng.permutation(W.shape[1])]).min() > 0.999


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_b_rules_match(seed):
    sb = load("b_detection")
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 30, size=6000)
    a = np.where(np.isin(t, [3, 4]) & (rng.random(6000) < 0.7), rng.random(6000), 0.0)
    s1, e1 = sb.detection(a, t)
    s2, e2 = scores.detection(a, t)
    assert s1 == pytest.approx(s2) and set(e1) == set(e2)
    assert sb.token_r2(a, t, 30) == pytest.approx(scores.token_r2(a, t, 30))


def test_b_on_true_neurons():
    import data
    from analyse_dicts import to_csc, true_codes
    from dicts import get_model

    sb = load("b_detection")

    _, va = data.tokens()
    m = get_model("trained", "cpu")
    ids = va[: 2**18]
    T = to_csc(*true_codes(m, va, "cpu"), m.c.n_mlp)
    first = ids[: len(ids) // 2]
    checked = 0
    for i in range(0, 2048, 37):
        a = T[:, i].toarray().ravel()
        # Two right answers can differ when fewer than 50 tokens fire, or on a tie for the last place.
        top = np.sort(np.argsort(-a[: len(first)], kind="stable")[:50])
        counts = np.sort(np.unique(first[top], return_counts=True)[1])[::-1]
        if (a[: len(first)] > 0).sum() < 50 or (len(counts) > 3 and counts[2] == counts[3]):
            continue
        s1, _ = sb.detection(a, ids)
        s2, _ = scores.detection(a, ids)
        assert (s1 is None) == (s2 is None)
        if s1 is not None:
            assert s1 == pytest.approx(s2)
            assert sb.token_r2(a, ids, 4096) == pytest.approx(scores.token_r2(a, ids, 4096))
            checked += 1
    assert checked >= 20


@pytest.mark.parametrize("which", ["trained", "random"])
def test_c_attribution_and_ablation(which):
    import attribution
    import data
    from dicts import get_model

    sc = load("c_attribution")

    _, va = data.tokens()
    sep = data.Vocab().encode("<|endoftext|>")[0]
    x = torch.from_numpy(attribution.prompts(va, sep)[0])[None]
    m = get_model(which, "cpu")
    with torch.no_grad():
        target = int(m(x)[0, -1].argmax())
    att, logit = sc.attribute(m, x, target)
    _, _, ref, ref_logit = attribution.attribute(m, x, target)
    assert np.allclose(att, ref, atol=1e-5) and logit == pytest.approx(ref_logit, abs=1e-4)
    l, p, n = np.unravel_index(np.argmax(np.abs(att)), att.shape)
    drop = sc.ablate(m, x, target, int(l), int(p), int(n))
    ref_drop = logit - attribution.run_masked(m, x, [[(int(l), int(p), int(n))]], target)[0]
    assert drop == pytest.approx(float(ref_drop), abs=1e-4)
