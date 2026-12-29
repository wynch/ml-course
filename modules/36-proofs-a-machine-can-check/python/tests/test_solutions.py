"""Check the three exercises.

By default the tests check the reference solutions, so they pass on a fresh
checkout. Set CHECK=exercises to check your files in exercises/ instead:

    CHECK=exercises uv run pytest tests/test_solutions.py -v
"""

from __future__ import annotations

import importlib
import os
import re
import sys

import pytest

import common
import kernel
import lean_check
import statements
import swarm
from kernel import A, B, Case, Imp, Inl, Inr, Lam, Not, Or, Var

CHECK = os.environ.get("CHECK", "solutions")
if CHECK not in ("solutions", "exercises"):
    raise ValueError("CHECK must be 'solutions' or 'exercises'")
sys.path.insert(0, str(common.MODULE / CHECK))

ours_only = pytest.mark.skipif(CHECK == "exercises", reason="checks the module, not your files")
needs_lean = pytest.mark.skipif(not lean_check.AVAILABLE, reason=lean_check.WHY_NOT)


def load(name):
    """Import e.g. solution_a_kernel, or exercise_a_kernel when CHECK=exercises."""
    prefix = "solution" if CHECK == "solutions" else "exercise"
    return importlib.import_module(f"{prefix}_{name}")


# ---- (a) the kernel -------------------------------------------------------------------------

def test_kernel_rules_agree_with_the_kernel():
    check = load("a_kernel").check
    for _, (goal, proof) in kernel.EXAMPLES.items():
        assert check({}, proof) == goal
    left = Lam("a", A, Inl(Var("a"), B))
    right = Lam("b", B, Inr(A, Var("b")))
    swap = Lam("h", Or(A, B), Case(Var("h"), "a", Inr(B, Var("a")), "b", Inl(Var("b"), A)))
    for term in (left, right, swap):
        assert check({}, term) == kernel.check({}, term)


def test_kernel_broken_proof_is_refused_by_both():
    mod = load("a_kernel")
    with pytest.raises(kernel.ProofError, match="different things"):
        kernel.check({}, mod.BROKEN)
    with pytest.raises(kernel.ProofError):
        mod.check({}, mod.BROKEN)
    with pytest.raises(kernel.ProofError):       # a case split on something that is no "or"
        mod.check({}, Lam("h", A, Case(Var("h"), "a", Var("a"), "b", Var("b"))))


def test_kernel_fixed_proof_proves_the_goal():
    mod = load("a_kernel")
    assert mod.FIXED is not None, "exercise_a_kernel.py: FIXED is not written yet"
    assert mod.GOAL == Imp(Or(A, B), Imp(Not(A), B))
    assert kernel.check({}, mod.FIXED) == mod.GOAL


# ---- (b) the Lean proofs --------------------------------------------------------------------

LEAN_FILE = common.MODULE / CHECK / ("solution_b_proofs.lean" if CHECK == "solutions" else "exercise_b_proofs.lean")
HEADERS = [
    "theorem b1 (p q : Prop) (hp : p) : q → p := by",
    "theorem b2 (p q r : Prop) : p ∧ (q ∧ r) → (r ∧ p) := by",
    "theorem b3 (p q r : Prop) (hpr : p → r) (hqr : q → r) : p ∨ q → r := by",
    "theorem b4 : ∃ n : Nat, n * n = 49 := by",
    "theorem b5 (n : Nat) : 2 * sumTo n = n * (n + 1) := by",
]
SUM_TO = "def sumTo : Nat → Nat\n  | 0 => 0\n  | n + 1 => sumTo n + (n + 1)\n"


@needs_lean
def test_lean_proofs_hold():
    """The five statements as set, each proved: no `sorry`, no error, and no axiom that hides a hole."""
    text = LEAN_FILE.read_text()
    for asked in [*HEADERS, SUM_TO]:
        assert asked in text, f"{LEAN_FILE.name}: this statement was changed: {asked}"
    report = lean_check.compile_source(text + "".join(f"\n#print axioms b{i}" for i in range(1, 6)))
    holes = [m["pos"]["line"] for m in report["messages"] if m.get("kind") == "hasSorry"]
    assert not holes, f"{LEAN_FILE.name}: still a `sorry` in the theorems at lines {holes}"
    errors = [f"line {m['pos']['line']}: {m['data']}" for m in report["messages"] if m["severity"] == "error"]
    assert not errors, f"{LEAN_FILE.name}: " + "\n".join(errors)
    assert report["exit"] == 0 and report["killed"] is None
    answers = [m["data"] for m in report["messages"] if m["severity"] == "information"]
    assert sum("axioms" in a for a in answers) >= 5 and not any("sorryAx" in a for a in answers)


@ours_only
@needs_lean
def test_grind_closes_three_of_the_five():
    got = [lean_check.check({"before": "", "header": h, "after": "", "name": f"b{i + 1}"}, "grind")["status"]
           for i, h in enumerate(HEADERS[:4])]
    assert got == ["proved", "proved", "proved", "error"]


@ours_only
def test_no_exercise_statement_is_a_test_statement():
    text = (common.MODULE / "exercises" / "exercise_b_proofs.lean").read_text()
    asked = re.findall(r"^theorem b\d.*:= by$", text, re.M)
    assert asked == HEADERS
    for s in statements.everything():
        assert not any(s["statement"] in header for header in asked), s["id"]


# ---- (c) the front and the claim board ------------------------------------------------------

def deps():
    return {l["name"]: l["deps"] for l in statements.set_n()}


def test_front_matches_the_swarm():
    ready_front = load("c_front").ready_front
    names = {l["id"]: l["name"] for l in statements.set_n()}
    ids = {name: sid for sid, name in names.items()}
    for proved in (set(), {"zero_add", "succ_add"}, {l["name"] for l in statements.set_n()[:12]}):
        want = [names[sid] for sid in swarm.ready_front({ids[n] for n in proved})]
        assert ready_front(deps(), proved) == want
    assert len(ready_front(deps(), set())) == 8
    assert "add_comm" in ready_front(deps(), {"zero_add", "succ_add"})
    assert "add_comm" not in ready_front(deps(), {"zero_add"})


def test_front_claim_board():
    claim = load("c_front").claim
    ready = ["b", "a", "c"]
    assert claim(ready, {"a": 2}, 2) == ["b", "c"]
    assert claim(ready, {}, 5) == ["a", "b", "c", "a", "b"]
    assert claim(ready, {"a": 1}, 4) == swarm.claim(ready, {"a": 1}, 4)


def test_front_width_profile():
    profile = load("c_front").width_profile(deps())
    assert profile == [8, 4, 6, 2, 2, 3, 2, 1, 1] and sum(profile) == 29
