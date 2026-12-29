"""Exercise (a): one rule of the kernel, and one broken proof.

Part 1. Below is a checker for the three rules of "or". ``kernel.check``
handles every other rule; write the three missing branches.

Part 2. BROKEN is meant to prove GOAL: from A or B, and a proof that A
fails, B follows. The kernel refuses it. Predict first: which step is the
bad one? Then write FIXED.

Check your work, from python/ (the test imports this file):

    CHECK=exercises uv run pytest tests/test_solutions.py -k kernel -v
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

import kernel  # noqa: E402
from kernel import A, B, Absurd, App, Case, Imp, Inl, Inr, Lam, Not, Or, ProofError, Var  # noqa: E402,F401


def check(context: dict, term):
    """Like kernel.check, with the rules for "or" written here."""
    if isinstance(term, Inl):
        # TODO(you): term.proof proves some A; the term proves A or term.right.
        raise NotImplementedError("exercise_a_kernel.py: the rule for Inl is not written yet")
    if isinstance(term, Inr):
        # TODO(you): the mirror image.
        raise NotImplementedError("exercise_a_kernel.py: the rule for Inr is not written yet")
    if isinstance(term, Case):
        # TODO(you): term.scrutinee must prove an "or". Check term.left with the left
        # side added to the context under term.left_name, term.right likewise, and
        # raise ProofError unless both prove the same proposition. Return it.
        raise NotImplementedError("exercise_a_kernel.py: the rule for Case is not written yet")
    if isinstance(term, Lam):                       # the other rules, as in the kernel,
        return Imp(term.prop, check({**context, term.name: term.prop}, term.body))
    if isinstance(term, App):                       # but calling this check on their parts
        fn, arg = check(context, term.fn), check(context, term.arg)
        if not isinstance(fn, Imp) or fn.left != arg:
            raise ProofError("bad application")
        return fn.right
    if isinstance(term, Absurd):
        if check(context, term.proof) != kernel.Bot():
            raise ProofError("not a proof of false")
        return term.prop
    return kernel.check(context, term)


GOAL = Imp(Or(A, B), Imp(Not(A), B))

BROKEN = Lam("h", Or(A, B), Lam("na", Not(A),
             Case(Var("h"),
                  "a", App(Var("na"), Var("a")),
                  "b", Var("b"))))

# TODO(you): the same proof with the bad step put right.
FIXED = None
