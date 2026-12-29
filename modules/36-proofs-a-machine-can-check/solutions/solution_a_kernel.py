"""Solution to exercise (a).

The bad step is in the left case. There ``na a`` proves false, not B, so
the two cases prove different things and ``Case`` refuses them. From false
anything follows: wrap it in ``Absurd(..., B)``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

import kernel  # noqa: E402
from kernel import A, B, Absurd, App, Case, Imp, Inl, Inr, Lam, Not, Or, ProofError, Var  # noqa: E402


def check(context: dict, term):
    """Like kernel.check, with the rules for "or" written here."""
    if isinstance(term, Inl):
        return Or(check(context, term.proof), term.right)
    if isinstance(term, Inr):
        return Or(term.left, check(context, term.proof))
    if isinstance(term, Case):
        either = check(context, term.scrutinee)
        if not isinstance(either, Or):
            raise ProofError(f"{either} is not a disjunction")
        left = check({**context, term.left_name: either.left}, term.left)
        right = check({**context, term.right_name: either.right}, term.right)
        if left != right:
            raise ProofError(f"the two cases prove different things: {left} and {right}")
        return left
    if isinstance(term, Lam):
        return Imp(term.prop, check({**context, term.name: term.prop}, term.body))
    if isinstance(term, App):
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

FIXED = Lam("h", Or(A, B), Lam("na", Not(A),
            Case(Var("h"),
                 "a", Absurd(App(Var("na"), Var("a")), B),
                 "b", Var("b"))))
