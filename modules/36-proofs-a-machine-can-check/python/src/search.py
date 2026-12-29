"""Find a proof by brute force, and time it against checking one.

The search knows no logic. It lists every proof term of 1 step, then 2, then
3, and so on, and hands each one to ``kernel.check``. It stops at the first
term the kernel accepts as a proof of the goal, which is therefore a
shortest proof. Checking walks one tree once; searching walks all of them.

Two limits keep the lists finite. A term may assume only a formula that
stands to the left of an arrow somewhere in the goal, and may name as the
other side of an "or" only a formula that stands beside an "or" in the goal.
Rules for connectives the goal does not use are left out.

    uv run python src/search.py        # writes results/kernel.json
"""

from __future__ import annotations

import time

import common
import kernel
from kernel import A, B, C, And, App, Atom, Case, Fst, Imp, Inl, Inr, Lam, Or, Pair, Snd, Var

D = Atom("D")

TIME_CAP_S = 60.0       # give up on one goal after this long
CHECK_REPEATS = 20_000  # a check takes microseconds: time many, take the mean

GOALS = {
    "A → A": Imp(A, A),
    "A → B → A": Imp(A, Imp(B, A)),
    "A ∧ B → A": Imp(And(A, B), A),
    "A → (A → B) → B": Imp(A, Imp(Imp(A, B), B)),
    "A ∧ B → B ∧ A": Imp(And(A, B), And(B, A)),
    "A ∨ B → B ∨ A": Imp(Or(A, B), Or(B, A)),
    "(A → B) → (B → C) → A → C": Imp(Imp(A, B), Imp(Imp(B, C), Imp(A, C))),
    "(A → B → C) → A ∧ B → C": Imp(Imp(A, Imp(B, C)), Imp(And(A, B), C)),
    "(A → B) → (B → C) → (C → D) → A → D":
        Imp(Imp(A, B), Imp(Imp(B, C), Imp(Imp(C, D), Imp(A, D)))),
}


def subformulas(prop) -> list:
    """Every formula that occurs in ``prop``, itself included, each once."""
    out = [prop]
    for part in vars(prop).values():
        if not isinstance(part, str):
            out += [p for p in subformulas(part) if p not in out]
    return list(dict.fromkeys(out))


class GaveUp(Exception):
    pass


class Search:
    """All well-formed proof terms by size; every candidate goes through the kernel."""

    def __init__(self, goal, time_cap: float = TIME_CAP_S):
        self.goal = goal
        self.pool = subformulas(goal)
        self.assumable = list(dict.fromkeys(p.left for p in self.pool if isinstance(p, Imp)))
        self.or_lefts = list(dict.fromkeys(p.left for p in self.pool if isinstance(p, Or)))
        self.or_rights = list(dict.fromkeys(p.right for p in self.pool if isinstance(p, Or)))
        kinds = {type(p) for p in self.pool}
        self.use_and, self.use_or = And in kinds, Or in kinds
        self.tried = 0
        self.deadline = time.perf_counter() + time_cap
        self.memo: dict = {}

    def judge(self, context: tuple, term):
        """Ask the kernel. Returns the proposition proved, or None for a bad term."""
        self.tried += 1
        if self.tried % 4096 == 0 and time.perf_counter() > self.deadline:
            raise GaveUp
        try:
            return kernel.check({f"x{i}": p for i, p in enumerate(context)}, term)
        except kernel.ProofError:
            return None

    def terms(self, context: tuple, n: int) -> list:
        """Every (term, proposition) of exactly n steps that the kernel accepts under context."""
        key = (context, n)
        if key in self.memo:
            return self.memo[key]
        out = []

        def keep(term) -> None:
            prop = self.judge(context, term)
            if prop is not None:
                out.append((term, prop))

        if n == 1:
            for i in range(len(context)):
                keep(Var(f"x{i}"))
        else:
            name = f"x{len(context)}"
            for prop in self.assumable:                 # assume prop, prove the rest
                for body, _ in self.terms(context + (prop,), n - 1):
                    keep(Lam(name, prop, body))
            for i in range(1, n - 1):                   # two parts side by side
                for left, _ in self.terms(context, i):
                    for right, _ in self.terms(context, n - 1 - i):
                        keep(App(left, right))
                        if self.use_and:
                            keep(Pair(left, right))
            if self.use_and:
                for inner, _ in self.terms(context, n - 1):
                    keep(Fst(inner))
                    keep(Snd(inner))
            if self.use_or:
                for inner, _ in self.terms(context, n - 1):
                    for prop in self.or_rights:
                        keep(Inl(inner, prop))
                    for prop in self.or_lefts:
                        keep(Inr(prop, inner))
                for i in range(1, n - 2):               # a case split: three parts
                    for scrutinee, either in self.terms(context, i):
                        if not isinstance(either, Or):
                            continue
                        for j in range(1, n - 1 - i):
                            lefts = self.terms(context + (either.left,), j)
                            rights = self.terms(context + (either.right,), n - 1 - i - j)
                            for left, _ in lefts:
                                for right, _ in rights:
                                    keep(Case(scrutinee, name, left, name, right))
        self.memo[key] = out
        return out

    def run(self, max_size: int = 12):
        """(proof, its size) for a shortest proof of the goal, or (None, last size finished)."""
        try:
            for n in range(1, max_size + 1):
                for term, prop in self.terms((), n):
                    if prop == self.goal:
                        return term, n
        except GaveUp:
            return None, n - 1
        return None, max_size


def time_check(term, repeats: int = CHECK_REPEATS) -> float:
    t0 = time.perf_counter()
    for _ in range(repeats):
        kernel.check({}, term)
    return (time.perf_counter() - t0) / repeats


def measure(name: str, goal, time_cap: float = TIME_CAP_S) -> dict:
    search = Search(goal, time_cap)
    t0 = time.perf_counter()
    proof, n = search.run()
    seconds = time.perf_counter() - t0
    row = {"goal": name, "formulas_in_goal": len(search.pool), "found": proof is not None,
           "proof_steps": n if proof is not None else None, "candidates_tried": search.tried,
           "search_seconds": seconds}
    if proof is not None:
        assert kernel.check({}, proof) == goal
        row["check_seconds"] = time_check(proof)
        row["search_over_check"] = seconds / row["check_seconds"]
        row["proof"] = repr(proof)
    else:
        row["sizes_finished"] = n
    return row


def main() -> None:
    guard = common.Guard("search.py")
    rows = []
    for name, goal in GOALS.items():
        row = measure(name, goal)
        rows.append(row)
        if row["found"]:
            print(f"{name:28s} {row['proof_steps']:2d} steps  tried {row['candidates_tried']:>10,d}  "
                  f"search {row['search_seconds']:9.4f} s  check {row['check_seconds'] * 1e6:6.2f} µs")
        else:
            print(f"{name:28s} not found in {TIME_CAP_S:.0f} s: tried {row['candidates_tried']:,d}")
    common.write_results("kernel", {
        "what": "brute-force search for a shortest proof against one check of that proof",
        "time_cap_seconds": TIME_CAP_S, "check_repeats": CHECK_REPEATS,
        "goals": rows, "guard": guard.report()})


if __name__ == "__main__":
    main()
