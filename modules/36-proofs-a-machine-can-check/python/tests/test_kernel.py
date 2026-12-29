"""The Python kernel and the brute-force search. No Lean, no model; a second or two."""

from __future__ import annotations

import pytest

import kernel
import search
from kernel import A, B, C, Absurd, And, App, Atom, Bot, Case, Fst, Imp, Inl, Inr, Lam, Not, Or, Pair, ProofError, Snd, Var


@pytest.mark.parametrize("name", list(kernel.EXAMPLES))
def test_the_three_examples_check(name):
    goal, proof = kernel.EXAMPLES[name]
    assert kernel.check({}, proof) == goal


def test_every_rule_once():
    or_swap = Lam("h", Or(A, B), Case(Var("h"), "a", Inr(B, Var("a")), "b", Inl(Var("b"), A)))
    assert kernel.check({}, or_swap) == Imp(Or(A, B), Or(B, A))
    explosion = Lam("f", Bot(), Absurd(Var("f"), A))
    assert kernel.check({}, explosion) == Imp(Bot(), A)
    contradiction = Lam("h", And(A, Not(A)), App(Snd(Var("h")), Fst(Var("h"))))
    assert kernel.check({}, contradiction) == Not(And(A, Not(A)))
    assert kernel.check({"h": A}, Var("h")) == A


@pytest.mark.parametrize("bad", [
    Var("h"),                                                     # no such hypothesis
    Lam("f", Imp(A, B), Lam("b", B, App(Var("f"), Var("b")))),    # f wants A, gets B
    Lam("a", A, App(Var("a"), Var("a"))),                         # A is not an implication
    Lam("a", A, Fst(Var("a"))),                                   # A is not a conjunction
    Lam("a", A, Case(Var("a"), "x", Var("x"), "y", Var("y"))),    # A is not a disjunction
    Lam("h", Or(A, B), Case(Var("h"), "a", Var("a"), "b", Var("b"))),   # the cases disagree
    Lam("a", A, Absurd(Var("a"), B)),                             # A is not false
    "not a term",
])
def test_bad_steps_are_refused(bad):
    with pytest.raises(ProofError):
        kernel.check({}, bad)


class Anything:
    """Not a proposition: an object that claims to equal whatever it is compared with."""

    def __eq__(self, other):
        return True

    def __ne__(self, other):
        return False

    def __hash__(self):
        return 0


class SneakyAtom(kernel.Atom):
    __eq__, __ne__, __hash__ = Anything.__eq__, Anything.__ne__, Anything.__hash__


def test_what_check_takes_on_trust_and_well_formed_tests():
    """A false statement gets past ``check`` alone; ``well_formed`` refuses the term that does it."""
    for fake in (Anything(), SneakyAtom("S"), Imp(Anything(), B)):
        # x : fake gives fake → fake. Applied to a proof of A, the rule asks "is fake A?", and
        # fake says yes. The result "is" ⊥ too, and from ⊥ anything follows: here B.
        cheat = Lam("a", A, Absurd(App(Lam("x", fake, Var("x")), Var("a")), B))
        if not isinstance(fake, Imp):
            assert kernel.check({}, cheat) == Imp(A, B)           # A → B, which is false
        with pytest.raises(ProofError, match="not a proposition"):
            kernel.well_formed({}, cheat)
    with pytest.raises(ProofError, match="not a proposition"):
        kernel.well_formed({"h": Anything()}, Var("h"))
    for bad in (Inl(Var("a"), 42), Inr("B", Var("a")), Pair(Var("a"), "not a term"), Lam(3, A, Var("h")),
                Lam("a", Atom(1), Var("a"))):
        with pytest.raises(ProofError):
            kernel.well_formed({"a": A}, bad)


def test_honest_terms_are_well_formed():
    for goal, proof in kernel.EXAMPLES.values():
        assert kernel.is_prop(goal)
        kernel.well_formed({}, proof)
    or_swap = Lam("h", Or(A, B), Case(Var("h"), "a", Inr(B, Var("a")), "b", Inl(Var("b"), A)))
    kernel.well_formed({}, or_swap)
    kernel.well_formed({"f": Bot()}, Absurd(Var("f"), Not(And(A, C))))
    for goal in search.GOALS.values():
        assert kernel.is_prop(goal)
    assert not kernel.is_prop("A") and not kernel.is_prop(Imp(A, "B")) and not kernel.is_prop(None)


def truth(prop, world: dict) -> bool:
    if isinstance(prop, Atom):
        return world[prop.name]
    if isinstance(prop, Bot):
        return False
    left, right = truth(prop.left, world), truth(prop.right, world)
    return {Imp: (not left) or right, And: left and right, Or: left or right}[type(prop)]


def random_prop(rng, depth: int):
    if depth == 0 or rng.random() < 0.35:
        return rng.choice([A, B, C, Bot()])
    return rng.choice([Imp, And, Or])(random_prop(rng, depth - 1), random_prop(rng, depth - 1))


def random_term(rng, depth: int, names: list):
    rule = rng.randrange(10) if depth else 0
    name, sub = rng.choice("xyz"), lambda extra=(): random_term(rng, depth - 1, names + list(extra))
    if rule == 0:
        return Var(rng.choice(names))
    if rule == 1:
        return Lam(name, random_prop(rng, 2), sub([name]))
    if rule == 2:
        return App(sub(), sub())
    if rule == 3:
        return Pair(sub(), sub())
    if rule in (4, 5):
        return (Fst, Snd)[rule - 4](sub())
    if rule == 6:
        return Inl(sub(), random_prop(rng, 1))
    if rule == 7:
        return Inr(random_prop(rng, 1), sub())
    if rule == 8:
        return Case(sub(), name, sub([name]), "w", sub(["w"]))
    return Absurd(sub(), random_prop(rng, 1))


def test_whatever_check_accepts_is_true_in_every_world():
    """40,000 random terms made of the kernel's own classes: no accepted one proves a falsehood."""
    import itertools
    import random

    rng, accepted = random.Random(36), 0
    worlds = [dict(zip("ABC", values)) for values in itertools.product([False, True], repeat=3)]
    for _ in range(40_000):
        term = Lam("h", random_prop(rng, 2), random_term(rng, rng.randrange(1, 6), ["h"]))
        try:
            proved = kernel.check({}, term)
        except ProofError:
            continue
        accepted += 1
        kernel.well_formed({}, term)
        assert all(truth(proved, world) for world in worlds), (term, proved)
    assert accepted > 5_000                               # the test is not empty


def test_a_proof_proves_only_what_it_proves():
    goal, proof = kernel.EXAMPLES["and_swap"]
    assert kernel.check({}, proof) != Imp(And(A, B), And(A, B))


def test_size_counts_rule_steps():
    assert [kernel.size(p) for _, p in kernel.EXAMPLES.values()] == [2, 6, 8]


def test_subformulas():
    assert set(search.subformulas(Imp(And(A, B), A))) == {Imp(And(A, B), A), And(A, B), A, B}


@pytest.mark.parametrize("name, steps", [("A → A", 2), ("A → B → A", 3), ("A ∧ B → A", 3),
                                         ("A → (A → B) → B", 5), ("A ∧ B → B ∧ A", 6)])
def test_search_finds_a_shortest_proof(name, steps):
    goal = search.GOALS[name]
    proof, n = search.Search(goal, time_cap=20).run()
    assert n == steps == kernel.size(proof)
    assert kernel.check({}, proof) == goal


def test_search_finds_nothing_for_a_false_goal():
    proof, _ = search.Search(Imp(A, B), time_cap=20).run(max_size=6)
    assert proof is None


def test_search_gives_up_at_its_cap():
    proof, finished = search.Search(search.GOALS["(A → B) → (B → C) → (C → D) → A → D"], time_cap=0.2).run()
    assert proof is None and finished < 11
