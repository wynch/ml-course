"""A proof checker for propositional logic, small enough to read in one sitting.

A proposition is built from atoms with implication, and, or, and false.
A proof is a term: a tree in which every node is one rule step. ``check``
walks the tree once and returns the proposition the term proves, or raises
``ProofError`` at the first bad step. Nothing else in this module is trusted
to be right: a proof is whatever ``check`` accepts.

``check`` takes one thing on trust: that its input is made of this module's
classes, with a proposition wherever a rule names one. Hand it a made-up
object that claims to equal every proposition and it will "prove" A → B.
``well_formed`` tests exactly that, so a proof from a stranger goes through
both: ``well_formed(context, term)``, then ``check(context, term)``. Lean's
kernel leaves no such gap: its terms are one closed data type, and it checks
that what stands in a type's place is a type.

The terms are small programs, and the propositions are their types:

    a proof of A -> B   is a function from proofs of A to proofs of B
    a proof of A and B  is a pair
    a proof of A or B   is a tagged value, left or right
    false               has no proof, so from one anything follows

    uv run python src/kernel.py
"""

from __future__ import annotations

from dataclasses import dataclass


# ---- propositions ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Atom:
    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Imp:
    left: object
    right: object

    def __str__(self) -> str:
        return f"({self.left} → {self.right})"


@dataclass(frozen=True)
class And:
    left: object
    right: object

    def __str__(self) -> str:
        return f"({self.left} ∧ {self.right})"


@dataclass(frozen=True)
class Or:
    left: object
    right: object

    def __str__(self) -> str:
        return f"({self.left} ∨ {self.right})"


@dataclass(frozen=True)
class Bot:
    def __str__(self) -> str:
        return "⊥"


def Not(p):
    """Not p is short for p -> false."""
    return Imp(p, Bot())


# ---- proof terms: one class per rule --------------------------------------------------------

@dataclass(frozen=True)
class Var:          # use a hypothesis
    name: str


@dataclass(frozen=True)
class Lam:          # assume `prop` under the name `name`, prove the body: proves prop -> body
    name: str
    prop: object
    body: object


@dataclass(frozen=True)
class App:          # from A -> B and A, get B (modus ponens)
    fn: object
    arg: object


@dataclass(frozen=True)
class Pair:         # from A and B, get A and B
    left: object
    right: object


@dataclass(frozen=True)
class Fst:          # from A and B, get A
    pair: object


@dataclass(frozen=True)
class Snd:          # from A and B, get B
    pair: object


@dataclass(frozen=True)
class Inl:          # from A, get A or `right`
    proof: object
    right: object


@dataclass(frozen=True)
class Inr:          # from B, get `left` or B
    left: object
    proof: object


@dataclass(frozen=True)
class Case:         # from A or B, a proof of C under A, and a proof of C under B, get C
    scrutinee: object
    left_name: str
    left: object
    right_name: str
    right: object


@dataclass(frozen=True)
class Absurd:       # from false, get `prop`
    proof: object
    prop: object


class ProofError(Exception):
    pass


def check(context: dict, term) -> object:
    """The proposition that ``term`` proves under the hypotheses in ``context``."""
    if isinstance(term, Var):
        if term.name not in context:
            raise ProofError(f"no hypothesis named {term.name}")
        return context[term.name]
    if isinstance(term, Lam):
        return Imp(term.prop, check({**context, term.name: term.prop}, term.body))
    if isinstance(term, App):
        fn, arg = check(context, term.fn), check(context, term.arg)
        if not isinstance(fn, Imp):
            raise ProofError(f"{fn} is not an implication, so it cannot be applied")
        if fn.left != arg:
            raise ProofError(f"expected a proof of {fn.left}, got a proof of {arg}")
        return fn.right
    if isinstance(term, Pair):
        return And(check(context, term.left), check(context, term.right))
    if isinstance(term, (Fst, Snd)):
        pair = check(context, term.pair)
        if not isinstance(pair, And):
            raise ProofError(f"{pair} is not a conjunction")
        return pair.left if isinstance(term, Fst) else pair.right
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
    if isinstance(term, Absurd):
        false = check(context, term.proof)
        if false != Bot():
            raise ProofError(f"expected a proof of ⊥, got a proof of {false}")
        return term.prop
    raise ProofError(f"not a proof term: {term!r}")


def is_prop(p) -> bool:
    """Is ``p`` a proposition: an atom with a text name, ⊥, or →, ∧, ∨ of two propositions?"""
    if type(p) is Atom:
        return type(p.name) is str
    if type(p) is Bot:
        return True
    return type(p) in (Imp, And, Or) and is_prop(p.left) and is_prop(p.right)


def well_formed(context: dict, term) -> None:
    """Raise unless every part of ``term`` is a proof term and every proposition in it is one.

    This is what ``check`` takes on trust. The rules compare propositions with
    ``==``, and an object from outside this module can answer that as it likes.
    """
    for name, prop in context.items():
        if not is_prop(prop):
            raise ProofError(f"the hypothesis {name} is not a proposition: {prop!r}")
    if type(term) not in (Var, Lam, App, Pair, Fst, Snd, Inl, Inr, Case, Absurd):
        raise ProofError(f"not a proof term: {term!r}")
    for field, value in vars(term).items():
        if field in ("name", "left_name", "right_name"):
            if type(value) is not str:
                raise ProofError(f"not a name: {value!r}")
        elif (type(term), field) in ((Lam, "prop"), (Inl, "right"), (Inr, "left"), (Absurd, "prop")):
            if not is_prop(value):
                raise ProofError(f"not a proposition: {value!r}")
        else:
            well_formed({}, value)


def size(term) -> int:
    """How many rule steps a proof term holds."""
    if isinstance(term, Var):
        return 1
    parts = [v for v in vars(term).values() if isinstance(v, (Var, Lam, App, Pair, Fst, Snd, Inl, Inr, Case, Absurd))]
    return 1 + sum(size(p) for p in parts)


A, B, C = Atom("A"), Atom("B"), Atom("C")

# Three proofs, three programs. Section 2 of the README does them again in Lean.
EXAMPLES = {
    # the identity function
    "identity": (Imp(A, A), Lam("h", A, Var("h"))),
    # swap the two halves of a pair
    "and_swap": (Imp(And(A, B), And(B, A)),
                 Lam("h", And(A, B), Pair(Snd(Var("h")), Fst(Var("h"))))),
    # compose two functions
    "chain": (Imp(Imp(A, B), Imp(Imp(B, C), Imp(A, C))),
              Lam("f", Imp(A, B), Lam("g", Imp(B, C), Lam("a", A, App(Var("g"), App(Var("f"), Var("a"))))))),
}


if __name__ == "__main__":
    for name, (goal, proof) in EXAMPLES.items():
        proved = check({}, proof)
        assert proved == goal
        print(f"{name}: {proved}   ({size(proof)} steps)")
    try:        # a wrong step: f wants a proof of A and is handed a proof of B
        check({}, Lam("f", Imp(A, B), Lam("b", B, App(Var("f"), Var("b")))))
    except ProofError as error:
        print("bad proof refused:", error)
