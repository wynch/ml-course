# Where the statements come from

Neither list is ours. Both were fetched with `git clone` on 2026-12-05 and
read as data; only statements were copied into this module.

| Set | Source | Commit | Licence | What we took |
|---|---|---|---|---|
| P | *Theorem Proving in Lean 4*, https://github.com/leanprover/theorem_proving_in_lean4 | `4d0b254baf648ec35faaf90aacaf67778848da01` (2026-11-23) | Apache-2.0 | every exercise that asks for a proof in `book/TPiL/PropositionsAndProofs.lean` (25) and `book/TPiL/QuantifiersEquality.lean` (18, of which 11 are the identities of the section on the existential quantifier, which exercise 5 points to) |
| N | the Natural Number Game, https://github.com/leanprover-community/NNG4 | `e32d568da864ea82931023609f6f9fff833e7db5` (2026-12-05) | Apache-2.0 | every level of the worlds Addition (5), Multiplication (9), Power (10) and Advanced Addition (6) in `Game/Levels/`, and the definitions and given facts of `Game/MyNat/` |

Dropped, with the reason:

- Set P, *Quantifiers and Equality*, exercise 4: eight definitions to fill in
  (`even`, `prime`, Fermat's last theorem as a `Prop`, ...). They ask for
  definitions, not proofs, so a checker has nothing to accept or refuse.
- Set N, Power world, level 10: `(a + 1) ^ (n + 3) + (b + 1) ^ (n + 3) ≠ (c + 1) ^ (n + 3)`.
  This is Fermat's last theorem. The game closes it with a magic tactic that
  proves anything; we have no proof in core Lean.

That leaves 43 statements in set P and 29 lemmas in set N.

What is ours:

- **Set P.** The book writes `variable (p q r : Prop)` and
  `example : ... := sorry`. We made each a theorem named `P01` to `P43` whose
  binders are the variables its statement uses. `open Classical` is in force
  where the book's block opens it. The book asks for the last exercise of
  *Propositions and Proofs*, `¬(p ↔ ¬p)`, "without using classical logic";
  the checker enforces that by refusing `Classical.choice` for that one
  statement. The book prints solutions to two of the eleven identities; they
  are marked in `set_p.json`.
- **Set N.** The game keeps `add`, `mul` and `pow` opaque and states six
  rules about them as axioms. In `mynat.lean` the three are recursive
  functions and the six rules are theorems proved by `rfl`, so no axiom is
  added. The game writes `ℕ`; we write `MyNat`. The facts handed to every
  prompt are the game's six rules, the lemmas of its `Game/MyNat/` files
  (`one_eq_succ_zero`, `two_eq_succ_one`, `succ_inj`, `zero_ne_succ`) and
  `succ_eq_add_one` from its Tutorial world.
- **The blueprint graph.** An edge runs from a lemma to each earlier lemma
  that our own reference proof of it cites (`deps` in `set_n.json`).
- **The reference proofs** in `reference_proofs.json`. They show each
  statement is provable in core Lean; no prompt reads them.
