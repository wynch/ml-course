/-
Step 4. The twelve tactics this module uses, one small proof each.
-/

-- rfl: both sides compute to the same thing.
example : 2 + 2 = 4 := by rfl

-- intro: to prove A → B, assume A and name it.
-- exact: here is the proof, in full.
example (p : Prop) : p → p := by
  intro h
  exact h

-- apply: the goal is the conclusion of this fact; prove its hypotheses instead.
example (p q : Prop) (hpq : p → q) (hp : p) : q := by
  apply hpq
  exact hp

-- constructor: split a goal that is built from parts (∧, ↔, ∃) into those parts.
example (p q : Prop) (hp : p) (hq : q) : p ∧ q := by
  constructor
  · exact hp
  · exact hq

-- cases: take a hypothesis apart, one goal per way it could have been made.
example (p q : Prop) (h : p ∨ q) : q ∨ p := by
  cases h with
  | inl hp => exact Or.inr hp
  | inr hq => exact Or.inl hq

-- induction: one goal for zero, one for n + 1 with the claim for n in hand.
-- rw: rewrite the goal with an equation, left to right.
example (n : Nat) : 0 + n = n := by
  induction n with
  | zero => rfl
  | succ k ih => rw [← Nat.add_assoc, ih]

-- simp: rewrite with a large library of simplifying facts until nothing changes.
example (xs : List Nat) : (xs ++ []).length = xs.length := by simp

-- omega: decide a claim of linear arithmetic over integers and naturals.
example (a b : Nat) (h : a < b) : a + 1 ≤ b := by omega

-- decide: run a decision procedure for a claim with no variables.
example : 91 % 7 = 0 := by decide

-- grind: case splits, congruence and known facts together, in the style of an SMT solver.
example (p q r : Prop) : p ∧ (q ∨ r) ↔ (p ∧ q) ∨ (p ∧ r) := by grind
