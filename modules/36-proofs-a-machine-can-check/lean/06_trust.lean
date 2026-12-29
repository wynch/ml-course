/-
Step 6. What a checked proof rests on, and three ways it can be worth nothing.
-/

theorem and_swap (A B : Prop) : A ∧ B → B ∧ A :=
  fun h => ⟨h.2, h.1⟩

theorem excluded_middle (p : Prop) : p ∨ ¬p :=
  Classical.em p

-- `#print axioms` lists every axiom a proof rests on, however deep.
#print axioms and_swap
#print axioms excluded_middle

-- 1. `sorry` closes any goal. Lean warns, and the axioms list shows it.
theorem fermat (a b c n : Nat) (ha : 0 < a) (hb : 0 < b) (hn : 2 < n) :
    a ^ n + b ^ n ≠ c ^ n := by
  sorry

#print axioms fermat

-- 2. An axiom is a statement taken on trust. This one makes everything provable.
axiom anything (p : Prop) : p

theorem one_eq_two : (1 : Nat) = 2 :=
  anything _

#print axioms one_eq_two

-- 3. A wrong statement. No trick, no axiom, and the kernel is right to accept
-- it. `Nat` has no negative numbers, so its subtraction stops at zero:
#eval (2 : Nat) - 5

-- "However much you spend, your balance is never negative."
theorem never_in_debt (income spending : Nat) : income - spending ≥ 0 :=
  Nat.zero_le _

#print axioms never_in_debt
