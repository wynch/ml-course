/-
Step 5. What each of those tactics cannot do. Every example below fails,
and Lean says why. (The tests expect exactly these errors.)
-/

-- rfl only computes. `n + 0` computes to `n`; `0 + n` is stuck on the unknown `n`.
example (n : Nat) : 0 + n = n := by rfl

-- exact needs the exact proposition, not one like it.
example (p q : Prop) (h : p ∧ q) : q ∧ p := by exact h

-- rw needs the left side of the equation to occur in the goal.
example (a b : Nat) (h : a = b) : b + 0 = b := by rw [h]

-- simp stops when none of its facts applies.
example (f : Nat → Nat) (a b : Nat) : f a = f b := by simp

-- omega knows + and ≤, not the product of two unknowns.
example (a b : Nat) : a * b = b * a := by omega

-- decide cannot run with a variable in the way.
example (n : Nat) : n + 0 = n := by decide

-- grind is strong, not magic: this claim needs induction, and grind does not start one.
def sumTo : Nat → Nat
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

example (n : Nat) : 2 * sumTo n = n * (n + 1) := by grind [sumTo]
