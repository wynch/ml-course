/-
Exercise (b): five proofs to fill in. Replace each `sorry`.

Predict first: which of the five does `grind` close on its own, and which
needs you? Then check your work from `python/`, by the test or by Lean alone:

    CHECK=exercises uv run pytest tests/test_solutions.py -k lean -v
    cd ../lean && lean ../exercises/exercise_b_proofs.lean

(from `lean/`, so that elan picks the module's toolchain). No `sorry`
warning and no error means all five are proved. None of these is
a test statement of the module.
-/

-- 1. A term or two tactics.
theorem b1 (p q : Prop) (hp : p) : q → p := by
  sorry

-- 2. Take the pair apart, then build the other one.
theorem b2 (p q r : Prop) : p ∧ (q ∧ r) → (r ∧ p) := by
  sorry

-- 3. Two cases.
theorem b3 (p q r : Prop) (hpr : p → r) (hqr : q → r) : p ∨ q → r := by
  sorry

-- 4. Give a witness.
theorem b4 : ∃ n : Nat, n * n = 49 := by
  sorry

-- 5. Induction, with `Nat.add_succ : n + (m + 1) = (n + m) + 1` and `Nat.succ_add`.
def sumTo : Nat → Nat
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem b5 (n : Nat) : 2 * sumTo n = n * (n + 1) := by
  sorry
