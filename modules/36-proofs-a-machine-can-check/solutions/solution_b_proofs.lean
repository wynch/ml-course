/-
Solution to exercise (b). `grind` alone closes 1, 2 and 3. It does not find
the witness of 4, and it does not start the induction of 5.
-/

theorem b1 (p q : Prop) (hp : p) : q → p := by
  intro _
  exact hp

theorem b2 (p q r : Prop) : p ∧ (q ∧ r) → (r ∧ p) := by
  intro ⟨hp, _, hr⟩
  exact ⟨hr, hp⟩

theorem b3 (p q r : Prop) (hpr : p → r) (hqr : q → r) : p ∨ q → r := by
  intro h
  cases h with
  | inl hp => exact hpr hp
  | inr hq => exact hqr hq

theorem b4 : ∃ n : Nat, n * n = 49 := by
  exact ⟨7, rfl⟩

def sumTo : Nat → Nat
  | 0 => 0
  | n + 1 => sumTo n + (n + 1)

theorem b5 (n : Nat) : 2 * sumTo n = n * (n + 1) := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp only [sumTo]
    rw [Nat.mul_add, ih]
    grind

-- `grind` reasons classically, so the last proof rests on the three standard axioms.
#print axioms b5
