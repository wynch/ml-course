/-
Step 2. Lean is a proof checker, and it is the same language.
The three proofs of section 1, first as terms, then by tactics.
-/

-- A proof of A → A is a function that takes a proof of A and gives it back.
theorem identity (A : Prop) : A → A :=
  fun h => h

-- A proof of A ∧ B is a pair; this function swaps its halves.
theorem and_swap (A B : Prop) : A ∧ B → B ∧ A :=
  fun h => ⟨h.2, h.1⟩

-- Two implications compose like two functions.
theorem chain (A B C : Prop) : (A → B) → (B → C) → (A → C) :=
  fun f g a => g (f a)

-- The same three by tactics. A tactic is a command that builds a piece of
-- the term for you; `by` starts a block of them.
theorem identity' (A : Prop) : A → A := by
  intro h
  exact h

theorem and_swap' (A B : Prop) : A ∧ B → B ∧ A := by
  intro h
  constructor
  · exact h.2
  · exact h.1

theorem chain' (A B C : Prop) : (A → B) → (B → C) → (A → C) := by
  intro f g a
  apply g
  apply f
  exact a

-- A statement is a type, and a theorem is a value of that type.
#check and_swap
-- The term the tactics built. This, not the tactic script, is what the kernel checks.
#print chain'
