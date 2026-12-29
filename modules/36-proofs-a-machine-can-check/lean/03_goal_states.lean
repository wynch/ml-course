/-
Step 3. Reading the goal state.
While you write a tactic proof, Lean shows what you have and what is left to
prove. `trace_state` prints that state; here it runs after every tactic.
-/

theorem zero_add' (n : Nat) : 0 + n = n := by
  trace_state
  induction n with
  | zero =>
    trace_state
    rfl
  | succ k ih =>
    trace_state
    rw [← Nat.add_assoc]
    trace_state
    rw [ih]
