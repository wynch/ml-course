/-
The natural numbers, made by hand, after the Natural Number Game.

The game keeps `add`, `mul` and `pow` opaque and states their rules as
axioms. Here they are plain recursive functions, so the same rules are
theorems that `rfl` proves, and nothing below adds an axiom.
-/

/-- A natural number is zero, or the successor of a natural number. -/
inductive MyNat where
  | zero : MyNat
  | succ : MyNat → MyNat

attribute [pp_nodot] MyNat.succ

namespace MyNat

/-- Read a numeral such as `2` as a `MyNat`. -/
def ofNat : Nat → MyNat
  | 0 => zero
  | n + 1 => succ (ofNat n)

instance (n : Nat) : OfNat MyNat n := ⟨ofNat n⟩

def add : MyNat → MyNat → MyNat
  | a, zero => a
  | a, succ b => succ (add a b)

instance : Add MyNat := ⟨add⟩

def mul : MyNat → MyNat → MyNat
  | _, zero => zero
  | a, succ b => add (mul a b) a

instance : Mul MyNat := ⟨mul⟩

def pow : MyNat → MyNat → MyNat
  | _, zero => succ zero
  | a, succ b => mul (pow a b) a

instance : Pow MyNat MyNat := ⟨pow⟩

-- `a ^ 2` means a `MyNat` to the power of a `MyNat`, as in the game.
macro_rules | `($x ^ $y) => `(HPow.hPow ($x : MyNat) ($y : MyNat))

/-- `induction n` shows the base case as `0` and the step as `succ n`. -/
@[induction_eliminator]
protected theorem induction {motive : MyNat → Prop} (zero : motive 0)
    (succ : ∀ n, motive n → motive (succ n)) : ∀ n, motive n
  | .zero => zero
  | .succ n => succ n (MyNat.induction zero succ n)

/-- `cases n` gives the same two cases, without the induction hypothesis. -/
@[cases_eliminator]
protected theorem cases {motive : MyNat → Prop} (zero : motive 0)
    (succ : ∀ n, motive (succ n)) : ∀ n, motive n
  | .zero => zero
  | .succ n => succ n

-- The facts the game hands the player before these four worlds.
theorem one_eq_succ_zero : (1 : MyNat) = succ 0 := rfl
theorem two_eq_succ_one : (2 : MyNat) = succ 1 := rfl
theorem three_eq_succ_two : (3 : MyNat) = succ 2 := rfl
theorem four_eq_succ_three : (4 : MyNat) = succ 3 := rfl
theorem add_zero (a : MyNat) : a + 0 = a := rfl
theorem add_succ (a d : MyNat) : a + succ d = succ (a + d) := rfl
theorem succ_eq_add_one (n : MyNat) : succ n = n + 1 := rfl
theorem mul_zero (a : MyNat) : a * 0 = 0 := rfl
theorem mul_succ (a b : MyNat) : a * succ b = a * b + a := rfl
theorem pow_zero (m : MyNat) : m ^ 0 = 1 := rfl
theorem pow_succ (m n : MyNat) : m ^ succ n = m ^ n * m := rfl
theorem succ_inj (a b : MyNat) (h : succ a = succ b) : a = b := by injection h
theorem zero_ne_succ (a : MyNat) : 0 ≠ succ a := by intro h; cases h

end MyNat
