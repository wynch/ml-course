"""Every prompt of the module, in one file, fixed before the official runs.

Three prompts: ``prove`` (a statement, and for a blueprint lemma the facts
it may cite), ``retry`` (the same, plus the last try and Lean's first error)
and ``judge`` (a statement and a proof: will Lean accept it, YES or NO).
The worked examples are not test statements. No reference proof is ever
read here.
"""

from __future__ import annotations

import hashlib
import re

import statements

# Temperature, top-p and top-k are Qwen's own settings for this model. The pilot ran with a
# 400-token cap and the timing probe with 256; replies that reach the cap are repeating
# loops, and they set the time of every batch. The longest reference proof is 112 tokens,
# so the cap is 192.
SAMPLING = {"temp": 0.7, "top_p": 0.8, "top_k": 20, "max_tokens": 192}
JUDGE_SAMPLING = {"temp": 0.0, "max_tokens": 6}

RULES = """You write proofs in Lean 4. Core Lean only: there is no Mathlib and nothing can be imported.

Reply with the tactic block that goes after `:= by`, in one ```lean code block, and nothing else. No comments. No `sorry`. Do not repeat the theorem statement.

Tactics that exist in core Lean: rfl, intro, exact, apply, constructor, cases, rcases, obtain, induction, rw, simp, simp_all, omega, decide, grind, have, show, left, right, exists, refine, exfalso, contradiction, by_cases, assumption, calc.
Mathlib tactics do not exist here: tauto, aesop, linarith, ring, norm_num, use, by_contra, push_neg.
For classical logic use `Classical.em p : p ∨ ¬p`, `Classical.byContradiction : (¬p → False) → p`, or `by_cases h : p`.
This is Lean 4, not Lean 3: one tactic per line with no comma at the end, `intro` not `assume`, `constructor` not `split`, `fun x => e` not `λ x, e`, `⟨a, b⟩` for a pair.

Three examples of the reply format.

theorem ex1 (p q r : Prop) (hpq : p → q) (hqr : q → r) : p → r := by
```lean
intro hp
exact hqr (hpq hp)
```

theorem ex2 (p q : Prop) (h : p ∨ q) (hnp : ¬p) : q := by
```lean
cases h with
| inl hp => exact absurd hp hnp
| inr hq => exact hq
```

theorem ex3 (xs : List Nat) : xs ++ [] = xs := by
```lean
induction xs with
| nil => rfl
| cons x xs ih => rw [List.cons_append, ih]
```
"""

MYNAT = """This theorem is about `MyNat`, a hand-made copy of the natural numbers:

inductive MyNat where
  | zero : MyNat
  | succ : MyNat → MyNat

with `+`, `*` and `^` defined by recursion on the second argument. You are inside `namespace MyNat`. `induction n with | zero => ... | succ n ih => ...` works, and shows the base case as `0`. `omega`, `decide` and the arithmetic of `simp` know nothing about `MyNat`.

Facts you may cite by name, for example in `rw [...]`:
theorem one_eq_succ_zero : (1 : MyNat) = succ 0
theorem two_eq_succ_one : (2 : MyNat) = succ 1
theorem add_zero (a : MyNat) : a + 0 = a
theorem add_succ (a d : MyNat) : a + succ d = succ (a + d)
theorem succ_eq_add_one (n : MyNat) : succ n = n + 1
theorem mul_zero (a : MyNat) : a * 0 = 0
theorem mul_succ (a b : MyNat) : a * succ b = a * b + a
theorem pow_zero (m : MyNat) : m ^ 0 = 1
theorem pow_succ (m n : MyNat) : m ^ succ n = m ^ n * m
theorem succ_inj (a b : MyNat) (h : succ a = succ b) : a = b
theorem zero_ne_succ (a : MyNat) : 0 ≠ succ a
"""

# The rewriting facts above, by name: the floor hands them to simp and grind.
GIVEN_FACTS = ["one_eq_succ_zero", "two_eq_succ_one", "add_zero", "add_succ", "succ_eq_add_one",
               "mul_zero", "mul_succ", "pow_zero", "pow_succ"]


def context(statement: dict, library: list[str] | None) -> str:
    """What the statement needs said before it: nothing for set P, MyNat and the library for set N."""
    if not statements.is_n(statement):
        return ""
    library = statements.earlier(statement) if library is None else library
    text = MYNAT
    if library:
        text += "\nLemmas already proved, which you may cite the same way:\n"
        text += "".join(statements.signature(statements.by_id(sid)) + "\n" for sid in library)
    return text + "\n"


def prove(statement: dict, library: list[str] | None = None) -> str:
    return (RULES + "\n" + context(statement, library) + "Now prove this one.\n\n"
            + statements.signature(statement) + " := by\n")


def retry(statement: dict, last_block: str | None, answer: str, library: list[str] | None = None) -> str:
    shown = last_block if last_block and last_block.strip() else "(no tactic block found in the reply)"
    return (prove(statement, library)
            + "\nYour last try:\n```lean\n" + shown.strip("\n") + "\n```\n\nLean refused it:\n"
            + answer.strip() + "\n\nWrite a corrected tactic block.\n")


def judge(statement: dict, block: str, library: list[str] | None = None) -> str:
    body = "\n".join("  " + line for line in (block or "").strip("\n").split("\n"))
    return ("You check proofs in Lean 4. Core Lean only: there is no Mathlib.\n\n"
            + context(statement, library)
            + "Here is a theorem and a proposed proof.\n\n"
            + statements.signature(statement) + " := by\n" + body + "\n\n"
            "Is this proof correct: will Lean accept it exactly as written, with no error? "
            "Answer with one word, YES or NO.\n")


def feedback_text(result: dict) -> str:
    """What the retry prompt says Lean answered: the status and the first error, cut short."""
    status, message = result["status"], (result.get("message") or "")
    if status == "screened":
        return f"The harness refused it before Lean ran ({message}). Write tactics only."
    if status == "timeout":
        return "Lean ran out of time."
    if status == "sorry":
        return "The proof uses sorry."
    if status == "axioms":
        return message
    where = f"line {result['error_line']}: " if result.get("error_line") and result["error_line"] > 0 else ""
    return (where + message)[:600]


_FENCE = re.compile(r"```[A-Za-z0-9]*[ \t]*\n(.*?)```", re.S)
_HEADER = re.compile(r"^\s*(?:theorem|lemma|example)\b.*?:=\s*by\b[ \t]*\n?", re.S)


def extract(reply: str) -> str | None:
    """The tactic block in a reply: the first fenced block, less an echoed header or a leading `by`."""
    match = _FENCE.search(reply)
    if match:
        block = match.group(1)
    elif "```" in reply:                 # an opened fence that never closes: a reply cut short
        block = reply.split("```", 1)[1].split("\n", 1)[-1]
    else:
        block = reply
    block = _HEADER.sub("", block, count=1)
    stripped = block.lstrip()
    if stripped.startswith("by\n") or stripped == "by":
        block = stripped[2:]
    elif stripped.startswith("by "):
        block = stripped[3:]
    return block if block.strip() else None


def parse_judge(reply: str) -> str:
    """YES only if the reply's first word says so; anything else is NO."""
    word = re.findall(r"[A-Za-z]+", reply.upper())
    return "YES" if word and word[0] == "YES" else "NO"


def prompt_id(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]
