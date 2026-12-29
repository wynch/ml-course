# Module 36: Proofs a machine can check

Can a small language model, run on a laptop, prove theorems if a program
checks every step it writes? And what changes when many copies of it work on
one list of lemmas at once?

The checker is **Lean 4**, a proof assistant: a language in which you state
a theorem and write its proof, and a small program, the kernel, accepts the
proof or refuses it. The module builds a checker from nothing in Python,
learns Lean by hand, then sets a 4B model against it. It has five sections in
two parts, one sitting each. Sections 1 to 3 are on this page, 4 and 5 in
[part 2](PART-2.md):

1. **What a formal proof is**: a proof checker in about 150 lines of Python, and why checking is cheap and finding is dear.
2. **Lean by hand**: six small files, the goal state, twelve tactics, and three ways a "proof" is worth nothing.
3. **A small model against the checker**: 72 statements from two public lists; a model with one try, six tries, and six tries with Lean's error; against a list of eleven one-line proofs with no model.
4. **A swarm on a blueprint**: 1, 2, 4 and 8 agents on 29 lemmas that depend on each other; Lean, or the model itself, decides what enters the library; a stock-and-flow model of the swarm, tested against the runs.
5. **The frontier, and what swarms change**: what large systems do with the same loop, and what sets the pace of a swarm of agents.

Every number we measured comes from a JSON file in [`results/`](results/),
written by the script that measured it, or from a run log in
[`results/runs/`](results/runs/), one line per attempt. What we expected was
written in [`results/expectations.json`](results/expectations.json) and
committed before the runs; the [lab notes](#lab-notes) at the end of each part
score its share.

This is a module of track 9, **Acting and planning**. It comes after
[module 35](../35-evolution-with-an-llm-mutator/README.md) in reading order.
[Module 26](../26-rl-with-a-checker/README.md) changed a model's weights
against a program that checks its answers; module 35 kept the weights and
searched over programs against a checker. Here the checker is a proof kernel,
the strictest there is, and the search is over proofs. It uses
[module 22](../22-reasoning-at-test-time/README.md)'s batched sampling on MLX.
After part 2, [module 31](../31-world-model-from-pixels/README.md) learns a
world model from pixels.

**🕹 Interactive:** [Proofs a machine can
check](../../explorables/36-proofs-a-machine-can-check.html): step through a
Lean proof tactic by tactic, then predict what the model and the one-line
proofs prove. Slides 1 to 5 go with this page, the rest with part 2.

**✅ Quiz:** [10 questions](../../quizzes/36.html) on both parts: check
yourself once you have read the five sections.

## Goals

By the end you will be able to:

- say what a formal proof is, and write a checker for one small logic;
- say why "propositions are types, proofs are programs" lets one type checker check any proof;
- name what you still trust when the kernel says yes: the kernel, the axioms, and the statement;
- read a Lean goal state, and use twelve core tactics, knowing what each cannot do;
- run a model's Lean safely, and decide from Lean's output whether a proof counts;
- race a model against a cheap floor at equal statements, and read the result with its band.

## Setup

Section 2 needs Lean 4. Sections 3 and 4 ran Qwen3-4B-Instruct-2507 on MLX,
a small general model, the same one as module 35. MLX has no memory cap, so
the scripts only measure memory. You can read the whole lesson without
running anything: every number of sections 3 and 4 rebuilds from the
committed logs, with no model and no Lean. What to install is at the top of
[Run it](#run-it).

## 1 · What a formal proof is

A proof in a textbook is prose for a reader who fills the gaps. A **formal
proof** has no gaps. It is a tree: each leaf is a hypothesis or an axiom
(a statement taken without proof), each fork applies one rule from a short
fixed list, and each step is small enough for a program to check. Nothing is
"clear" and nothing is left to the reader.

[`python/src/kernel.py`](python/src/kernel.py) is such a program for one
small logic. A proposition is built from atoms (`A`, `B`, ...) with *implies*
(→), *and* (∧), *or* (∨) and *false* (⊥). A proof is a term, one class per
rule. The checker walks the term once and returns the proposition it proves,
or raises at the first bad step. Half of its rules:

```python
def check(context: dict, term) -> object:
    """The proposition that ``term`` proves under the hypotheses in ``context``."""
    if isinstance(term, Var):                 # use a hypothesis
        return context[term.name]
    if isinstance(term, Lam):                 # assume `prop`, prove the body: proves prop → body
        return Imp(term.prop, check({**context, term.name: term.prop}, term.body))
    if isinstance(term, App):                 # from A → B and A, get B
        fn, arg = check(context, term.fn), check(context, term.arg)
        if not isinstance(fn, Imp):
            raise ProofError(f"{fn} is not an implication, so it cannot be applied")
        if fn.left != arg:
            raise ProofError(f"expected a proof of {fn.left}, got a proof of {arg}")
        return fn.right
    if isinstance(term, Pair):                # from A and B, get A ∧ B
        return And(check(context, term.left), check(context, term.right))
    ...
```

(The real function also refuses an unknown name; the rules for the two
halves of a pair, for *or* and for *false* follow the same pattern. `check`
takes one thing on trust: that a term is built from this file's classes. An
object made up to equal every proposition gets `A → B` past it.
`well_formed`, in the same file, tests that first for a term from a
stranger. Lean's kernel leaves no such gap: its terms are one closed data
type, and it checks that what stands in a type's place is a type.) Three
proofs, and one wrong step, from `uv run python src/kernel.py`:

```
identity: (A → A)   (2 steps)
and_swap: ((A ∧ B) → (B ∧ A))   (6 steps)
chain: ((A → B) → ((B → C) → (A → C)))   (8 steps)
bad proof refused: expected a proof of A, got a proof of B
```

**Propositions as types.** Read the three proofs as programs:

| Proposition | Its proof, as a term | The same thing, as a program |
|---|---|---|
| A → A | `Lam("h", A, Var("h"))` | the identity function |
| A ∧ B → B ∧ A | `Lam("h", And(A, B), Pair(Snd(Var("h")), Fst(Var("h"))))` | take a pair, return it swapped |
| (A → B) → (B → C) → (A → C) | `Lam f, Lam g, Lam a, App(g, App(f, a))` | compose two functions |

A proof of A → B *is* a function from proofs of A to proofs of B. A proof of
A ∧ B is a pair. A proof of A ∨ B is a value tagged left or right. False has
no proof. So a proposition is a type, a proof is a program of that type, and
`check` is a type checker: its rule for `App` is the rule every typed
language uses for a function call. Howard wrote this reading down in 1969
(printed 1980). It is why one small checker can serve all of mathematics:
"for all", "there exists", equality and numbers are richer types, and
checking a proof stays the one job of checking that a term has the type its
statement names. Lean's kernel does that job for a much richer language of
types than ours.

**What you still trust.** A checked proof moves the trust; it does not
remove it. Three things remain:

- the **kernel**: the one program whose bugs could let a wrong proof through. Everything else (the tactics of section 2, the model of section 3) only proposes terms, and may be as wrong as it likes;
- the **axioms** the proof rests on;
- that the **statement** says what you meant. The kernel checks the proof against the statement, not the statement against your intent. Section 2 shows a true, checked, useless theorem.

**Checking is cheap, finding is dear.**
[`python/src/search.py`](python/src/search.py) looks for a proof with no
cleverness at all: it builds every proof term of 1 step, then 2, then 3, and
runs `check` on each until one proves the goal. It then times one check of
the proof it found.

| Goal | Steps in the shortest proof | Terms tried | Search | One check | Search / check |
|---|---|---|---|---|---|
| A → A | 2 | 2 | 18 µs | 0.27 µs | 68 |
| A → B → A | 3 | 28 | 44 µs | 0.71 µs | 62 |
| A ∧ B → A | 3 | 14 | 41 µs | 0.50 µs | 83 |
| A → (A → B) → B | 5 | 490 | 3.0 ms | 1.09 µs | 2,720 |
| A ∧ B → B ∧ A | 6 | 745 | 1.1 ms | 1.37 µs | 834 |
| A ∨ B → B ∨ A | 7 | 37,380 | 139.4 ms | 1.58 µs | 88,110 |
| (A → B) → (B → C) → A → C | 8 | 1,427,524 | 6.1 s | 2.58 µs | 2,366,855 |
| (A → B → C) → A ∧ B → C | more than 8 | 12,726,272 | none in 60 s | | |
| (A → B) → (B → C) → (C → D) → A → D | more than 7 | 15,478,784 | none in 69 s | | |

![Seconds to find a proof and to check it, against the size of the proof](figures/check_vs_search.png)

From 2 steps to 8, one check goes from 0.27 µs to 2.58 µs: it grows with
the size of the proof. The search goes from 18 µs to 6.1 s, through
1,427,524 terms: it grows with the number of terms of that size, which
multiplies at every step. Two goals with longer proofs were not found in
the 60 s we allowed, after 12.7 and 15.5 million terms (the second ran to
69 s: the clock is read between sizes). (All from
[`results/kernel.json`](results/kernel.json); each check time is a mean of
20,000 checks; the whole script ran 2.32 minutes and peaked at 3.92 GB. The
search is naive by design. A good one prunes, and still faces the same
growth.)

That gap is the reason the rest of this module can work at all. Whoever
finds the proof (a person, a search, a language model that is wrong most of
the time) need not be trusted, because a wrong guess costs one cheap check
and cannot get through. *A model guesses, a kernel checks.*

**Three dates.** In 1968 N. G. de Bruijn presented Automath, a language
built so that a machine could check mathematics written as typed terms (de
Bruijn, 1970). In 2008 Georges Gonthier reported a proof of the four colour
theorem checked whole by the Coq proof assistant, the case analysis by
program included (Gonthier, 2008). In 2017 Thomas Hales and 21 co-authors
published a formal proof of the Kepler conjecture, on the densest packing of
spheres, checked in the HOL Light and Isabelle proof assistants (Hales et
al., 2017). Lean 4, the system used here, was described in 2021 (de Moura
and Ullrich, 2021).

## 2 · Lean by hand

Lean 4 is a functional programming language and a proof checker in one. Six
files in [`lean/`](lean/) climb from the first to the second. Each is
checked with plain `lean file.lean`: no Mathlib (the large community library
of mathematics) and no project file. What Lean answers is recorded in
[`results/lean_ladder.json`](results/lean_ladder.json) by
`src/lean_ladder.py`, and the tests compile every file again.

**A programming language** ([`01_functions.lean`](lean/01_functions.lean)).
A definition, a type made by hand, a recursive function on it:

```lean
def double (n : Nat) : Nat := n + n

#eval double 21                       -- 42

inductive Tree where
  | leaf : Tree
  | node : Tree → Nat → Tree → Tree

def Tree.sum : Tree → Nat
  | .leaf => 0
  | .node left x right => left.sum + x + right.sum

def small : Tree := .node (.node .leaf 1 .leaf) 2 (.node .leaf 3 .leaf)

#eval small.sum                       -- 6
#check double 21 = 42                 -- double 21 = 42 : Prop
```

`#eval` runs a program. `#check` gives a type. The last line is the hinge:
`double 21 = 42` is itself a thing with a type, `Prop`, the type of
propositions.

**A proof checker, in the same language**
([`02_proofs.lean`](lean/02_proofs.lean)). The three proofs of section 1, as
terms:

```lean
theorem identity (A : Prop) : A → A :=
  fun h => h

theorem and_swap (A B : Prop) : A ∧ B → B ∧ A :=
  fun h => ⟨h.2, h.1⟩

theorem chain (A B C : Prop) : (A → B) → (B → C) → (A → C) :=
  fun f g a => g (f a)
```

A `theorem` is a definition whose type is a proposition. Nobody writes long
proofs this way. A **tactic** is a command that builds a piece of the term
for you; `by` starts a block of them:

```lean
theorem chain' (A B C : Prop) : (A → B) → (B → C) → (A → C) := by
  intro f g a
  apply g
  apply f
  exact a

#print chain'
```

Lean answers with the term the tactics built, the same one we wrote by hand:

```
theorem chain' : ∀ (A B C : Prop), (A → B) → (B → C) → A → C :=
fun A B C f g a => g (f a)
```

The kernel checks that term, not the tactic script. A tactic can be as
clever or as buggy as it likes; it sits outside what you trust.

**Reading the goal state** ([`03_goal_states.lean`](lean/03_goal_states.lean)).
While you write a tactic proof, Lean shows what you have (above the `⊢`) and
what is left to prove (after it). Here is 0 + n = n by induction, with the
state Lean printed after each tactic
([`results/goal_states.json`](results/goal_states.json)):

| Tactic | Goal state after it |
|---|---|
| (start) | `n : Nat` `⊢ 0 + n = n` |
| `induction n with` | two cases, taken in turn |
| `\| zero =>` | `⊢ 0 + 0 = 0` |
| `rfl` | no goals |
| `\| succ k ih =>` | `k : Nat` `ih : 0 + k = k` `⊢ 0 + (k + 1) = k + 1` |
| `rw [← Nat.add_assoc]` | `k : Nat` `ih : 0 + k = k` `⊢ 0 + k + 1 = k + 1` |
| `rw [ih]` | no goals |

`ih` is the induction hypothesis: the claim for `k`, in hand while you prove
it for `k + 1`. The last `rw` turns the goal into `k + 1 = k + 1` and closes
it, since both sides are now the same.

**Twelve tactics** ([`04_tactics.lean`](lean/04_tactics.lean) has one small
proof for each; every example in [`05_limits.lean`](lean/05_limits.lean)
fails, and the right-hand column quotes Lean).

| Tactic | What it does | What it cannot do |
|---|---|---|
| `rfl` | closes `a = b` when both sides compute to the same thing | reason: on `0 + n = n` Lean says "The left-hand side `0 + n` is not definitionally equal to the right-hand side `n`" (`+` computes on its second argument, and `n` is unknown) |
| `intro` | to prove `A → B` or "for all x", assumes `A` or takes an `x`, and names it | anything when the goal is not of that shape |
| `exact` | hands over the whole proof | bend: a proof of `p ∧ q` for the goal `q ∧ p` is a "Type mismatch" |
| `apply` | the goal is the conclusion of a known fact: prove that fact's hypotheses instead | find the fact for you |
| `constructor` | splits a goal built from parts (∧, ↔, ∃) into those parts | choose the side of an ∨ (it takes the first) |
| `cases` | takes a hypothesis apart, one goal per way it could have been made | give you an induction hypothesis |
| `induction` | one goal for zero, one for `n + 1` with the claim for `n` in hand | choose the variable, or strengthen the claim, for you |
| `rw` | rewrites the goal with an equation, left to right | rewrite what is not there: "Did not find an occurrence of the pattern" |
| `simp` | rewrites with a large set of simplifying facts until nothing changes | go on when no fact applies: "`simp` made no progress" |
| `omega` | decides linear arithmetic over integers and naturals | multiply two unknowns: on `a * b = b * a`, "omega could not prove the goal" |
| `decide` | evaluates a claim that has no variables | run with a variable in the way: "Expected type must not contain free variables" |
| `grind` | case splits, equalities and known facts together, in the style of an SMT solver | start an induction: it fails on 2 · (0 + 1 + ... + n) = n (n + 1) |

`grind` is the strongest of the twelve. Section 3 measures how strong.

**What a checked proof rests on** ([`06_trust.lean`](lean/06_trust.lean)).
`#print axioms` lists every axiom under a theorem, however deep:

```lean
#print axioms and_swap          -- 'and_swap' does not depend on any axioms
#print axioms excluded_middle   -- 'excluded_middle' depends on axioms: [propext, Classical.choice, Quot.sound]
```

Those three are Lean's standard axioms: two propositions that imply each
other are equal (`propext`), a rule about quotient types (`Quot.sound`), and
choice (`Classical.choice`), which gives "p or not p" for every p. A proof
may rest on them and nothing else. Three ways a "proof" is worth nothing,
with what Lean says:

1. **`sorry`** closes any goal. Lean warns, and the axiom list shows it.

   ```lean
   theorem fermat (a b c n : Nat) (ha : 0 < a) (hb : 0 < b) (hn : 2 < n) :
       a ^ n + b ^ n ≠ c ^ n := by
     sorry
   ```
   ```
   warning: declaration uses `sorry`
   'fermat' depends on axioms: [sorryAx]
   ```

2. **An added axiom.** This one makes everything provable.

   ```lean
   axiom anything (p : Prop) : p

   theorem one_eq_two : (1 : Nat) = 2 :=
     anything _
   ```
   ```
   'one_eq_two' depends on axioms: [anything]
   ```

3. **A wrong statement.** No trick and no axiom, and the kernel is right to
   accept it. `Nat` has no negative numbers, so its subtraction stops at
   zero: `#eval (2 : Nat) - 5` prints `0`.

   ```lean
   -- "However much you spend, your balance is never negative."
   theorem never_in_debt (income spending : Nat) : income - spending ≥ 0 :=
     Nat.zero_le _
   ```
   ```
   'never_in_debt' does not depend on any axioms
   ```

   The theorem is true and says nothing about debt. Only a reader can catch
   this one.

The first two a program can catch, and section 3's checker does.

## 3 · A small model against the checker

**The statements are not ours.** A test set chosen by whoever runs the test
is suspect, more so when a language model chose it. So the 72 statements
come from two public lists we did not write, each taken whole
([`data/SOURCES.md`](data/SOURCES.md) has the repositories, commits and
licences):

- **Set P, 43 statements**: every exercise that asks for a proof in the chapters "Propositions and Proofs" (25) and "Quantifiers and Equality" (18) of the book *Theorem Proving in Lean 4*. Logic with and, or, not, for all, exists: `p ∧ q ↔ q ∧ p`, `¬(p ↔ ¬p)`, `(∃ x, p x → r) ↔ (∀ x, p x) → r`.
- **Set N, 29 lemmas**: every level of four worlds of the Natural Number Game: Addition (5), Multiplication (9), Power (9 of 10) and Advanced Addition (6). They are about `MyNat`, natural numbers made by hand, so nothing Lean knows about its own numbers applies: `a + b = b + a`, `(a + b) ^ 2 = a ^ 2 + b ^ 2 + 2 * a * b`.

Two items were dropped. One exercise of the book asks for eight
definitions, not proofs, so a checker has nothing to accept. The game's
last Power level is Fermat's last theorem, which the game closes with a
tactic that proves anything; we have no proof of it in core Lean.

What was still ours to choose: how each statement is written in core Lean
(the book's `variable` lines became binders; the game's `MyNat` keeps
addition, multiplication and power opaque behind six axioms, and ours
defines them by recursion and proves the six, so no axiom is added); the
facts every prompt hands over; the prompt; the arms; and the floor's list.
Every statement has a reference proof of ours that passes the checker below
([`data/reference_proofs.json`](data/reference_proofs.json)), which shows
all 72 can be proved with what the prompt offers. No prompt reads them.
Both lists, with solutions, are all over the web. The model may have seen
them; a pass here may be recall.

**The checker.** A Lean file can run any program while it compiles, and the
proof comes from a model: it is untrusted code.
[`python/src/lean_check.py`](python/src/lean_check.py) checks one candidate
in layers:

1. The model writes a tactic block and nothing else. The harness writes every other line of the file.
2. A screen cuts comments, then refuses the block if it holds any word that starts a new command or runs code (`theorem`, `axiom`, `end`, `open`, `macro`, `set_option`, `sorry`, `native_decide`, `IO`, ...), any `#` command, a string, a search tactic such as `exact?`, or a character outside a short list.
3. Lean runs: the toolchain's own binary, not the `elan` launcher (which can download), under macOS `sandbox-exec` with no network, no new process, no file write at all, and reads limited to the toolchain and the check's own folder (file names and sizes stay visible elsewhere; contents do not). The parent kills it after 20 s, above 1.5 GB of memory, or above 4 MB of output.
4. The verdict is `proved` only with all of: exit code 0; no error; no `sorry` warning; and an axioms report, at the line where the harness wrote `#print axioms`, about the name the harness chose, listing nothing outside the three standard axioms.

Every other outcome has its own status: `error` (with Lean's first
message), `screened`, `timeout`, `sorry`, `axioms`.
[`tests/test_checker.py`](python/tests/test_checker.py) attacks each layer.
It sends blocks the screen must refuse, text handed straight to Lean around
the screen, and file, process and network escapes around both. Each escape
also runs once with no sandbox profile, where it succeeds, so the tests
bite. The [lab notes](#lab-notes) list them all.

The layers are not equal. The sandbox held with no screen in front of it.
The verdict did not: with the screen taken away, two blocks get `0 = 1`
called proved. Both use a `sorry` whose warning is switched off. One then
defines a macro that rewrites the harness's own `#print axioms` line; the
other starts a second thread that writes a made-up report and stops Lean
before the real one. They act inside the one Lean process that writes the
report, so the report cannot rule them out. The screen refuses each at
several words (`set_option`, `sorry`, `macro_rules`, the backtick, `#`,
the string), and the tests keep both as a known limit. Every run went
through the screen. This is defence in depth for the text of a local
model, not a wall against someone set on getting out.

**The arms.** Same 72 statements for all:

- **floor**: no model. Eleven one-line proofs tried in order: `rfl`, `decide`, `simp`, `omega`, `grind`, `simp_all`, `intros; simp_all`, and for set N four more that hand the known facts to `simp` and `grind`, alone and after `induction` on the last variable. The list was fixed before any model run.
- **one sample**: the model's first reply.
- **six samples**: six independent replies to the same prompt; proved if Lean accepts any.
- **six tries with feedback**: up to six replies in a row; each prompt after the first holds the last try and Lean's first error. It stops at the first proof.

The last two spend the same budget of model calls; the first sample of the
six is the one-sample arm. For a lemma of set N the prompt lists every
earlier lemma of the game as a fact the proof may cite, as a player would
have them. [`python/src/prompt.py`](python/src/prompt.py) holds every
prompt: the rules of the reply, the core tactics by name, the Mathlib
tactics that do not exist here, one line on Lean 4 against Lean 3 syntax,
and three worked examples that are not test statements.

**What Lean accepted.** Two seeds; the band is a 95% bootstrap over the 72
statements; the last column gives each seed
([`results/analysis.json`](results/analysis.json), `experiment_1`).
The E-numbers below name expectations we committed before the runs; the
[lab notes](#lab-notes) list and score the six of this part.

| Arm | Set P, of 43 | Set N, of 29 | All, of 72 | 95% band | By seed |
|---|---|---|---|---|---|
| floor: eleven one-line proofs, no model | 38 | 24 | **62** | | |
| model, one sample | 1.5 | 1 | **2.5** | 0 to 5.51 | 2, 3 |
| model, six samples | 2.5 | 1 | **3.5** | 0.5 to 7.5 | 3, 4 |
| model, six tries with Lean's error | 2 | 3 | **5** | 1 to 10 | 5, 5 |

![Statements proved by each arm, with bands and seeds](figures/arms.png)

**The floor wins, and it is not close.** Eleven one-line proofs, with no
model, prove 62 of 72: 38 of 43 in set P and 24 of 29 in set N. `grind`
alone, with nothing handed to it, closes 37. The model's best arm proves 5
of 72. In each seed the six samples fall 59 and 58 statements short of the
floor (E4). The floor misses ten statements; over both seeds and both arms
the model proved none of those ten (E5). Every statement the model proved,
the floor proves too.

So for statements a beginner meets, the thing to beat is core Lean's own
automation, and this model is nowhere near it. A model that proves these
statements shows nothing by that alone: most of them fall to one word.

**Why the model fails.** Of the sample arm's 864 replies, Lean accepted 30.
The screen refused 3 and 6 were stopped at 20 seconds, all of them in seed 1
(E6; the machine was busy and none of them was a slow proof: see the
[lab notes](#lab-notes)); 14% ran into the 192-token cap in a loop. What Lean
said to the rest:

![What Lean said to each reply of the sample arm](figures/errors.png)

Two habits explain much of it.

- **`intro` on an "if and only if".** 25 of the statements have the shape `A ↔ B`. To prove one you first split it in two (`constructor`). The model opens with `intro h`, as if it were `A → B`, and Lean answers "There are no additional binders". That one mistake ends 155 of its 300 replies on those statements, and the sample arm proved 1 of the 25. `grind` closes 22.
- **Lean 3.** 202 of the 864 replies carry a mark of Lean 3, the older and incompatible version of the language: a comma at the end of a line, `assume`, `split`, `λ`. The prompt has a line against each. A general model has read far more Lean 3 than Lean 4.

The commonest message, "Did not find an occurrence of the pattern", is a
third kind: a rewrite with a fact that does not fit the goal, such as
`rw [add_zero]` (which rewrites `a + 0`) on the goal `0 + n = n`.

The six samples of a statement differ as text (4.94 distinct blocks
in six, on average) and hardly at all in outcome: of 144
statement-and-seed pairs, 137 have no accepted sample and 4 have
three or more. Either the model has a statement or it does not; drawing
again changes little. Section 4 comes back to this.

**Does Lean's error help?** On the same statements, six tries with feedback
against six samples: the difference is +1.5 statements (band -1 to +5; by
seed +2, +1). That is inside the +4 we allowed for luck (E3), and the band
reaches zero: with counts this small the gain cannot be told from luck. It
is not shapeless, though. In both seeds the feedback arm proved the same
five statements, and the same two of them, `0 + n = n` and `1 * m = m`, are
ones that six samples never proved in either seed. Its 10 proofs came at try
1 (6), 2 (1), 3 (3). One case, from seed 0, shows what the message can do.
For `0 + n = n` the model first wrote `rw [add_zero]`; Lean answered that
the pattern `?a + 0` is not in `0 + n = n`; the second try was an induction
behind a Lean 3 line, `intro n,`; the third dropped that line and passed. And what it
mostly does: of 677 later tries, 214 repeat the refused block character for
character.

**Not measured:** a larger model, or one trained on Lean; other prompts;
more than six draws; and whether a proof the model did find was reasoned or
recalled from a page it has read.

**What changed from the plan.** The pilot's timings cut the plan to six
samples, six tries and two seeds before the expectations were written. While
seed 1 ran, other jobs took the machine. Its runs went in another order, and
44 Lean checks were stopped at 20 seconds. Given 180 seconds afterwards,
every one was a plain error and none a proof. 24 sixth tries of its feedback
arm were made without Lean's message. The [lab notes](#lab-notes) give the
detail.

**The answer of part 1.** Sections 1 to 3 answer this module's first question.
With a checker, a 4B model on a laptop proved 5 of 72 statements, and eleven
one-line proofs with no model proved 62. The model proved fewer than we had
expected (E1, E2). [Part 2](PART-2.md) takes up the second question, what
changes when many copies work at once. Read it now or in another sitting.

## What this shows, and what it does not

On 72 statements a beginner meets, a 4B general model on a laptop proved
3.5 with six samples and 5 with six tries and Lean's error.
Eleven one-line proofs with no model proved 62.

The checker carried all of it. A check costs about a second, and
because nothing passes without it, every other part could be as wrong as it
liked: here, a model refused 97% of the time.

It does not show:

- **anything about large models, or models trained to prove.** This is one small general model (4B weights at 4 bits), core Lean with no Mathlib, and statements a beginner meets. Nothing here measures a frontier system.
- **a second seed under the first one's conditions.** Seed 1 shared the machine with other jobs. Its draws are what they would have been, since each run's random seeds are fixed by its name, and every timed-out check was checked again; but nothing timed in seed 1 compares with seed 0, its runs went in another order, and 24 sixth tries of its feedback arm were made without Lean's message.
- **reasoning rather than recall.** Both statement lists are public, with solutions, and a model may have memorised them. With so few proofs the worry is small here; it would not be for a model that passed.
- **much precision.** Two seeds; the bands are wide; the prompt was ours, and another prompt might move the model's count. The floor's would not move.

## Run it

```bash
cd modules/36-proofs-a-machine-can-check/python
```

```bash
uv sync
```

Lean comes through `elan`, its version manager. The toolchain is pinned in
[`lean/lean-toolchain`](lean/lean-toolchain); `elan` fetches it the first
time `lean` runs in that folder.

```bash
brew install elan-init
```

```bash
elan toolchain install leanprover/lean4:v4.36.0
```

| Need | Size | Where |
|---|---|---|
| Lean 4.36.0 (core only: no Mathlib, no Lake project) | 638 MB to download, 3.0 GB on disk | `~/.elan/toolchains/` |
| `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revision `50d42775` | 2.1 GB | Hugging Face cache; sections 3 and 4 only |
| The Python environment | 0.4 GB | `python/.venv` |
| The statements | | committed: [`data/`](data/), with sources and licences in [`data/SOURCES.md`](data/SOURCES.md) |
| The run logs | 3.7 MB | committed: `results/runs/` |

Sections 1 and 2 need no model. Without Lean, the tests that compile Lean
files are skipped and say why; nothing is ever reported proved on a machine
that cannot check it.

The model is Qwen3-4B-Instruct-2507 (Apache-2.0) with 4-bit weights, run on
MLX through `mlx-lm`: the same one as module 35. It is a small general
model, not one trained to prove. No API key was used anywhere: every model
call and every Lean check runs on the Mac.

**The laptop guard.** MLX has no memory cap, so the scripts only measure.
Every model run goes through `src/run_all.py`, under one clock with a hard
stop at 118 minutes and one lock file, so that two model jobs never share
this Mac's GPU. The runs used 118.44 minutes of the 120 allowed. Seed 0 had
the machine to itself; seed 1 shared it with other jobs. The [lab
notes](#lab-notes) give the timings and say what the load did.

Sections 1 and 2, with no model:

```bash
uv run python src/kernel.py
```

```bash
uv run python src/search.py
```

```bash
uv run python src/lean_ladder.py
```

Rebuild every number of sections 3 and 4, the scored expectations and the
figures from the committed logs, with no model and no Lean:

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

The floor again (one minute, Lean only):

```bash
uv run python src/prove.py floor
```

The checks the runs stopped at 20 seconds, given to Lean again (Lean only):

```bash
uv run python src/recheck.py
```

The model runs again, all of them under one clock. Each run picks up from
its log, so delete `results/runs/clock.json` and the logs of the runs you
want to start over:

```bash
caffeinate -i uv run python src/run_all.py
```

```bash
uv run python src/progress.py
```

## Exercises

Skeletons with `# TODO(you):` or `sorry` live in [`exercises/`](exercises/);
reference solutions are in [`solutions/`](solutions/). Each asks you to
predict before you run, and none needs the model.

Check your work from `python/` with
`CHECK=exercises uv run pytest tests/test_solutions.py -v`; each file gives its
own command. Without `CHECK=exercises`, the tests check our solutions.

- **(a) `exercise_a_kernel.py`**: write the three rules for *or* in the Python checker. Then a proof of "A or B, and not A, give B" that the kernel refuses: predict which step is bad, and mend it.
- **(b) `exercise_b_proofs.lean`**: five `sorry`s to fill. Predict first which of the five `grind` closes alone.

Exercise (c), on the ready front and the claim board, is in
[part 2](PART-2.md#exercises).

## Tests

```bash
uv run pytest
```

203 tests, no model. They check: the kernel's rules
and that it refuses bad proofs; that every Lean file compiles and says what
the lesson quotes; the attacks on the checker listed in the lab notes; the
statements (counts against the sources, the graph, that all 72 reference
proofs pass and that no prompt holds one); the three solutions; and the
results: that each log is whole and replays (the board's choices, the
library each prompt saw, each retry's prompt), that the counts and the
model's curves recompute, that every proof the logs call proved passes Lean
again, that every check the runs stopped at 20 seconds was given to Lean
again, that the runs stayed inside the time and memory budget, that the
expectations file is as the first commit left it, and that the numbers
of both parts match the JSON; and the explorable and the quiz: that the page's
numbers are the results', and that its simulator gives the Python model's
curves. Without Lean, the tests that need it are skipped and say so.

## To go further

- Section 3 names the model's two commonest mistakes. Add one line to the prompt for each, write new expectations, and count again.
- Swap in a model trained on Lean proofs and keep the checker, the statements and the arms.
- Show the feedback arm the goal state at the error, not the error message alone.
- Cap Lean by processor time, not by the wall clock, so that a busy machine cannot turn an answer into a timeout.
- Add Mathlib. `ring`, `linarith` and `aesop` raise the floor again; find the statements that survive it.

## Checkpoint: you should now be able to…

- say what a formal proof is and what a kernel does, and write the rule for one connective;
- explain "propositions as types" on three examples;
- name the three things you still trust when Lean says yes, and show a checked theorem that is worth nothing;
- read a goal state, and say what each of twelve tactics cannot do;
- list what must hold before a model's proof counts, and how each layer of the checker can be attacked;
- say why a cheap floor must be raced, and read an arm's count with its band.

## Next

[Part 2](PART-2.md). One copy of the model proved little. Part 2 sets one to
eight of them on 29 lemmas that lean on one another, and asks what more
agents buy.

## Links

- Avigad, de Moura, Kong, Ullrich and contributors, [Theorem Proving in Lean 4](https://lean-lang.org/theorem_proving_in_lean4/) ([source](https://github.com/leanprover/theorem_proving_in_lean4), Apache-2.0): the book set P comes from, and the place to learn Lean
- [The Natural Number Game](https://adam.math.hhu.de/#/g/leanprover-community/nng4) ([source](https://github.com/leanprover-community/NNG4), Apache-2.0): set N; play it before you read its proofs
- [Lean](https://lean-lang.org/) · [elan](https://github.com/leanprover/elan), its version manager
- de Moura and Ullrich, [The Lean 4 Theorem Prover and Programming Language](https://doi.org/10.1007/978-3-030-79876-5_37), CADE 28 (2021)
- de Bruijn, [The mathematical language AUTOMATH, its usage, and some of its extensions](https://doi.org/10.1007/BFb0060623), Symposium on Automatic Demonstration (Versailles, December 1968), Lecture Notes in Mathematics 125 (1970)
- Howard, "The formulae-as-types notion of construction", in *To H. B. Curry: Essays on Combinatory Logic, Lambda Calculus and Formalism* (1980); written 1969
- Gonthier, [Formal Proof: The Four-Color Theorem](https://www.ams.org/notices/200811/tx081101382p.pdf), Notices of the AMS 55(11) (2008)
- Hales et al., [A formal proof of the Kepler conjecture](https://doi.org/10.1017/fmp.2017.1), Forum of Mathematics, Pi 5 (2017)
- [mlx-community/Qwen3-4B-Instruct-2507-4bit](https://huggingface.co/mlx-community/Qwen3-4B-Instruct-2507-4bit) · [mlx-lm](https://github.com/ml-explore/mlx-lm)

## Lab notes

### The laptop guard and the timings

**The laptop guard.** MLX has no memory cap, so the scripts only measure.
Every model run goes through `src/run_all.py`: one clock, kept in
[`results/runs/clock.json`](results/runs/clock.json), with a hard stop at
118 minutes; and one lock file, so that two model jobs never share this
Mac's GPU. Each run appends to its log as it goes and picks up from it.
The runs used 118.44 minutes of the 120 allowed, in two launches.
The second launch, from minute 60 to the end, peaked at 1.74 GB of process
memory and 4.86 GB of Metal memory. The first was stopped by a signal
(see "What changed from the plan") and so wrote no reading: its peak was
not measured. It ran the same batches of six as the second; the timing
probe before the runs, with batches of eight, had peaked at 2.01 and 4.81
GB. The pilot, of ten statements, gave its first reading 36 seconds after
the first model call ([`results/pilot.json`](results/pilot.json)).

| Step | Minutes, seed 0 | Minutes, seed 1 | Seed 1 over seed 0 |
|---|---|---|---|
| six samples, 72 statements | 9.09 | 17.18 | 1.89 |
| six tries with feedback | 10.95 | 22.08 | 2.02 |
| swarm-1 | 7.11 | 6.31 | 0.89 |
| swarm-4 | 4.22 | 5.4 | 1.28 |
| the judge on swarm-4's log | 1 | 1.15 | 1.15 |
| judge-4 and Lean's audit | 4.4 | 6.11 | 1.39 |
| swarm-2 | 4.64 | 6.6 | 1.42 |
| swarm-8 | 4.1 | 4 | 0.98 |
| noclaim-4 | 4.1 (cut) | not run |  |

The swarms and the judge are part 2's runs. Seed 1's steps are listed in seed 0's order; they ran in another, and its
sample arm holds one stop and restart of the script (see "What changed from
the plan").

Seed 0 had the machine to itself. Seed 1 did not: from about minute 46 other
jobs held every processor, with a load average of 14 to 48 on 10 cores
([`results/runs/machine_load.log`](results/runs/machine_load.log), read from
minute 56 on).
In seed 0 a reply took 1.2 s in a batch of six and a Lean check
0.8 s at the median, 5.2 s at most. In seed 1 a reply took
2.1 s and a check 1.7 s at the median, with 100 checks over
10 s. "What changed from the plan", below, says what that
did to the runs. Measured on an Apple M5 with 16 GB, MLX 0.32.4, mlx-lm
0.32.2, Lean 4.36.0.

### The attacks on the checker

[`tests/test_checker.py`](python/tests/test_checker.py) attacks each layer.
Through the screen: 58 blocks it must refuse and 14 ordinary proofs it must
let pass, and every word that starts a command in Lean 4.36's own table
must be on the screen's list. Around the screen, by handing text straight
to the runner: `sorry`, also with its warning switched off;
`native_decide`, which leaves an axiom of its own; an axiom added after
the proof; a second theorem of the same name in a namespace left open; an
axiom named `Evil.propext`; a forged axioms report printed before `#exit`;
a proof that never ends; a 2.4 GB array. Around both: writing a file in
the home folder, reading one, listing or deleting one, reading another
check's folder, starting a process or Lean itself, opening a socket,
sending a datagram, looking up a name. Each of those also runs once with
no sandbox profile, where it succeeds: the tests bite.

The review that found the known limit of section 3 also found words
the screen had let pass: `∎`, which closes a goal as `sorry` does (the warning
and the axioms list still caught it), and a few rare commands such as
`recall`. The screen now refuses every word that starts a command, and it
gives each block in the logs the answer it gave during the runs, so no
logged verdict changes.

### The expectations, scored

Written and committed before the runs
([`results/expectations.json`](results/expectations.json)); scored by
`src/analyse.py` into [`results/scored.json`](results/scored.json) on seeds
0 and 1: 7 met, 5 missed. This part's six are below: 4 met, 2 missed.
[Part 2's lab notes](PART-2.md#the-expectations-scored) hold the other six.

| | Expected, written before the runs | Measured | |
|---|---|---|---|
| E1 | One shot: statements proved by the first sample, mean of the two seeds, between 3 and 12 of 72. | 2.5 of 72 (by seed 2, 3; band 0 to 5.51) | **missed** |
| E2 | Six samples: statements proved by at least one of six, mean of seeds, between 8 and 22 of 72, and at least 1.5 times the one-shot count. | 3.5 of 72 (by seed 3, 4; band 0.5 to 7.5); 1.4 times the one-shot count | **missed** |
| E3 | Feedback against samples at equal budget: feedback minus samples, mean of seeds, is at most +4 statements. Lean's error message buys a small model no gain we can tell from noise. | feedback minus samples: +1.5 statements (band -1 to +5) | **met** |
| E4 | The floor wins: in each seed the six samples prove at least 35 statements fewer than the floor's 62. | the floor's 62 minus the six samples, by seed: [59, 58] | **met** |
| E5 | Beyond the floor: over both seeds and both model arms, the model proves at most 3 of the 10 statements the floor misses. | 0 of the 10: [] | **met** |
| E6 | At most 5% of the sample arm's replies are refused by the screen and at most 2% end in a timeout. | screened 0.4%, timeouts 0.7% of 864 replies | **met** |

### What changed from the plan

Before the expectations were written: the
pilot's timings put the first plan (eight samples, eight tries, three
seeds) over the time allowed, so both arms went to six and the seeds to
two; the reply cap went from 400 tokens to 192, since a reply that reaches
the cap is a loop and sets the time of its whole batch; and a batch went
from 8 prompts to 6 for memory. The expectations file records each.

After it, three things, with one cause: while seed 1 ran, other jobs took
the machine (see "The laptop guard and the timings" above). Two are here. The third, an
extra run that was cut short, is in [part 2's lab notes](PART-2.md#noclaim-4).

- **The order of seed 1.** Its sample arm was taking twice as long as seed 0's (17.2 minutes in the end, against 9.1), and at that pace the planned order could not end inside the cap. At minute 60, during that arm and before any other seed-1 result existed, we stopped the script and started it again on the same clock with the rest of seed 1 in a new order: swarm-4, the judge's two runs, swarm-8, swarm-1, swarm-2, and last the feedback arm. That arm costs the most and was the least likely to change a verdict: E3 fails only if, in seed 1, feedback proves at least seven statements more than six samples do, and in seed 0 it proved two more. The order changes no run's draws: each run's random seeds are fixed by its name. In the event the load cost less than it had threatened: every planned run of both seeds ended whole, the feedback arm last, at minute 114 of the 118.
- **Timeouts.** The checker stops Lean after 20 seconds of wall clock. No check of seed 0 took more than 5.2 s. In seed 1, with every processor taken, 44 checks were stopped at 20 s. We left the cap and the logs as they were, and when the runs were over gave each of those blocks to Lean again with 180 seconds ([`python/src/recheck.py`](python/src/recheck.py), [`results/timeouts.json`](results/timeouts.json)): every one is a plain error, which Lean reports in a second or two, and none was a proof. Six fell in seed 1's sample arm, where nothing reads Lean's answer but the count. The other 38 fell in seed 1's feedback arm, at its last two tries (24 of 67 fifth tries and 14 of 67 sixth), when the machine ran out of memory. A stopped fifth try cost the sixth its message: the model was shown "over 20 s" in place of what Lean would have said, and none of those 24 sixth tries passed. So for 34 statements seed 1's feedback arm had fewer than six informed tries. No stopped try was itself a proof. Whether one of those sixth tries would have passed with Lean's message in front of it, we cannot know; in both seeds every proof of that arm came by the third try.
