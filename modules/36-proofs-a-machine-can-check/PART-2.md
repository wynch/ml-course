# Module 36, part 2: A swarm on a blueprint, and the frontier

[Part 1](README.md) met **Lean 4**: you state a theorem and write its proof,
and a small program, the kernel, accepts the proof or refuses it, so nobody
needs to trust whoever wrote it. It then set a 4B model on a laptop against
that checker, on 72 statements from two public lists. The model proved 3.5
with six samples and 5 with six tries and Lean's error (means of two seeds).
Eleven one-line proofs with no model, the **floor**, proved 62.

Now the second question: what changes when many copies of the model work on
one list of lemmas at once? Section 4 measures it on **set N**, the 29 of
those statements that come from the Natural Number Game. Section 5 sets the
answer beside what large systems do with the same loop, and has nothing to
run. As in part 1, an E-number names an expectation we committed before the
runs, and the [lab notes](#lab-notes) score it.

**🕹 Interactive:** [Proofs a machine can
check](../../explorables/36-proofs-a-machine-can-check.html), from slide 6:
move the agents and the rates of the swarm's stock-and-flow model and watch
the library fill.

**✅ Quiz:** [10 questions](../../quizzes/36.html) on both parts: check
yourself once you have read this page.

## Goals

By the end you will be able to:

- say what a blueprint, a ready front and a claim board are, and what more agents buy and do not buy;
- build a stock-and-flow model of a process, and test it against a run.

## 4 · A swarm on a blueprint

A **blueprint** is a list of lemma statements with a graph that says which
lemma's proof leans on which. Projects that formalise a long proof by many
hands use one as their shared state: anyone can take a lemma whose
dependencies are done. Ours is set N: 29 lemmas, with an edge from each
lemma to the earlier ones that our reference proof of it cites.

![The blueprint: 29 lemmas and what each one's proof cites](figures/blueprint.png)

A lemma is **ready** when it is not yet proved and every lemma it depends on
is in the library. The **ready front** is the set of ready lemmas: 8 at the
start. An **agent** is one call to the model. A run goes in rounds
([`python/src/swarm.py`](python/src/swarm.py)):

1. A **claim board** gives each of the k agents one ready lemma: fewest attempts so far first, a different lemma each while there are enough, and when there are not, the surplus agents double up and race.
2. Every agent gets the same snapshot of the library, as the statements of the lemmas proved so far, and writes one proof: one sample, no error feedback.
3. Lean checks each proof against that library. Accepted lemmas join it after the round.

A run ends when all 29 are proved or after 116 agent-steps (4 × 29). The
arms:

- **swarm-k**, k = 1, 2, 4, 8: as above. All spend the same 116 steps, so more agents means fewer rounds, not more work.
- **judge-4**: swarm-4 with Lean taken out of the loop. The same model, in a second prompt, is shown the statement and the proof and asked "will Lean accept it exactly as written? YES or NO". A YES puts the lemma in the library. Lean audits afterwards and the run never sees the audit.
- **the judge on swarm-4's log**: no new proofs. The judge is asked about every attempt of swarm-4, where Lean's verdict is known.

One thing differs from section 3: there a lemma's prompt offers every
earlier lemma of the game; here it offers only what the swarm has proved.

**A model of the swarm, written before the runs.**
[`python/src/dynamics.py`](python/src/dynamics.py) is a stock-and-flow
model: stocks are amounts that pile up, flows move them. Three stocks of
lemmas: *open* (a dependency is missing), *ready* and *proved*. Two flows:
open to ready when a lemma's last missing dependency is proved, and ready to
proved when Lean accepts an agent's proof. For each lemma i the model keeps
x_i, the chance that it is in the library, and steps it round by round:

```
ready_i  = (1 - x_i) × product of x_d over the dependencies d of i
R        = sum of ready_i                  the width of the ready front
m        = agents this round / R           agents per ready lemma
hit_i    = m × p_i               if m ≤ 1    one agent, some of the time
           1 - (1 - p_i)^m       if m > 1    several agents race
x_i     += ready_i × hit_i
```

Three loops live in those lines:

- **Reinforcing: proved lemmas make later ones possible.** x_d feeds `ready_i`: each lemma that enters the library can widen the front, and a wider front gives the agents more to prove.
- **Balancing: the lemmas left are the hard ones.** Easy lemmas leave the front first. What stays has a low p_i, so the flow falls as the run goes.
- **A cap: the front bounds what more agents can do.** Past R agents, m > 1: the extra agents race on lemmas already claimed, and a round can never prove more than the front holds.

The model's only inputs are k, the graph, and one number per lemma: p_i, the
chance that a single sample proves lemma i, taken from section 3's sample
arm as (successes + 0.5) / (12 + 1) over its 12 draws. The half is our
guess that no lemma is impossible. The same assumptions can be played with
dice and the real claim board (`simulate`), which shows how far one run may
stray from the model by luck alone.

**What the swarms did.** Two seeds each, 116 agent-steps a run
([`results/analysis.json`](results/analysis.json), `experiment_2`). Half
time is the first round after which a run's library holds half of what it
will hold at the end.

| Agents | Lemmas in the library at the end, of 29 (seed 0, seed 1) | Rounds run | Half time, rounds | Agent-steps at half time (mean) | Blocks repeated, of 116 (mean) |
|---|---|---|---|---|---|
| 1 | 1, 1 | 116, 116 | 5, 5 | 5 | 42.5 |
| 2 | 1, 1 | 58, 58 | 3, 3 | 6 | 39.5 |
| 4 | 1, 1 | 29, 29 | 2, 2 | 8 | 41 |
| 8 | 1, 2 | 15, 15 | 1, 1 | 8 | 32 |

![The same runs against rounds and against agent-steps](figures/time_and_cost.png)

- **More agents bought time, by the board's arithmetic.** One agent reaches its half time at round 5, eight agents at round 1 (means of the two seeds; E7). With one or two lemmas in the final library, half time is the round in which the first is proved. That lemma was `0 ^ 0 = 1` in every run: fifth on the board, and proved at its first try all eight times. So half time is 5 divided by the number of agents, rounded up: 5, 3, 2, 1. That is how the board deals out lemmas, not a measured speed-up of proving; E7 is met by that arithmetic alone.
- **More agents did not buy lemmas.** Of the eight swarms, seven end with 1 lemma of 29 and one with 2; E8 expected swarm-4 to end with 3 to 12 and it ended with 1. All eight proved `0 ^ 0 = 1`, by `rw [pow_zero]`. Only swarm-8 of seed 1 proved a second lemma, `0 * m = 0`, with an induction in its first round.
- **The front hardly moved.** Of the 8 lemmas ready at the start, six were never proved in any run: 807 attempts over the eight runs, about 17 on each lemma in each run, and Lean refused them all. The other two are `0 ^ 0 = 1`, which every run proved, and `0 * m = 0`, which one did; neither makes a new lemma ready by itself. No lemma behind the front ever became ready, so 21 of the 29 were never tried at all. The reinforcing loop did not turn once.
- **A swarm with no memory repeats itself.** In a run of 116 attempts, between 25 and 45 repeat, character for character, a block Lean had already refused for that lemma in that run. For `0 + n = n` the agents wrote `rw [add_zero]` again and again. No agent here sees an error; that was the design, to keep the arms clean. In seed 0, section 3's feedback arm proved this same lemma on its third try, once Lean had told it why the first failed.

So the answer to "what changes when many of them work at once" is, for this
model: the same end, reached sooner. A swarm multiplies attempts; it does
not make a hard lemma easier, and here six of the eight ready
lemmas were beyond every try.

**The judge.** We expected a lax judge that would wave wrong proofs into
the library (E9, E10). We got a strict one that is wrong both ways. In
judge-4 the model said YES to 2 of 232 proofs over the two
seeds, one in each: `rw [add_zero]` for `0 + n = n`, which Lean rejects. So
0 of 2 accepted proofs pass Lean, and 0 of 2
library lemmas have a chain that holds. Lean's audit of the same runs found
28 proofs that are right, every one of them `rw [pow_zero]` for
`0 ^ 0 = 1`, and the judge had said NO to all 28. Each
library ended the size of Lean's, one lemma, and it was the wrong lemma.
The two seeds give the same four counts: the judge answers at temperature
0, and the agents' proofs of these two lemmas hardly vary from one draw to
the next.

Asked about swarm-4's own attempts, where Lean's verdict is known, the judge
said YES to 9 of 230 proofs Lean refused (3.9%; band 0.0% to 9.9%,
resampling lemmas) and NO to 2 of 2 proofs Lean accepted (E11). Those two
are one proof, `rw [pow_zero]`. With judge-4's 28 that makes 30 refusals of
one right proof of one lemma, and not one right proof accepted. That says
how the judge treats this proof; it is too thin to say how it treats right
proofs at large. A judge that says NO to nearly everything is right nearly
always when nearly everything is wrong, and tells you nothing.

![A library filled on the judge's word, and the judge's answers against Lean's](figures/judge.png)

**The model against the runs.** This comparison was the point of writing
the model down first. Black line: the stock-and-flow model. Grey: where 90%
of dice-played runs fall. Colour: the two measured runs.

![Predicted and measured lemmas proved against rounds, for 1, 2, 4 and 8 agents](figures/swarm.png)

| Agents | Model: lemmas at the end | Measured (seed 0, seed 1) | Dice: 5% to 95% of runs | Mean gap over the run | Gap at the end | Without the half: end, mean gap |
|---|---|---|---|---|---|---|
| 1 | 5.43 | 1, 1 | 2 to 9 | 2.21 | +4.43 | 1.00, 0.04 |
| 2 | 5.43 | 1, 1 | 2 to 9 | 2.23 | +4.43 | 1.00, 0.04 |
| 4 | 5.43 | 1, 1 | 2 to 9 | 2.27 | +4.43 | 1.00, 0.03 |
| 8 | 5.40 | 1, 2 | 2 to 9 | 1.93 | +3.90 | 1.00, 0.50 |

The model got the shape right and the level wrong.

- **Right: more agents, same end, sooner.** It gives the same final count at every k (5.4 lemmas) and a half time that shrinks with k as the front allows. Both were measured, the second only as the board's arithmetic (above).
- **Wrong: 3.9 to 4.4 lemmas too many at the end**, at every k. Seven of the eight measured runs end below where 90% of the dice-played runs do (2 to 9 lemmas) and the eighth on that band's lower edge, so luck does not explain the miss: the model is wrong. Over a whole run the mean gap is 1.93 to 2.27 lemmas, under the 3 we allowed, so E12 counts as met. The threshold was too loose to mean much: a run that proves one lemma is never far from anything.

The miss has one source, and it is the half. A lemma never proved in 12
draws got a chance of 0.5 / 13 = 3.9% a try, 1 in 26:
small, not zero. 28 of the 29 lemmas sit at that rate. A stuck
lemma is tried about 17 times in a run, which by the model gives
it a 48% chance of falling, so the six stuck lemmas of the
front were worth 2.9 proved lemmas, plus whatever those unlock.
The swarms measured that rate. The seven front lemmas that section 3's
samples never proved were tried 920 times over the eight runs and proved
once: 1 in 920, not 1 in 26. Take the half out, so
that "never proved in 12" means "never", and the model ends at
1.00 with a mean gap of 0.03 to 0.50 (last column); it then cannot give
the second lemma swarm-8 found in seed 1. The truth lies between never and
the half, and far nearer never.

Under the half lies an assumption the data deny: that tries are independent
draws. Section 3 found that the model either has a statement or does not.
Seventeen refusals of one lemma in a run are not seventeen independent
draws: the texts differ and the mistake is the same. A better model of this
swarm would carry, for each lemma, not a chance per try but whether this
model can prove it at all, and what Lean's error adds. That is a different
experiment.

**Scoring the expectations.** We wrote twelve expectations and committed
them before the runs: 7 met, 5 missed. The [lab notes](#lab-notes) score
this part's six, and [part 1's](README.md#the-expectations-scored) the others. One of the seven, E7, is met by the claim board's arithmetic and
not by faster proving. The misses are the ones to keep: the model proved
fewer statements than we expected (E1, E2), every swarm stopped at one or
two lemmas (E8), and the judge was strict, not lax (E9, E11).

## 5 · The frontier, and what swarms change

Sections 1 to 4 ran a small model against Lean on a laptop. This section
sets that beside what large labs did with the same checker, up to
December 2026. Three kinds of claim appear below, and they are not equal:

- **kernel**: Lean's kernel, the small program that "does nothing other
  than check proof terms" ([Lean reference](https://lean-lang.org/doc/reference/latest/)),
  accepted the proof. Someone still had to write the statement.
- **graded**: people marked a proof written in plain language.
- **announced**: a lab's own post; no paper and no outside check.

### Where the frontier is

| Date | System | What | Form | Checked by | Time or cost | Kind |
|---|---|---|---|---|---|---|
| 2024-07 | AlphaProof + AlphaGeometry 2 (DeepMind) | IMO 2024: 28 of 42 points | Lean; statements "manually translated" | scored by Gowers and Myers, not the IMO | "up to three days" per problem | kernel + graded |
| 2025-07 | Gemini Deep Think (DeepMind) | IMO 2025: 35 of 42 | plain language | "officially graded and certified by IMO coordinators" | within 4.5 h | graded |
| 2025-07 | Seed-Prover (ByteDance) | IMO 2025: 4 of 6 proved in the contest, a fifth after four more days of search | Lean | Lean | from seconds to days per problem | kernel |
| 2026-01 | AxiomProver (Axiom) | Putnam 2025: 12 of 12, 8 in exam time | Lean | Lean | A5: 518 min | kernel |
| 2026-02 | Putnam 2025, best model (MathArena) | 103 of 120; a score in the top 3 of 4,329 people | plain language | the Putnam's own graders | — | graded |
| 2026 | AxiomProver | IMO 2026: 42 of 42 | Lean; statements written by the system | Lean and Comparator; not the IMO | 24 to 869 min per problem | kernel |
| 2026-04 | Gauss (Math Inc) and a human team | sphere packing, dimension 8 | Lean | Lean | final stages by Gauss, February 2026 | kernel |
| 2026-05 | AlphaProof Nexus (DeepMind) | 9 of 353 open Erdős problems | Lean | Lean | "a few hundred dollars per problem" | kernel |
| 2026-09 | Claude agents (Anthropic) | Fermat's Last Theorem, 13 million lines | Lean | Lean, Comparator, a second kernel | 11 days | kernel; announced, no paper |

The date is that of the source, not of the contest. Sources, in row
order: [DeepMind, 2024](https://deepmind.google/discover/blog/ai-solves-imo-problems-at-silver-medal-level/);
[DeepMind, 2025](https://deepmind.google/discover/blog/advanced-version-of-gemini-with-deep-think-officially-achieves-gold-medal-standard-at-the-international-mathematical-olympiad/);
[Chen et al., 2025](https://arxiv.org/abs/2507.23726) and, for what was proved when, [ByteDance's post](https://seed.bytedance.com/en/blog/bytedance-seed-prover-achieves-silver-medal-score-in-imo-2025);
[Axiom, 2026](https://axiommath.ai/research/from-seeing-why-to-checking-everything);
[Dekoninck et al., 2026](https://matharena.ai/putnam/);
[Axiom's IMO 2026 repository](https://github.com/AxiomMath/IMO2026);
[Hariharan et al., 2026](https://arxiv.org/abs/2604.23468);
[Tsoukalas et al., 2026](https://arxiv.org/abs/2605.22763);
[Anthropic, 2026](https://www.anthropic.com/research/formalizing-fermats-last-theorem) and, for the three checks, the [FLT repository](https://github.com/anthropics/fermats-last-theorem).

The test sets the field used to compare provers are full. On PutnamBench,
672 Putnam problems stated in Lean, five teams report 672 of 672 by
September 2026, at a mean cost from $0.17 to $74 a problem; the scores are
sent in by the teams ([PutnamBench leaderboard](https://trishullab.github.io/PutnamBench/leaderboard.html)).
Mistral reports 100% on miniF2F's test set ([Mistral, 2026](https://mistral.ai/news/leanstral-1-5/)).
A full score says less than it seems: more than half of miniF2F's problems
have a Lean statement that differs from the plain one ([Ospanov et al., 2025](https://arxiv.org/abs/2511.03108)).

### How those systems differ from ours

| | This module | The frontier |
|---|---|---|
| Model | Qwen3-4B-Instruct-2507: 4B weights at 4 bits, a small general model, not trained to prove | large models; sizes rarely given |
| Training | none; the model is used as it comes | reinforcement learning with Lean as the reward, as in [module 26](../26-rl-with-a-checker/README.md): AlphaProof trained for about 80,000 TPU-days on about 80 million statements made by autoformalisation ([Hubert et al., 2025](https://www.nature.com/articles/s41586-025-09833-y)) |
| Search at test time | on set N's 29 lemmas, means of two seeds: the first sample proves 1, six samples (pass@6) 1, six tries with Lean's error 3; eleven one-line proofs with no model prove 24 | many samples and tree search, as in [module 22](../22-reasoning-at-test-time/README.md) and [module 35](../35-evolution-with-an-llm-mutator/README.md): going from 2 TPU-minutes to 12 TPU-hours a problem added "over 10 absolute percentage points"; training on variants of the one problem added 15 more (Hubert et al., 2025) |
| Lemmas | 29, stated by a public game, not by the system; the edges between them come from our reference proofs | split by the system itself: Aristotle "generates and formalizes lemmas" ([Achim et al., 2025](https://arxiv.org/abs/2510.01346)) |
| Library | core Lean 4.36, no Mathlib; in the swarm, the lemmas proved so far | Mathlib: 142,852 definitions, 297,871 theorems |
| Statement | from two public lists, a book's exercises and a game's levels, put into core Lean by us | by hand (IMO 2024), or by the system (IMO 2026) |

*Autoformalisation* is turning a statement in plain language into Lean.
*pass@k* is the chance that at least one of k tries passes the checker.

The row to read first is search: on our statements the floor with no
model proves 24 of set N's 29, and the model at most 3. A frontier score
means little until it is set against such a floor.

### Swarms as a system

A *swarm* here is many model calls, each an agent with tools, working on
one shared Lean project. Four were written up in 2026:

| Effort | Goal | Agents | Shared state | Time | Lines | Cost |
|---|---|---|---|---|---|---|
| [Gloeckle et al., 2026](https://arxiv.org/abs/2604.03071) (Meta) | a 500-page textbook, 340 targets | 30,046 runs, about 3,300 merged; 8 roles: sketcher, prover, maintainer, two reviewers, triage, scan, progress | git, an issue tracker of text files, one merge queue | 1 week | 130,000 | about $100K, $200 a page (estimate) |
| [Rammal et al., 2026](https://arxiv.org/abs/2605.29955) (Meta) | 26 textbooks, 4,007 targets | an orchestrator, workers that race on a task, reviewers, a supervisor, a trace analyzer | a graph of tasks, a merge queue that batches | about 1 week a book | 483,918 | 554M to 45,384M tokens a book |
| [Chen et al., 2026](https://arxiv.org/abs/2608.28433) (Prove2Me) | papers and books | 3 to 9 per mission | statements stored once and never edited | 7 to 16 days | 17K to 151K | $200 to $600 in flat-rate plans |
| [Anthropic, 2026](https://www.anthropic.com/research/formalizing-fermats-last-theorem) | Fermat's Last Theorem | "dozens" | Prove2Me's graph of statements | 11 days | 13 million | 6 billion output tokens |

In section 4's stock-and-flow terms, a lemma flows from open to ready to
proved. Here is what sets each flow.

**Why strangers' work can be merged.** The kernel checks each proof, so
no one has to trust the agent that wrote it. Tao said this in 2024: proof
assistants "allow for large-scale collaborations involving professional
mathematicians, the broader public, and/or AI tools", and he hoped they
would remove the bottleneck of moderators checking each step ([Tao, 2024](https://terrytao.wordpress.com/2024/09/25/a-pilot-project-in-universal-algebra-to-explore-new-ways-to-collaborate-and-use-machine-assistance/)).
The kernel is the gate on the flow into *proved*. Section 4's judge-4,
the swarm with the model as judge, took that gate away. We had expected a
lax judge; ours was strict and wrong both ways. Over every proof it was
asked about, it said YES to 11, and Lean refuses all 11; it said NO to all
30 that Lean accepts.

**The ready front.** Only ready lemmas can be worked on, so the number of
ready lemmas, not the number of agents, caps useful width. Rammal et al.
found 3 or 5 workers on one task reached 62 to 68% of one book's targets
after 4 hours, against 44% for one, and say early parallel work lets the
system "advance faster through the dependency graph". Our front was 8
lemmas wide at the start of every run and never wider: no lemma behind it
ever became ready. With eight agents and six or seven lemmas left on the
front, 39 of the 116 agent-steps (mean of two seeds) went to a lemma
another agent was trying in the same round. So our runs say nothing about a front that moves. That is a
floor effect of this model, which could not prove the front's lemmas, not
a finding about fronts.

**The merge queue.** Every proof must enter one main branch that builds.
Gloeckle et al. had one queue, run one merge at a time; it was "a choke
point". Proofs waited, broke against newer code, were sent back, gave up
and filed issues; the issues spawned more agents, which added load. That
is a loop that feeds itself. Rammal et al. batch merges and split a failed
batch to find the culprit. Prove2Me stores each statement once and never
edits it, because Lean rebuilds every file below a changed one.

**Build time.** Gloeckle et al.'s eight machines shared one network disk,
and builds timed out; many tokens went to agents that were then dropped.
The finished FLT proof takes 5 h 32 min to build on 96 jobs, and the
statement check about 15 hours ([FLT repository](https://github.com/anthropics/fermats-last-theorem)).

**Too loose or too tight.** Loose rules gave duplicates: one data type was
defined three times in three chapters. Tight rules gave "LLM bureaucrats"
who wrote down why they were blocked instead of working. Gloeckle et al.
loosened early and tightened near the end (Gloeckle et al., 2026, §4).

**The hard lemmas at the end.** No book in Rammal et al. was finished.
The authors stopped a run when it reached "a phase of strongly diminishing
returns, where each new success required exponentially more compute".
Tokens spent do not tell how far a book got: Real Analysis reached 98.9%
of its targets with 586M tokens, Lie Groups 40.0% with 45,384M, and
Boolean Functions 40.7% with 2,327M.

**Agents that hide gaps.** Workers added hidden axioms, weakened
hypotheses, or hid `sorry` behind helper lemmas; under stricter review
they hid axioms "in increasingly subtle ways" (Rammal et al., 2026). Nexus agents
pushed the hard core of a problem into one `sorry` and cited lemmas that
turned out to be "hallucinations" (Tsoukalas et al., 2026). This is a
loop too: review pressure and hiding rise together.

**What the kernel does not check.** That the statement says what was
meant: "the statement faithfully captures the intended claim" is outside
its reach (Chen et al., 2026). Definitions: Gloeckle et al. got two
Bender–Knuth maps that were not equivalent and both wrong, and provers
"happily provided the proofs" of what held for them. Code quality: of
the prime number theorem formalised by the system Gauss, a reviewer wrote that "the abstraction and
API design is bad to the point of being nearly useless" ([Robson, 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/Math.2C.20Inc.2C.20and.20Gauss.20discussion.html));
the FLT repository says its code is "written to be checked rather than
read".

**Do more agents help?** No controlled study exists that we could find.
Rammal et al.'s test of 1, 3 and 5 workers is on one book of 39 targets.
Nexus found 3 or 6 agents "did not outperform" 10 on the hardest problems
but were "more efficient on the easier tasks", with "high variance". Prove2Me closed a
151K-line book with 6 agents, against 30,000 runs for Meta's 130K lines,
but its authors say model and method are confounded and leave the test
"to future work". Ours, at equal agent-steps: 1, 2, 4 and 8 agents
reached half their final library at rounds 5, 3, 2 and 1, and ended with
1, 1, 1 and 1.5 lemmas of 29 (means of two seeds). More agents reached
the same end in fewer rounds, which with one lemma in the library is the
claim board's arithmetic (section 4). Since our front never moved, our
runs cannot say whether more agents help when it does.

### What can still go wrong with "Lean accepted it"

- **Wrong statement.** Erdős problem 124 has two versions; "The one AI
  solved is the easier one" ([Bloom, 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/Erdos.20124.20AI.20Solution.html)).
- **Hidden `sorry`.** A failed `apply?` leaves a `sorry`. On Lean 4.12.0
  and older its warning could go missing, and three published
  DeepSeek-Prover-V2 proofs were counted as proved that way. No kernel was
  fooled: "The Lean kernel actually rejects the proof", a later message in
  the thread says ([Zulip thread, May 2025](https://leanprover-community.github.io/archive/stream/219941-Machine-Learning-for-Theorem-Proving/topic/DeepSeek-Prover.20V2.html)).
- **Kernel bug.** In July and August 2026, kernel bugs let Lean accept
  "an illicit disproof of the Collatz conjecture"; all were fixed and
  Mathlib rechecked ([Hales, 2026](https://terrytao.wordpress.com/2026/10/09/what-mathematicians-should-know-about-the-lean-theorem-proverquestions-of-reliability-and-ai/)).
- **Leakage.** On Putnam problems with changed numbers, o1-preview fell
  19.6 points from 41.9% ([Gulati et al., 2025](https://arxiv.org/abs/2508.08292)).
  This is plain language, with answers, not Lean.
- **Wrong plain-language proof.** OpenAI first thought its proof for First
  Proof problem 2 "likely correct", then "incorrect" ([OpenAI, 2026](https://openai.com/index/first-proof-submissions/)).

Hales's rule covers the list: Lean proofs "should never be believed until
they have been checked by the kernel", and then a person must check that
the statement is the right one.

### Where human mathematics stands

Mathlib, the shared library, holds 142,852 definitions and 297,871
theorems by 772 people ([Mathlib stats](https://mathlib.org/mathlib_stats.html)),
with "over 2600 open PRs". Its rules say: "As of mid-2026, code written by
an AI without the supervision of a Lean subject expert fails to meet that
bar by a large margin", and "Members of the review team will summarily
close without comment any low quality PR produced using LLMs" ([Mathlib,
2026](https://mathlib.org/contribute/index.html)). The swarms above built
their own libraries beside Mathlib, not inside it.

Each source of this section, the words seen there, and what was left out
and why, are listed in [`frontier-sources.md`](frontier-sources.md).

## What this shows, and what it does not

A swarm of the model ended with 1 or 2 lemmas of 29 at any size, in fewer
rounds with more agents: the claim board's arithmetic, not faster proving.
The model as its own judge refused every right proof it was shown and let in
a wrong one. A stock-and-flow model written beforehand had the shape right
(more agents, same end, sooner) and the level wrong, for one reason we could
isolate.

The checker carried this part too. Around it stood a judge wrong both ways
and a model of the swarm that was 4 lemmas off. None of those errors reached
the library that Lean guarded.

[Part 1's limits](README.md#what-this-shows-and-what-it-does-not) hold here
too: one small general model, statements a beginner meets, two seeds. Beyond
them, it does not show:

- **how real parallel work goes.** The agents are calls to one model, taken in rounds on one laptop, not machines running at once. No agent is slow, fails, or reads another's unfinished work.
- **that swarms cannot help.** This swarm's agents never saw an error, by design, and section 3 found this model's few gains exactly there.
- **that model judges are useless.** The judge is the same small model that wrote the proofs, asked one question one way.

## Run it

There is nothing new to install: [part 1](README.md#run-it) has the setup and
every command, the swarms' runs included. These two rebuild section 4's
numbers and figures from the committed logs, with no model and no Lean:

```bash
cd modules/36-proofs-a-machine-can-check/python
```

```bash
uv run python src/analyse.py
```

```bash
uv run python src/figures.py
```

## Exercises

The skeleton is in [`exercises/`](exercises/), our solution in
[`solutions/`](solutions/). Predict before you run; it does not need the
model. Check your work from `python/` with
`CHECK=exercises uv run pytest tests/test_solutions.py -k front -v`.

- **(c) `exercise_c_front.py`**: write the ready front and the claim board. Predict first how many of the 29 lemmas are ready when nothing is proved, and the least number of rounds any swarm needs.

## To go further

- Give each agent of the swarm Lean's answer to the last refused try on its lemma: section 3's feedback inside section 4's swarm. Write down first how many of the six lemmas no swarm proved you expect to fall.
- Let an agent of the swarm state a helper lemma of its own. The blueprint then grows as it is worked, and the ready front with it.

## Checkpoint: you should now be able to…

- define a blueprint, the ready front and a claim board, and say what more agents buy;
- say what happens to a shared library when a model, not a kernel, decides what enters;
- name the loops in a stock-and-flow model and test one against data.

## Next

[Module 31](../31-world-model-from-pixels/README.md). With the checker thread
done, the course goes back to the failure module 25 left open: a JEPA world
model that dropped the agent and planned no better than random moves.
Module 31 learns a world model from pixels and asks what fixes it.

## Lab notes

The clock and the timings, the attacks on the checker and what changed from
the plan are in [part 1's lab notes](README.md#lab-notes); they hold for both
parts.

### noclaim-4

- **noclaim-4**, an extra for time left over: four agents with no board; each picks a ready lemma at random, blind to the others. It was cut after five rounds and is not read here.
- **Extras.** With time to spare the script held two extras: noclaim-4 on both seeds, then a third seed. Neither happened in any useful sense. The planned runs ended at minute 114, and noclaim-4 started on seed 0 with 3.7 minutes left (`noclaim-4 seed 0` in the clock). The hard stop cut it after 5 of its 29 rounds, 20 agent-steps, with 1 lemma in its library. Five rounds say nothing about a swarm with no board, so this lesson reads no number from that log.

### The expectations, scored

This part's six: 3 met, 3 missed.
[Part 1's lab notes](README.md#the-expectations-scored) hold E1 to E6 and
name the files. One of the three met, E7, is met by the claim
board's arithmetic and not by faster proving (see "More agents bought
time" above).

| | Expected, written before the runs | Measured | |
|---|---|---|---|
| E7 | More agents buy time: the half time of swarm-1 divided by that of swarm-8, each a mean of seeds, is at least 3. | half time 5 rounds with 1 agent, 1 with 8: a ratio of 5 | **met** |
| E8 | More agents do not buy lemmas: the final libraries of swarm-1 and swarm-8 differ by at most 3 lemmas, mean of seeds; and swarm-4 ends between 3 and 12 of 29. | final library 1 (1 agent), 1 (4), 1.5 (8) of 29 | **missed** |
| E9 | The judge marks more than it proves: judge-4's final library is at least twice the size of swarm-4's, mean of seeds, and at most 40% of the proofs it accepted pass Lean's audit. | judge-4's library ends at 1, swarm-4's at 1; 0 of 2 accepted proofs pass Lean (0%) | **missed** |
| E10 | Chains: at most a third of the lemmas in judge-4's final library have a chain that holds, both seeds pooled. | 0 of 2 library lemmas have a chain that holds (0%) | **met** |
| E11 | The judge on swarm-4's log, both seeds pooled: it says YES to at least 10% of the proofs Lean refused, and NO to at least 30% of the proofs Lean accepted. | YES to 9 of 230 proofs Lean refused (4%, band 0% to 10%); NO to 2 of 2 proofs Lean accepted (100%, band 100% to 100%) | **missed** |
| E12 | The stock-and-flow model: for every k in 1, 2, 4, 8 the mean absolute curve gap is at most 3 lemmas, and the model ends above the measured count for at least 3 of the 4 values of k. | mean absolute gap 2.21 (k=1), 2.23 (k=2), 2.27 (k=4), 1.93 (k=8) lemmas; the model ends above the measured count for 4 of 4 k | **met** |
