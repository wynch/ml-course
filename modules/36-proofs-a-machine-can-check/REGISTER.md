# Registering module 36

What the shared files need. The module itself touches none of them.

**Done** (commits `63b197e`, `935db2c`, and the review after them): the course
README, the READMEs of modules 24, 31 and 35, the map, `RESOURCES.md`,
`SETUP.md`, `OFFLINE.md` and the offline manifest; then the home page, the
two galleries, the reader and `scripts/check_offline.py`. The room in the
model house (`palace/`) is the proof house, through the greenhouse's back
door.

**Course README, track 9 table row:**

| 36 | [proofs-a-machine-can-check](modules/36-proofs-a-machine-can-check) | A **proof kernel** in Python, **Lean 4** by hand, then a local **Qwen3-4B** against the checker on 72 statements from two public lists: one try, six tries, six tries with Lean's error, against eleven one-line proofs with **no model**. A **swarm** of 1 to 8 agents on a 29-lemma **blueprint**, with Lean or the model as judge, and a **stock-and-flow model** tested against the runs. |

Reading order in track 9: 24, 25, 26, 35, **36**, 31. Mermaid: `M26 --> M35 --> M36 -.-> M31`, node `M36["36 · proofs a machine can check"]`.
Track text: "...lets a language model propose programs that a checker keeps or throws out, sets one against a proof kernel, alone and in a swarm, and learns a world model from pixels." Module 36 uses modules 22 (batched sampling on MLX) and 35 (a model's output run as untrusted code, in a sandbox).

**Next pointers:** module 35's README says module 31 is next; it should say 36. Module 36 already says it comes after 35 and that 31 is next.

**Explorable** (not built here; path `explorables/36-proofs-a-machine-can-check.html`, linked from the README). Data made for it, all described in `python/README.md`:
- `results/goal_states.json`: the goal state after each tactic of one induction proof, for a step-through;
- `results/lean_ladder.json`: every Lean file's messages, with the source line each points at;
- `results/kernel.json`: search against check;
- `results/analysis.json`: `experiment_2.runs[*].curve` (library size after each round, every run), `dynamics.by_k[*]` (the model's curve and the dice band), `experiment_2.by_lemma`, and the graph in `data/set_n.json` (`deps`). `dynamics.stock_flow` is 25 lines and ports to JavaScript as it stands, so the page can let the reader move k and the per-lemma rates.

**Quiz** (not built here; path `quizzes/36.html`, linked from the README).

**Map card chips** (from `results/analysis.json` unless said):
- **62 of 72** statements fall to eleven one-line proofs with no model (`floor.proved`)
- the model: **2.5** with one sample, **3.5** with six, **5** with six tries and Lean's error (`experiment_1.one_shot.mean`, `.samples.mean`, `.feedback.mean`; means of seeds 0 and 1)
- a swarm of 1 to 8 agents: **1 or 2 of 29** lemmas at every size (`experiment_2.by_k`)
- **6 of the 8** lemmas ready at the start were never proved, in **807** tries (`experiment_2.front`). The map carried the half time first (5 rounds with 1 agent, 1 with 8); the review took it off, because with one lemma in the library it is the claim board's arithmetic and not a speed-up (README, section 4)
- the model as judge: NO to all **28** right proofs, YES to **2** wrong ones (`experiment_2.judge_4.in_loop`)
- finding an 8-step proof: **1,427,524** terms tried; checking it: **2.58 µs** (`results/kernel.json`, `goals`)
- **7 of 12** expectations met (`results/scored.json`)

Signature figure: `modules/36-proofs-a-machine-can-check/figures/swarm.png` (predicted and measured curves for 1, 2, 4 and 8 agents). Second choice: `figures/blueprint.png`.

**Reader** (`course/scripts/build_reader.py`): `("36-proofs-a-machine-can-check", "Proofs a machine can check", "Lean proofs", "modules/36-proofs-a-machine-can-check/README.md", "acting", 90, "36-proofs-a-machine-can-check.html", "slate")`, after module 35's entry and before module 31's. The fifth field is the track's id in `TRACKS`, as in module 35's entry. (90 is our guess at reading minutes; module 35 has 75.) The `acting` line of `TRACKS` wants the same words as the map: "..., evolve programs with a language model and a checker, set one against a proof kernel, alone and in a swarm, and learn a world model from pixels." The comment above the list says modules 26-35 sit inside their tracks: now 26-36.

**Home page and galleries** (`course/index.html`, `explorables/index.html`, `quizzes/index.html`):
- counts after this module: 40 modules, 41 explorable pages in English, 40 quizzes; module 36's quiz has 10 questions;
- explorables gallery: a card after module 35's, pill `t9` "Module 36", file `36-proofs-a-machine-can-check`, title "Proofs a machine can check", link to `../quizzes/36.html`. Hook, as in the course README's table: "Step through a Lean proof tactic by tactic, predict what the model and the one-line proofs prove, then move the agents and the rates of the swarm's stock-and-flow model and watch the library fill.";
- quiz gallery: a card after module 35's, `href="36.html"`, `data-quiz="36"`, title "Proofs a machine can check". Hook, from the quiz page: "What a kernel checks, reading Lean, the module's two experiments, and the frontier."

**Offline manifest:**
- model `mlx-community/Qwen3-4B-Instruct-2507-4bit`, revision `50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b` (2.1 GB), the same pin as module 35; needed only to run sections 3 and 4 again;
- Lean: the `elan` binary and the toolchain `leanprover/lean4:v4.36.0` (in `~/.elan/toolchains/leanprover--lean4---v4.36.0`; the sizes stay in the module's Setup table only, by the owner's word). Core only: no Mathlib, no Lake fetch. `lean_check.py` never lets `elan` download: without the toolchain folder it reports Lean as absent;
- no dataset to fetch: the statements are committed in `data/`;
- tests: `uv run --offline --frozen pytest -q` in `modules/36-proofs-a-machine-can-check/python`. No model. Without Lean, or off macOS (no `sandbox-exec`), the Lean tests skip with the reason;
- Python packages: `mlx-lm==0.32.2`, `mlx==0.32.4`, `matplotlib`, `numpy`, `pytest`: module 35's list less `openevolve`.

**SETUP.md lines:**

```bash
brew install elan-init
elan toolchain install leanprover/lean4:v4.36.0
cd modules/36-proofs-a-machine-can-check/lean && lean --version   # Lean (version 4.36.0, ...)
```

`elan` is Lean's version manager (4.5.0 here). The toolchain is pinned by `modules/36-proofs-a-machine-can-check/lean/lean-toolchain`. Only module 36 needs it.

**RESOURCES:**
- *Theorem Proving in Lean 4*, https://lean-lang.org/theorem_proving_in_lean4/ (source https://github.com/leanprover/theorem_proving_in_lean4, Apache-2.0)
- The Natural Number Game, https://adam.math.hhu.de/#/g/leanprover-community/nng4 (source https://github.com/leanprover-community/NNG4, Apache-2.0)
- Lean, https://lean-lang.org/ ; elan, https://github.com/leanprover/elan
- de Moura and Ullrich, The Lean 4 Theorem Prover and Programming Language, CADE 28 (2021), doi 10.1007/978-3-030-79876-5_37
- de Bruijn, The mathematical language AUTOMATH, its usage, and some of its extensions, LNM 125 (1970), doi 10.1007/BFb0060623
- Gonthier, Formal Proof: The Four-Color Theorem, Notices of the AMS 55(11) (2008)
- Hales et al., A formal proof of the Kepler conjecture, Forum of Mathematics, Pi 5 (2017), doi 10.1017/fmp.2017.1
- Howard, The formulae-as-types notion of construction (1980)
- Avigad and Massot, *Mathematics in Lean*, https://leanprover-community.github.io/mathematics_in_lean/ : doing real maths with Mathlib
- Lean Language Reference, https://lean-lang.org/doc/reference/latest/ : the manual, with the kernel and external kernels
- leanblueprint, https://github.com/PatrickMassot/leanblueprint : the tool human projects use to draw a graph of lemmas and track what is proved
- Comparator, https://github.com/leanprover/comparator : checks that a proof proves the same statement as a challenge file, with allowed axioms only
- Hubert et al., Olympiad-level formal mathematical reasoning with reinforcement learning, Nature (2025), https://www.nature.com/articles/s41586-025-09833-y : AlphaProof
- Gloeckle et al., Automatic Textbook Formalization (2026), https://arxiv.org/abs/2604.03071 : a week-long swarm on one textbook, with its failures
- Rammal et al., Formalizing Mathematics at Scale (2026), https://arxiv.org/abs/2605.29955 : 26 books, a task graph, and a test of workers per task
- Chen et al., Prove2Me (2026), https://arxiv.org/abs/2608.28433 : an open platform where statements are fixed and humans check only the core
- Hales, What mathematicians should know about the Lean theorem prover (2026), https://terrytao.wordpress.com/2026/10/09/what-mathematicians-should-know-about-the-lean-theorem-proverquestions-of-reliability-and-ai/ : how far to trust "Lean accepted it"
- Ospanov et al., miniF2F-Lean Revisited (2025), https://arxiv.org/abs/2511.03108 : how often a benchmark's Lean statement is not the problem

**Shared `.gitignore`:** `course/.gitignore` ignores every `data/` folder. The module's own `.gitignore` re-includes its `data/` (`!data/`); nothing to change in the shared file.
