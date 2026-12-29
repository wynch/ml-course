# Module 36: code, logs and results

Written for whoever builds the explorable or the quiz from this module's
data. Everything below is read from files; no script here needs to be run
again to use them.

```bash
uv sync
uv run pytest
```

The tests check the reference solutions; `CHECK=exercises` checks your files
in `../exercises/` instead.

## Scripts (`src/`)

| Script | What it does | Needs |
|---|---|---|
| `kernel.py` | Section 1's proof checker: propositions, proof terms, `check(context, term)`; `well_formed` tests what `check` takes on trust | nothing |
| `search.py` | Brute-force proof search by size, timed against one check; writes `results/kernel.json` | 2 minutes, 4 GB |
| `lean_ladder.py` | Compiles `lean/*.lean` and the Lean exercise; writes `results/lean_ladder.json` and `results/goal_states.json` | Lean |
| `lean_check.py` | The checker: screen, file assembly, `sandbox-exec`, verdict. `check(problem, candidate)` returns a status | Lean, macOS |
| `statements.py` | Loads `data/set_p.json`, `data/set_n.json`; builds the Lean file around a statement | nothing |
| `prompt.py` | Every prompt (`prove`, `retry`, `judge`), the sampling settings, `extract` (reply to tactic block) | nothing |
| `model.py` | Loads the MLX model; `generate(prompts, seed)` in batches of 6 | the model |
| `prove.py` | Experiment 1: `floor`, `pilot`, and the `sample` and `feedback` arms | Lean; the model except for `floor` |
| `swarm.py` | Experiment 2: `swarm-k`, `judge-k`, `noclaim-k`, the audit, the judge's pass over a log | Lean, the model |
| `run_all.py` | The official runs under one clock and the GPU lock; picks up from its logs | Lean, the model |
| `progress.py` | Prints a table from the logs at any time | nothing |
| `dynamics.py` | The stock-and-flow model (`stock_flow`), the same played with dice (`simulate`), `curve_gap` | nothing |
| `recheck.py` | Gives every block the runs logged as a timeout to Lean again, with 180 seconds; writes `results/timeouts.json` | Lean |
| `analyse.py` | Logs to `results/analysis.json` and `results/scored.json` | nothing, 10 seconds |
| `figures.py` | `results/*.json` to `figures/*.png` | nothing |

## Data (`data/`)

- `set_p.json`: source, commit, licence, what was dropped, and `statements`, 43 rows: `id` (`P01`..`P43`), `chapter`, `group`, `binders`, `statement`, `open_classical` (bool), and sometimes `allowed_axioms`, `note`.
- `set_n.json`: the same header, and `lemmas`, 29 rows: `id` (`N01`..`N29`), `name` (the lemma's name in the game), `world`, `level`, `binders`, `statement`, `deps` (names of the earlier lemmas the reference proof cites: the blueprint's edges).
- `reference_proofs.json`: `{"proofs": {id: tactic block}}`. Never shown to the model.
- `mynat.lean`: the hand-made naturals every set-N file starts with.
- `SOURCES.md`: where the lists come from, their licences, what was dropped.

## Run logs (`results/runs/*.jsonl`)

One JSON object per line, appended as it happens.

**`floor.jsonl`, `sample_s<seed>.jsonl`, `feedback_s<seed>.jsonl`, `pilot.jsonl`, `probe.jsonl`**: one row per attempt.

| Field | Meaning |
|---|---|
| `exp` | `floor`, `sample`, `feedback`, `pilot`, `probe` |
| `seed` | absent for the floor |
| `statement` | `P..` or `N..` |
| `k` | which attempt on this statement, from 0: the floor's k-th one-liner, the k-th sample, the k-th try |
| `prompt_id` | first 12 hex digits of the SHA-256 of the prompt (null for the floor) |
| `reply` | the model's whole reply |
| `block` | the tactic block Lean was given (comments cut), or null if the reply held none |
| `status` | `proved`, `error`, `screened`, `timeout`, `sorry`, `axioms` |
| `message` | Lean's first error, or the reason for the status |
| `error_line` | line of that error inside the block, from 1 |
| `axioms` | what `#print axioms` listed, when Lean got that far |
| `tokens`, `cut` | reply length; `cut` is true when it reached the 192-token cap |
| `gen_seconds` | the batch's time divided by its size |
| `check_seconds` | Lean's wall time for this check |
| `wall` | Unix time when the row was written |

In `sample_s*` the six rows of a statement are six independent samples of one
prompt; `k == 0` is the one-shot arm. In `feedback_s*` row `k` saw row
`k - 1`'s block and Lean's message, and a statement stops at its first
`proved`.

**`swarm-<k>_s<seed>.jsonl`, `noclaim-4_s<seed>.jsonl`**: one row per
agent-step, the same fields with `statement` replaced by:

| Field | Meaning |
|---|---|
| `arm`, `k`, `seed` | `k` is the number of agents here |
| `round` | from 0; all rows of a round were written together |
| `agent` | 0..k-1 |
| `lemma` | the lemma this agent was given |
| `library` | ids in the library when the round began (what the prompt offered) |
| `ready` | width of the ready front when the round began |
| `accepted` | true if this proof put the lemma in the library (Lean said `proved` and no agent before it in the round had already proved the same lemma) |
| `lean_in_loop` | true |

**`judge-4_s<seed>.jsonl`**: the same, with `status` and `message` null,
`lean_in_loop` false, and `judge` (`YES`/`NO`), `judge_reply`,
`judge_seconds`. `accepted` is the judge's YES. Lean's view is in
**`judge-4_s<seed>.audit.jsonl`**: `round`, `agent`, `lemma`, `judge`,
`accepted`, `lean_status`, `lean_message`, each proof checked against the
library its agent saw, with every library lemma taken as true.

**`judgelog_swarm-4_s<seed>.jsonl`**: the judge asked about every attempt of
`swarm-4`: `round`, `agent`, `lemma`, `lean_status` (what Lean had said),
`judge`, `judge_reply`.

**`clock.json`**: `start_wall`, `hard_minutes`, `starts`, `steps` (`step`,
`seed`, `complete`, `minutes`, `clock_minutes_at_end`), `guards` (peak
memory, model settings, calls), `minutes_used`. The script was stopped once,
during seed 1's sample arm, and started again: that step's `minutes` counts
only the second launch, so use `analysis.json`'s `clock.steps[*].span_minutes`
(end of the step before to end of this one). `run_all.log` is the script's
printed output; 4,551 of its lines, near the end, are macOS's
(`MallocStackLogging: can't turn off...`), written into the script's output
when the machine ran short of memory, and are not the script's.
`machine_load.log` has the machine's load average, one line a minute, from
minute 62 of the clock.

## Results (`results/*.json`)

- `kernel.json`: `goals`: `goal`, `formulas_in_goal`, `found`, `proof_steps`, `candidates_tried`, `search_seconds`, `check_seconds`, `search_over_check`, `proof` (or `sizes_finished` when not found); `time_cap_seconds`, `check_repeats`, `guard`.
- `lean_ladder.json`: `lean` (version string), `files[name]`: `exit`, `seconds`, `messages` (`line`, `severity`, `text`, `source`: the source line the message points at).
- `goal_states.json`: `steps`: `line`, `tactic`, `statement`, `state` (the goal state after that tactic; `"no goals"` when it closed its case; null where the cases follow). Made for a step-through.
- `pilot.json`: the pilot's timings and its guard, with the timing probe under `probe`.
- `expectations.json`: written before the runs: `written`, `seen_before_writing`, `budget`, `stop_rules`, `sampling`, `floor_list`, `measures`, `expectations` (`E1`..`E12`: `expect`, `smallest_gap`).
- `scored.json`: `verdicts[E..]`: `expect`, `verdict` (`met`/`missed`), `measured` (one line of text), `seeds` (the scored seeds the verdict rests on), `both_seeds`.
- `timeouts.json`: `rows`: one per check the runs stopped at 20 seconds (`run`, `id`, where in the run, `block`, `now`: Lean's status with 180 seconds); `now` and `by_run` count them; `proved_now` lists those Lean accepts.
- `analysis.json`, the main file:
  - `floor`: `proved`, `by_set`, `missed`, `first_tactic` (which one-liner proved each statement first), `grind_alone`.
  - `experiment_1`: for each of `one_shot`, `samples`, `feedback`: `by_seed[seed]` (`proved`, `P`, `N`, `ids`), `mean` over seeds 0 and 1, `band` (95% bootstrap over statements), `seed_spread`. Paired differences `feedback_minus_samples`, `samples_minus_one_shot`, `floor_minus_samples`, `floor_minus_feedback`: `by_seed` (`diff`, `only_first`, `only_second`), `mean`, `band`. `sample_replies`, `feedback_replies`: `status` counts, `kinds` (what Lean said, grouped), shares cut, screened, timed out. `beyond_floor`, `model_proved_any`, `floor_only`, `feedback_proved_at_try`, `accepted_proofs`. `feedback_timeouts[seed]`: the feedback arm's tries that the 20-second cap stopped, by try, what each was on a second check, and how many later tries so lost Lean's message.
  - `one_shot_by_statement[id]`: `successes`, `samples`, `p_smoothed`.
  - `experiment_2`: `runs[name]`: `arm`, `k`, `seed`, `complete`, `rounds`, `agent_steps`, `final`, `half_time`, `curve` (library size after each round, round 0 first), `steps` (agent-steps after each round), `ready` (front width at each round), `library` (ids in order of entry), `raced_steps`, `proofs_lost_to_a_race`, `attempts`. Judge runs add `accepted`, `accepted_pass_lean`, `chain_holds`, `wrong_in_library`, `sound_curve`, `in_loop`. `by_k`, `judge_4`, `judge_on_swarm_4_log`, `noclaim_4` hold the summaries; `by_lemma` has, per lemma, experiment 1's count and the swarm's.
  - `dynamics`: `rates` (per lemma), `by_k[k]`: `model` (`proved`, `ready`, `open` per round), `dice` (`mean`, `p05`, `p95` per round), `gap` (`mean_abs_gap`, `final_gap`, ...), `without_the_half` (the same model with unsmoothed rates); `judge_4`.
  - `clock`: minutes used, steps (with `span_minutes`), `cut`, `never_started`, `seed_1_order`, `seed_1_over_seed_0` (time ratio by step), peak memory.
  - `pace`: by seed, Lean's seconds per check (median, 90th percentile, longest), checks over 10 seconds, timeouts, the sample arm's seconds per reply; `load_average`.
  - `timeouts`: the counts of `timeouts.json`.

Seeds 0 and 1 are the ones the expectations were written for; every mean,
band and verdict uses those two. A third seed, where it ran, appears in
`by_seed` and `runs` only.
