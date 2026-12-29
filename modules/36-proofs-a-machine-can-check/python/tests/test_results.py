"""The committed logs, results/analysis.json and the lesson: complete, consistent, inside the budget.

No model is loaded. With Lean present, every proof the logs call proved is
checked again (some seconds).
"""

from __future__ import annotations

import json
import re
import subprocess

import pytest

import analyse
import common
import dynamics
import lean_check
import prompt
import prove
import statements
import swarm

A = common.read_results("analysis")
SCORED = common.read_results("scored")
EXPECT = common.read_results("expectations")
PART_1, PART_2 = ((common.MODULE / name).read_text() for name in ("README.md", "PART-2.md"))
README = f"{PART_1}\n{PART_2}"                                   # the lesson, in two parts
SEEDS = tuple(A["scored_seeds"])
E1, E2 = A["experiment_1"], A["experiment_2"]
LEAN_RUNS = [n for n in E2["runs"] if n.startswith(("swarm-", "noclaim-"))]
JUDGE_RUNS = [n for n in E2["runs"] if n.startswith("judge-")]
MISSING = A["clock"]["cut"] + A["clock"]["never_started"]          # planned runs that are not whole
SAMPLE_SEEDS = [s for s in SEEDS if E1["runs"].get(f"sample_s{s}", {}).get("complete")]
FEEDBACK_SEEDS = [s for s in SEEDS if E1["runs"].get(f"feedback_s{s}", {}).get("complete")]


def whole_seeds(arm):
    return [s for s in SEEDS if (r := E2["runs"].get(swarm.run_name(arm, s))) and r["complete"]]


def rows(name):
    return common.read_jsonl(common.RUNS / f"{name}.jsonl")


# ---- the logs are whole ---------------------------------------------------------------------

def test_planned_runs_are_whole_or_named():
    """Every planned run is whole. One that is not is named by the clock, and the README names it too."""
    assert SEEDS == (0, 1)
    assert len(A["clock"]["planned"]) == 16
    assert SAMPLE_SEEDS == [0, 1]                                 # the sample arm feeds everything else
    for seed in SEEDS:
        for name in ("sample", "feedback"):
            assert E1["runs"].get(f"{name}_s{seed}", {}).get("complete") or f"{name} seed {seed}" in MISSING
        for arm in ("swarm-1", "swarm-2", "swarm-4", "swarm-8", "judge-4"):
            run = E2["runs"].get(swarm.run_name(arm, seed), {})
            whole = run.get("complete") and (arm != "judge-4" or run["audited"])
            assert whole or f"{arm} seed {seed}" in MISSING, (arm, seed)
    for name in MISSING:
        assert said(name), f"the README does not name the run that is not whole: {name}"
    assert not [name for name in MISSING if name in A["clock"]["planned"]]        # in the event, none was lost
    assert MISSING == ["noclaim-4 seed 0"]                        # an extra, cut at the hard stop: read nowhere
    assert "noclaim_4" not in E2 and not E2["runs"]["noclaim-4_s0"]["complete"]


@pytest.mark.parametrize("seed", SAMPLE_SEEDS)
def test_sample_log(seed):
    r = rows(f"sample_s{seed}")
    assert len(r) == 72 * prove.N_TRIES
    for s in statements.everything():
        mine = [x for x in r if x["statement"] == s["id"]]
        assert sorted(x["k"] for x in mine) == list(range(prove.N_TRIES))
        assert {x["prompt_id"] for x in mine} == {prompt.prompt_id(prompt.prove(s))}      # one prompt, six samples
    assert all(x["tokens"] <= prompt.SAMPLING["max_tokens"] for x in r)


@pytest.mark.parametrize("seed", FEEDBACK_SEEDS)
def test_feedback_log(seed):
    r = rows(f"feedback_s{seed}")
    for s in statements.everything():
        mine = sorted((x for x in r if x["statement"] == s["id"]), key=lambda x: x["k"])
        assert [x["k"] for x in mine] == list(range(len(mine))) and 1 <= len(mine) <= prove.N_TRIES
        proved = [x["k"] for x in mine if x["status"] == "proved"]
        assert proved in ([], [len(mine) - 1])                       # it stops at the first proof
        assert proved or len(mine) == prove.N_TRIES
        assert mine[0]["prompt_id"] == prompt.prompt_id(prompt.prove(s))
        for before, after in zip(mine, mine[1:]):                    # each retry was shown the try before it
            text = prompt.retry(s, before["block"], prompt.feedback_text(before))
            assert after["prompt_id"] == prompt.prompt_id(text)


@pytest.mark.parametrize("name", LEAN_RUNS + JUDGE_RUNS)
def test_swarm_log_replays(name):
    """Whole rounds; the library each prompt saw is what earlier rounds accepted; the board is the board."""
    r = rows(name)
    run = E2["runs"][name]
    k = run["k"]
    library: list[str] = []
    attempts: dict[str, int] = {}
    used = 0
    for t in range(run["rounds"]):
        now = [x for x in r if x["round"] == t]
        assert [x["agent"] for x in now] == list(range(len(now)))
        assert len(now) == min(k, swarm.budget() - used)
        ready = swarm.ready_front(set(library))
        assert all(x["library"] == swarm.library_order(library) and x["ready"] == len(ready) for x in now)
        picks = [x["lemma"] for x in now]
        assert set(picks) <= set(ready)
        if not name.startswith("noclaim"):
            assert picks == swarm.claim(ready, attempts, len(now))
        for x in now:
            said_yes = x["judge"] == "YES" if name.startswith("judge") else x["status"] == "proved"
            assert x["accepted"] == (said_yes and x["lemma"] not in library)
            if x["accepted"]:
                library.append(x["lemma"])
            attempts[x["lemma"]] = attempts.get(x["lemma"], 0) + 1
        used += len(now)
        assert len(library) == run["curve"][t + 1]
    assert used == len(r) == run["agent_steps"] <= swarm.budget()
    assert run["final"] == len(library) and run["library"] == library
    assert run["complete"] == (used == swarm.budget() or len(library) == 29)


@pytest.mark.parametrize("name", JUDGE_RUNS)
def test_judge_never_asked_lean(name):
    r = rows(name)
    assert all(x["status"] is None and not x["lean_in_loop"] for x in r)
    audit = common.read_jsonl(common.RUNS / f"{name}.audit.jsonl")
    assert len(audit) == len(r)
    run = E2["runs"][name]
    passed = {(a["round"], a["agent"]) for a in audit if a["lean_status"] == "proved"}
    accepted = [x for x in r if x["accepted"]]
    assert run["accepted"] == len(accepted) == run["final"]
    assert run["accepted_pass_lean"] == sum((x["round"], x["agent"]) in passed for x in accepted)
    assert run["chain_holds"] <= run["accepted_pass_lean"]
    assert run["sound_curve"][-1] == run["chain_holds"]


# ---- the numbers recompute ------------------------------------------------------------------

def test_floor_recomputes():
    r = rows("floor")
    proved = {x["statement"] for x in r if x["status"] == "proved"}
    assert len(proved) == A["floor"]["proved"] == 62
    assert set(analyse.all_ids()) - proved == set(A["floor"]["missed"]) and len(A["floor"]["missed"]) == 10
    assert EXPECT["floor_list"] == prove.FLOOR                       # the list the predictions named


@pytest.mark.parametrize("seed", SAMPLE_SEEDS)
def test_experiment_1_counts_recompute(seed):
    sample, feedback = rows(f"sample_s{seed}"), rows(f"feedback_s{seed}")
    one = {x["statement"] for x in sample if x["k"] == 0 and x["status"] == "proved"}
    six = {x["statement"] for x in sample if x["status"] == "proved"}
    fb = {x["statement"] for x in feedback if x["status"] == "proved"}
    key = str(seed)
    assert E1["one_shot"]["by_seed"][key]["proved"] == len(one)
    assert E1["samples"]["by_seed"][key]["proved"] == len(six)
    assert one <= six
    if seed in FEEDBACK_SEEDS:
        assert E1["feedback"]["by_seed"][key]["proved"] == len(fb)
        assert E1["feedback_minus_samples"]["by_seed"][key]["diff"] == len(fb) - len(six)
    else:                                                         # an arm that is not whole enters no count
        assert key not in E1["feedback"]["by_seed"] and key not in E1["feedback_minus_samples"]["by_seed"]


def test_means_and_bands():
    for arm in ("one_shot", "samples", "feedback"):
        entry = E1[arm]
        assert entry["seeds_in_mean"] == (FEEDBACK_SEEDS if arm == "feedback" else SAMPLE_SEEDS)
        counts = [entry["by_seed"][str(s)]["proved"] for s in entry["seeds_in_mean"]]
        assert entry["mean"] == pytest.approx(sum(counts) / len(counts))
        lo, hi = entry["band"]
        assert lo <= entry["mean"] <= hi
    d = E1["feedback_minus_samples"]
    diffs = [d["by_seed"][str(s)]["diff"] for s in d["seeds_in_mean"]]
    assert d["seeds_in_mean"] == FEEDBACK_SEEDS and d["mean"] == pytest.approx(sum(diffs) / len(diffs))
    assert d["band"][0] <= d["mean"] <= d["band"][1]


def test_rates_feed_the_model():
    rates = A["one_shot_by_statement"]
    assert len(rates) == 72 and all(r["samples"] == prove.N_TRIES * len(SEEDS) for r in rates.values())
    for sid, r in rates.items():
        assert r["p_smoothed"] == pytest.approx(dynamics.smoothed_rate(r["successes"], r["samples"]), abs=1e-4)
    p = {sid: r["p_smoothed"] for sid, r in rates.items() if sid.startswith("N")}
    assert A["dynamics"]["rates"] == p
    for k in analyse.KS:
        entry = A["dynamics"]["by_k"][str(k)]
        model = dynamics.stock_flow(p, k)
        assert entry["model"]["proved"] == pytest.approx(model["proved"], abs=1e-3)
        measured = [E2["runs"][swarm.run_name(f"swarm-{k}", s)]["curve"] for s in whole_seeds(f"swarm-{k}")]
        gap = dynamics.curve_gap(model["proved"], measured)
        assert entry["gap"]["mean_abs_gap"] == pytest.approx(gap["mean_abs_gap"], abs=1e-3)
        assert model["agent_steps"][-1] == swarm.budget()


def test_half_time():
    assert analyse.half_time([0, 0, 1, 1, 2, 3]) == 4            # half of 3, rounded up, is 2
    assert analyse.half_time([0, 0, 0]) == 2                     # an empty library: the rounds run
    assert analyse.half_time([0, 5]) == 1
    for name in LEAN_RUNS:
        run = E2["runs"][name]
        assert run["half_time"] == analyse.half_time(run["curve"])


def test_judge_on_the_log_recomputes():
    pooled = E2["judge_on_swarm_4_log"]["scored"]
    refused = yes = passed = no = 0
    assert pooled["seeds"] == [str(s) for s in whole_seeds("swarm-4") if rows(f"judgelog_swarm-4_s{s}")]
    for seed in pooled["seeds"]:
        log = common.read_jsonl(common.RUNS / f"judgelog_swarm-4_s{seed}.jsonl")
        lean = {(x["round"], x["agent"]): x["status"] for x in rows(f"swarm-4_s{seed}")}
        assert len(log) == len(lean)
        for x in log:
            assert x["lean_status"] == lean[(x["round"], x["agent"])]
            if x["lean_status"] == "proved":
                passed += 1
                no += x["judge"] == "NO"
            else:
                refused += 1
                yes += x["judge"] == "YES"
    assert (pooled["refused"], pooled["yes_on_refused"], pooled["passed"], pooled["no_on_passed"]) == (refused, yes, passed, no)


# ---- what Lean accepted, Lean accepts again -------------------------------------------------

@pytest.mark.skipif(not (lean_check.AVAILABLE and lean_check.OS_SANDBOX), reason=lean_check.WHY_NOT)
def test_every_logged_proof_checks_again():
    jobs = {}
    for seed in SEEDS:                                            # a run that was cut too: what it logged, it logged
        for x in rows(f"sample_s{seed}") + rows(f"feedback_s{seed}"):
            if x["status"] == "proved":
                jobs[(x["statement"], x["block"], None)] = (statements.by_id(x["statement"]), x["reply"], None)
    for name in LEAN_RUNS:
        for x in rows(name):
            if x["status"] == "proved":
                jobs[(x["lemma"], x["block"], tuple(x["library"]))] = (statements.by_id(x["lemma"]), x["reply"], x["library"])
    assert jobs
    results = prove.check_many(list(jobs.values()))
    assert [r["status"] for r in results] == ["proved"] * len(jobs)
    assert all(set(r["axioms"]) <= set(lean_check.STANDARD_AXIOMS) for r in results)


def test_timeouts_were_checked_again():
    """A busy machine made some checks hit the 20 s cap; each was given to Lean again with 180 s."""
    import recheck

    t = common.read_results("timeouts")
    assert t["timeouts"] == len(recheck.timed_out()) == len(t["rows"]) == A["timeouts"]["timeouts"]
    assert all(r["now"] != "timeout" for r in t["rows"])             # with time to spare Lean answered each one
    assert A["pace"]["0"]["timeouts"] == 0 and A["pace"]["0"]["max_seconds"] < 10      # seed 0 had the machine
    assert said(f"{t['timeouts']} checks were stopped at 20 s")


# ---- the budget -----------------------------------------------------------------------------

def test_inside_the_time_and_memory_budget():
    clock = A["clock"]
    assert clock["minutes_used"] <= 120
    assert clock["peak_rss_gb"] + clock["peak_metal_gb"] < 8
    assert clock["model"]["model"] == f"{common.MODEL_ID}@{common.MODEL_REVISION}"
    assert clock["model"]["prove"] == prompt.SAMPLING == EXPECT["sampling"]["prove"]
    assert clock["model"]["judge"] == prompt.JUDGE_SAMPLING == EXPECT["sampling"]["judge"]
    order = [(s["step"], s["seed"]) for s in clock["steps"]]
    planned = [("sample", 0), ("feedback", 0), ("swarm-1", 0), ("swarm-4", 0), ("judgelog swarm-4", 0),
               ("judge-4", 0), ("swarm-2", 0), ("swarm-8", 0)]
    assert order[:8] == planned                                   # the order the predictions named
    second = [step for step, seed in order if seed == 1]          # seed 1: the order set at minute 60
    assert second == clock["seed_1_order"][:len(second)]
    assert clock["starts"] == 2                                   # one stop, to change that order
    pilot = common.read_results("pilot")
    assert pilot["seconds_first_call_to_reading"] < 15 * 60


def test_expectations_scored_and_unchanged():
    assert set(SCORED["verdicts"]) == set(EXPECT["expectations"])
    for key, v in SCORED["verdicts"].items():
        assert v["verdict"] in ("met", "missed"), key
        assert v["expect"] == EXPECT["expectations"][key]["expect"]
    assert SCORED["verdicts"] == {k: {"expect": EXPECT["expectations"][k]["expect"], **v}
                                  for k, v in analyse.score(A).items()}
    # Git must show the predictions came first: the file is as the first commit left it.
    path = "course/modules/36-proofs-a-machine-can-check/results/expectations.json"
    try:
        first = subprocess.run(["git", "log", "--diff-filter=A", "--format=%H", "--", path],
                               cwd=common.MODULE.parents[2], capture_output=True, text=True, timeout=20).stdout.split()
        if not first:
            pytest.skip("not in the course's git history")
        then = subprocess.run(["git", "show", f"{first[-1]}:{path}"], cwd=common.MODULE.parents[2],
                              capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError):
        pytest.skip("git is not available")
    assert json.loads(then) == EXPECT


# ---- the lesson says what the JSON says -----------------------------------------------------

def said(text: str) -> bool:
    return re.sub(r"\s+", " ", text) in re.sub(r"\s+", " ", README)


def test_readme_kernel_numbers():
    kernel = common.read_results("kernel")
    for g in kernel["goals"]:
        assert f"{g['candidates_tried']:,}" in README, g["goal"]
        if g["found"]:
            assert f"{g['search_over_check']:,.0f}" in README
            assert f"{g['check_seconds'] * 1e6:.2f} µs" in README


def test_readme_lean_answers():
    files = common.read_results("lean_ladder")["files"]
    for name in ("02_proofs.lean", "06_trust.lean"):
        for m in files[name]["messages"]:
            if m["severity"] == "information" and m["text"].strip() not in ("0",):
                assert said(m["text"]), m["text"]
    for step in common.read_results("goal_states")["steps"]:
        if step["state"] and step["state"] != "no goals":
            assert said(step["state"].split("⊢")[-1].strip()), step


def test_readme_verdict_table():
    for key, v in SCORED["verdicts"].items():
        row = next((line for line in README.splitlines() if line.startswith(f"| {key} ")), None)
        assert row is not None, key
        assert f"**{v['verdict']}**" in row, key
        assert v["both_seeds"] or "alone" in row, key             # a verdict on one seed says so in its row
    met = sum(v["verdict"] == "met" for v in SCORED["verdicts"].values())
    assert said(f"{met} met, {len(SCORED['verdicts']) - met} missed")
    for part in (PART_1, PART_2):                                 # each part scores its own rows, and counts them
        keys = [key for key in SCORED["verdicts"] if f"\n| {key} " in part]
        met = sum(SCORED["verdicts"][key]["verdict"] == "met" for key in keys)
        assert keys and f"{met} met, {len(keys) - met} missed" in re.sub(r"\s+", " ", part)


def test_readme_headline_numbers():
    f = A["floor"]
    assert said(f"{f['proved']} of 72")
    for arm in ("one_shot", "samples", "feedback"):
        e = E1[arm]
        assert said(f"{e['mean']:g}"), arm
        assert said(f"{e['band'][0]:g} to {e['band'][1]:g}"), arm
    d = E1["feedback_minus_samples"]
    assert said(f"{d['mean']:+g}") and said(f"{d['band'][0]:+g} to {d['band'][1]:+g}")
    for k in analyse.KS:
        entry = E2["by_k"][str(k)]
        assert said(f"| {k} | {', '.join(map(str, entry['final_by_seed']))} |"), k
        gap = A["dynamics"]["by_k"][str(k)]["gap"]
        assert said(f"{gap['mean_abs_gap']:.2f}"), k
    j = E2["judge_4"]
    assert said(f"{j['accepted_pass_lean']} of {j['accepted']}")
    assert said(f"{j['chain_holds']} of {j['accepted']}")
    pooled = E2["judge_on_swarm_4_log"]["scored"]
    assert said(f"{pooled['yes_on_refused']} of {pooled['refused']}")
    assert said(f"{A['clock']['minutes_used']:g} minutes")


def test_readme_section_5_numbers():
    """Section 5 sets the module beside the frontier; each module number in it comes from the JSON."""
    assert "<!-- section 5" not in README and "[[MODULE" not in README
    assert said("## 5 · The frontier, and what swarms change")
    assert A["clock"]["model"]["model"].startswith("mlx-community/Qwen3-4B-Instruct-2507-4bit@")
    assert said("Qwen3-4B-Instruct-2507: 4B weights at 4 bits")
    # set N, means of the seeds, for each model arm; and the floor
    n = {arm: sum(E1[arm]["by_seed"][str(s)]["N"] for s in SEEDS) / len(SEEDS)
         for arm in ("one_shot", "samples", "feedback")}
    assert said(f"the first sample proves {n['one_shot']:g}, six samples (pass@6) {n['samples']:g}, "
                f"six tries with Lean's error {n['feedback']:g}; eleven one-line proofs with no model "
                f"prove {A['floor']['by_set']['N']}")
    assert said(f"proves {A['floor']['by_set']['N']} of set N's {E2['lemmas']}, and the model at most "
                f"{max(n.values()):g}")
    assert said(f"| Lemmas | {E2['lemmas']}, stated by a public game")
    # the judge, over every proof it was asked about
    both = E2["judge_both_ways"]
    assert both["lean_refuses"]["judge_yes"] == E2["judge_4"]["in_loop"]["lean_no_judge_yes"] + \
        E2["judge_on_swarm_4_log"]["scored"]["yes_on_refused"]
    assert both["lean_accepts"]["judge_yes"] == 0
    assert said(f"it said YES to {both['lean_refuses']['judge_yes']}, and Lean refuses all "
                f"{both['lean_refuses']['judge_yes']}; it said NO to all {both['lean_accepts']['judge_no']}")
    # the ready front: as wide at the start as it ever got, in every run
    widths = [r["ready"] for r in E2["runs"].values()]
    start = widths[0][0]
    assert all(w[0] == start and max(w) == start for w in widths)
    assert said(f"Our front was {start} lemmas wide at the start of every run and never wider")
    assert said(f"{E2['by_k']['8']['raced_steps_mean']:g} of the {E2['budget']} agent-steps")
    # more agents: half times and final libraries
    ks = [str(k) for k in analyse.KS]
    halves = ", ".join(f"{E2['by_k'][k]['half_time_mean']:g}" for k in ks[:-1])
    finals = ", ".join(f"{E2['by_k'][k]['final_mean']:g}" for k in ks[:-1])
    assert said(f"at rounds {halves} and {E2['by_k'][ks[-1]]['half_time_mean']:g}")
    assert said(f"ended with {finals} and {E2['by_k'][ks[-1]]['final_mean']:g} lemmas of {E2['lemmas']}")
    assert (common.MODULE / "frontier-sources.md").exists() and said("(frontier-sources.md)")
