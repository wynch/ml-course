"""Every number the README gives about the runs, computed from the logs.

Reads results/runs/*.jsonl and results/expectations.json; writes
results/analysis.json (the numbers) and results/scored.json (each
expectation, met or missed). No model and no Lean: a few seconds.

The expectations were written for seeds 0 and 1, so means, bands and
verdicts use those two. Any further seed is listed beside them, never
pooled. A run that was cut is reported on its whole rounds and marked
``complete: false``; it enters no mean. Where a scored seed is missing, the
verdict says which seed it rests on.

    uv run python src/analyse.py
"""

from __future__ import annotations

import json
import math
import re

import numpy as np

import common
import dynamics
import prove
import statements
import swarm

SCORED_SEEDS = (0, 1)
BOOT = 2000                 # bootstrap resamples
DICE_RUNS = 1000            # dice-played runs of the swarm per k
KS = (1, 2, 4, 8)
AUTOMATION = {"rfl", "decide", "simp", "simp_all", "omega", "grind", "trivial", "lia", "ac_rfl",
              "contradiction", "assumption"}


def log(name: str) -> list[dict]:
    return common.read_jsonl(common.RUNS / f"{name}.jsonl")


def all_ids() -> list[str]:
    return [s["id"] for s in statements.everything()]


def band(per_item, n: int = BOOT, seed: int = 0) -> list[float]:
    """95% bootstrap band of the sum of ``per_item``, resampling the items."""
    v = np.asarray(per_item, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    lo, hi = np.percentile(v[idx].sum(axis=1), [2.5, 97.5])
    return [round(float(lo), 2), round(float(hi), 2)]


def rate_band(num: dict, den: dict, n: int = BOOT, seed: int = 0) -> list[float] | None:
    """95% band of sum(num) / sum(den), resampling the keys (lemmas), not the single proofs."""
    keys = sorted(den)
    if not keys or sum(den.values()) == 0:
        return None
    a = np.array([num.get(k, 0) for k in keys], dtype=float)
    b = np.array([den[k] for k in keys], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(keys), (n, len(keys)))
    tops, bottoms = a[idx].sum(axis=1), b[idx].sum(axis=1)
    rates = tops[bottoms > 0] / bottoms[bottoms > 0]
    lo, hi = np.percentile(rates, [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def by_set(ids) -> dict:
    return {"P": sum(i.startswith("P") for i in ids), "N": sum(i.startswith("N") for i in ids)}


# ---- the floor ------------------------------------------------------------------------------

def floor_label(block: str) -> str:
    return re.sub(r"induction \w+", "induction v", re.sub(r"\[.*\]", "[facts]", block))


def floor() -> dict:
    rows = log("floor")
    first: dict[str, str] = {}
    for r in sorted(rows, key=lambda r: (r["statement"], r["k"])):
        if r["status"] == "proved" and r["statement"] not in first:
            first[r["statement"]] = floor_label(r["block"])
    by_tactic: dict[str, int] = {}
    for label in first.values():
        by_tactic[label] = by_tactic.get(label, 0) + 1
    grind_alone = {r["statement"] for r in rows if r["block"] == "grind" and r["status"] == "proved"}
    missed = [i for i in all_ids() if i not in first]
    return {"proved": len(first), "by_set": by_set(first), "missed": missed, "attempts": len(rows),
            "first_tactic": by_tactic, "ids": sorted(first), "grind_alone": len(grind_alone),
            "seconds_per_check": round(sum(r["check_seconds"] for r in rows) / len(rows), 3)}


# ---- experiment 1 ---------------------------------------------------------------------------

def sample_run(seed: int) -> dict | None:
    rows = log(f"sample_s{seed}")
    if not rows:
        return None
    per: dict[str, list[dict]] = {}
    for r in rows:
        per.setdefault(r["statement"], []).append(r)
    done = [i for i in all_ids() if len(per.get(i, [])) == prove.N_TRIES]
    one = [i for i in done if any(r["k"] == 0 and r["status"] == "proved" for r in per[i])]
    any_ = [i for i in done if any(r["status"] == "proved" for r in per[i])]
    return {"complete": len(done) == len(all_ids()), "statements_done": len(done), "replies": len(rows),
            "one_shot": one, "samples": any_,
            "successes": {i: sum(r["status"] == "proved" for r in per[i]) for i in done}}


def feedback_run(seed: int) -> dict | None:
    rows = log(f"feedback_s{seed}")
    if not rows:
        return None
    per: dict[str, list[dict]] = {}
    for r in rows:
        per.setdefault(r["statement"], []).append(r)
    proved_at = {i: min(r["k"] for r in rs if r["status"] == "proved")
                 for i, rs in per.items() if any(r["status"] == "proved" for r in rs)}
    done = [i for i in all_ids() if i in proved_at or len(per.get(i, [])) == prove.N_TRIES]
    return {"complete": len(done) == len(all_ids()), "statements_done": len(done), "replies": len(rows),
            "feedback": [i for i in done if i in proved_at], "proved_at_try": proved_at}


def error_kind(row: dict) -> str:
    if row["status"] != "error":
        return row["status"]
    first = (row["message"] or "").split("\n")[0]
    if "no tactic block" in first:
        return "no tactic block"
    if "introN" in first:
        return "intro: nothing left to introduce"
    if "rewrite` failed" in first or "motive is not type correct" in first:
        return "rw: pattern not found"
    if first.startswith("unsolved goals"):
        return "unsolved goals"
    if first.startswith("unknown tactic"):
        return "unknown tactic"
    if first.lower().startswith("unexpected"):
        return "syntax error"
    if "mismatch" in first.lower() or first.startswith("Function expected"):
        return "type mismatch"
    if first.startswith("Unknown identifier") or first.startswith("Unknown constant"):
        return "unknown name"
    if first.startswith("No goals"):
        return "no goals left"
    m = re.match(r"Tactic `(\w+)` failed", first)
    if m:
        return f"tactic {m.group(1)} failed"
    return "other error"


def replies(rows: list[dict]) -> dict:
    n = len(rows)
    status: dict[str, int] = {}
    kinds: dict[str, int] = {}
    for r in rows:
        status[r["status"]] = status.get(r["status"], 0) + 1
        k = error_kind(r)
        kinds[k] = kinds.get(k, 0) + 1
    return {"replies": n, "status": status,
            "screened_share": round(status.get("screened", 0) / n, 4),
            "timeout_share": round(status.get("timeout", 0) / n, 4),
            "cut_at_cap_share": round(sum(bool(r["cut"]) for r in rows) / n, 4),
            "kinds": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
            "mean_tokens": round(sum(r["tokens"] for r in rows) / n, 1),
            "gen_seconds_per_reply": round(sum(r["gen_seconds"] for r in rows) / n, 3),
            "check_seconds_per_reply": round(sum(r["check_seconds"] for r in rows) / n, 3)}


_LEAN3 = re.compile(r",[ \t]*$|\bassume\b|\bsplit\b|λ|\bbegin\b|\bobtain\b.*:=.*,", re.M)


def habits(rows: list[dict]) -> dict:
    """Two habits behind many refusals: `intro` on an "if and only if", and Lean 3 syntax."""
    iff = {s["id"] for s in statements.everything() if "↔" in s["statement"]}
    on_iff = [r for r in rows if r["statement"] in iff]
    return {"statements_with_iff": len(iff), "replies_on_iff": len(on_iff),
            "intro_refused_on_iff": sum(error_kind(r).startswith("intro:") for r in on_iff),
            "intro_refused_elsewhere": sum(error_kind(r).startswith("intro:") for r in rows
                                           if r["statement"] not in iff),
            "iff_statements_proved": len({r["statement"] for r in on_iff if r["status"] == "proved"}),
            "lean3_marks": sum(bool(r["block"]) and bool(_LEAN3.search(r["block"])) for r in rows)}


def spread(rows: list[dict]) -> dict:
    """Are a statement's samples alike? How many distinct blocks in six, and how the wins fall."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["seed"], r["statement"]), []).append(r)
    distinct = [len({r["block"] for r in rs}) for rs in groups.values()]
    wins = [sum(r["status"] == "proved" for r in rs) for rs in groups.values()]
    hist: dict[str, int] = {}
    for w in wins:
        hist[str(w)] = hist.get(str(w), 0) + 1
    return {"groups": len(groups), "samples_per_group": prove.N_TRIES,
            "mean_distinct_blocks": round(float(np.mean(distinct)), 2),
            "groups_all_alike": sum(d == 1 for d in distinct),
            "wins_per_group": dict(sorted(hist.items(), key=lambda kv: int(kv[0]))),
            "groups_with_a_win": sum(w > 0 for w in wins),
            "groups_won_by_most": sum(w >= prove.N_TRIES / 2 for w in wins)}


def bare_automation(block: str | None) -> bool:
    """A proof that is one call to an automatic tactic, like the floor's."""
    lines = [l for l in (block or "").strip().splitlines() if l.strip()]
    return len(lines) == 1 and re.split(r"[\s\[]", lines[0].strip())[0] in AUTOMATION


def arm_summary(lists: dict[int, list[str]]) -> dict:
    """Counts by seed, the mean over the scored seeds, and a band over statements."""
    ids = all_ids()
    scored = [s for s in SCORED_SEEDS if s in lists]
    out = {"by_seed": {str(s): {"proved": len(v), **by_set(v), "ids": v} for s, v in lists.items()}}
    if scored:
        per = [np.mean([i in lists[s] for s in scored]) for i in ids]
        out.update(mean=round(float(sum(per)), 2), band=band(per),
                   seed_spread=[min(len(lists[s]) for s in scored), max(len(lists[s]) for s in scored)],
                   seeds_in_mean=scored)
    return out


def paired(a: dict[int, list[str]], b: dict[int, list[str]]) -> dict:
    """a minus b on the same statements: by seed, the mean of scored seeds, a band over statements."""
    ids = all_ids()
    seeds = [s for s in a if s in b]
    scored = [s for s in SCORED_SEEDS if s in seeds]
    out = {"by_seed": {str(s): {"diff": len(a[s]) - len(b[s]),
                                "only_first": sorted(set(a[s]) - set(b[s])),
                                "only_second": sorted(set(b[s]) - set(a[s]))} for s in seeds}}
    if scored:
        per = [np.mean([(i in a[s]) - (i in b[s]) for s in scored]) for i in ids]
        out.update(mean=round(float(sum(per)), 2), band=band(per), seeds_in_mean=scored)
    return out


def experiment_1(floor_report: dict) -> dict:
    samples = {s: r for s in range(5) if (r := sample_run(s))}
    feedbacks = {s: r for s in range(5) if (r := feedback_run(s))}
    whole_s = {s: r for s, r in samples.items() if r["complete"]}
    whole_f = {s: r for s, r in feedbacks.items() if r["complete"]}
    one = {s: r["one_shot"] for s, r in whole_s.items()}
    six = {s: r["samples"] for s, r in whole_s.items()}
    fb = {s: r["feedback"] for s, r in whole_f.items()}
    floor_ids = {s: floor_report["ids"] for s in whole_s}
    sample_rows = [r for s in SCORED_SEEDS for r in log(f"sample_s{s}")]
    feedback_rows = [r for s in SCORED_SEEDS for r in log(f"feedback_s{s}")]
    model_proved = sorted({i for s in SCORED_SEEDS for i in six.get(s, []) + fb.get(s, [])})
    proofs = [r for r in sample_rows + feedback_rows if r["status"] == "proved"]
    tries: dict[str, int] = {}
    for s in SCORED_SEEDS:
        for k in feedbacks.get(s, {}).get("proved_at_try", {}).values():
            tries[str(k + 1)] = tries.get(str(k + 1), 0) + 1
    out = {
        "samples_per_statement": prove.N_TRIES, "tries_per_statement": prove.N_TRIES,
        "runs": {**{f"sample_s{s}": {k: r[k] for k in ("complete", "statements_done", "replies")}
                    for s, r in samples.items()},
                 **{f"feedback_s{s}": {k: r[k] for k in ("complete", "statements_done", "replies")}
                    for s, r in feedbacks.items()}},
        "one_shot": arm_summary(one), "samples": arm_summary(six), "feedback": arm_summary(fb),
        "feedback_minus_samples": paired(fb, six),
        "samples_minus_one_shot": paired(six, one),
        "floor_minus_samples": paired(floor_ids, six),
        "floor_minus_feedback": paired({s: floor_report["ids"] for s in whole_f}, fb),
        "beyond_floor": {"floor_missed": floor_report["missed"],
                         "model_proved": [i for i in model_proved if i in floor_report["missed"]]},
        "model_proved_any": model_proved,
        "floor_only": [i for i in floor_report["ids"] if i not in model_proved],
        "feedback_proved_at_try": dict(sorted(tries.items())),
        "feedback_replies_by_seed": {str(s): r["replies"] for s, r in feedbacks.items()},
    }
    if sample_rows:
        out["sample_replies"] = replies(sample_rows)
        out["sample_habits"] = habits(sample_rows)
        out["sample_habits"]["iff_statements_proved_by_floor"] = sum(
            "↔" in statements.by_id(i)["statement"] for i in floor_report["ids"])
        out["sample_spread"] = spread(sample_rows)
    if feedback_rows:
        out["feedback_replies"] = replies(feedback_rows)
        later = [r for r in feedback_rows if r["k"] > 0]
        out["feedback_later_tries"] = {"replies": len(later),
                                       "proved": sum(r["status"] == "proved" for r in later),
                                       "same_block_as_before": same_as_before(feedback_rows)}
    rechecked = common.read_results("timeouts")["rows"] if (common.RESULTS / "timeouts.json").exists() else []
    out["feedback_timeouts"] = {str(s): t for s in feedbacks if (t := feedback_timeouts(s, rechecked))}
    if proofs:
        out["accepted_proofs"] = {"n": len(proofs),
                                  "bare_automation": sum(bare_automation(r["block"]) for r in proofs),
                                  "mean_lines": round(float(np.mean([len(r["block"].splitlines()) for r in proofs])), 2)}
    return out


def feedback_timeouts(seed: int, rechecked: list[dict]) -> dict | None:
    """Tries of the feedback arm that the clock stopped, and what that did to the arm.

    A stopped try that was an error cost the next try its message: the model was shown
    "over 20 s" in place of what Lean would have said. A stopped try that was a proof
    cost the statement.
    """
    rows = log(f"feedback_s{seed}")
    stopped = [r for r in rows if r["status"] == "timeout"]
    if not stopped:
        return None
    now = {(r["id"], r["k"]): r["now"] for r in rechecked if r["run"] == f"feedback_s{seed}"}
    per: dict[str, list[dict]] = {}
    for r in rows:
        per.setdefault(r["statement"], []).append(r)
    after = [b for rs in per.values() for a, b in zip(sorted(rs, key=lambda r: r["k"]), sorted(rs, key=lambda r: r["k"])[1:])
             if a["status"] == "timeout"]
    proved = {i for i, rs in per.items() if any(r["status"] == "proved" for r in rs)}
    by_try: dict[str, int] = {}
    for r in stopped:
        by_try[str(r["k"] + 1)] = by_try.get(str(r["k"] + 1), 0) + 1
    tries = {str(k + 1): sum(r["k"] == k for r in rows) for k in sorted({r["k"] for r in stopped})}
    out = {"tries_stopped": len(stopped), "by_try": dict(sorted(by_try.items())), "tries_made_at_those_tries": tries,
           "statements": len({r["statement"] for r in stopped}),
           "tries_that_followed_a_stopped_try": len(after),
           "of_those_stopped_too": sum(r["status"] == "timeout" for r in after),
           "of_those_proved": sum(r["status"] == "proved" for r in after)}
    if now:
        out["checked_again"] = len(now)
        out["were_errors"] = sum(v == "error" for v in now.values())
        out["were_proofs"] = sorted({i for (i, k), v in now.items() if v == "proved"})
        out["statements_lost"] = sorted(i for i in out["were_proofs"] if i not in proved)
    return out


def same_as_before(rows: list[dict]) -> int:
    """Later tries whose block is the block Lean had just refused, character for character."""
    per: dict[tuple, list[dict]] = {}
    for r in rows:
        per.setdefault((r["seed"], r["statement"]), []).append(r)
    n = 0
    for rs in per.values():
        rs = sorted(rs, key=lambda r: r["k"])
        n += sum(b["block"] is not None and b["block"] == a["block"] for a, b in zip(rs, rs[1:]))
    return n


def one_shot_rates() -> dict:
    """Per statement: how many of the sample arm's draws Lean accepted, scored seeds pooled."""
    out = {}
    for i in all_ids():
        rows = [r for s in SCORED_SEEDS for r in log(f"sample_s{s}") if r["statement"] == i]
        if rows:
            x = sum(r["status"] == "proved" for r in rows)
            out[i] = {"successes": x, "samples": len(rows),
                      "p_smoothed": round(dynamics.smoothed_rate(x, len(rows)), 4)}
    return out


# ---- experiment 2 ---------------------------------------------------------------------------

def half_time(curve: list[int]) -> int:
    """First round after which the library holds half (rounded up) of its final size."""
    final = curve[-1]
    if final == 0:
        return len(curve) - 1
    need = math.ceil(final / 2)
    return next(t for t, v in enumerate(curve) if v >= need)


def swarm_run(arm: str, seed: int) -> dict | None:
    rows = swarm.load(arm, seed)
    if not rows:
        return None
    curve, steps, ready, order = [0], [0], [], []
    raced = wasted = 0
    for t in sorted({r["round"] for r in rows}):
        now = [r for r in rows if r["round"] == t]
        picks = [r["lemma"] for r in now]
        raced += sum(picks.count(p) > 1 for p in picks)
        wasted += sum(r["status"] == "proved" and not r["accepted"] for r in now)
        order += [r["lemma"] for r in now if r["accepted"]]
        curve.append(len(order))
        steps.append(steps[-1] + len(now))
        ready.append(now[0]["ready"])
    attempts: dict[str, int] = {}
    tried: dict[str, set] = {}
    repeats = 0                       # a block already tried on that lemma earlier in the run
    for r in rows:
        attempts[r["lemma"]] = attempts.get(r["lemma"], 0) + 1
        repeats += r["block"] in tried.setdefault(r["lemma"], set())
        tried[r["lemma"]].add(r["block"])
    h = half_time(curve)
    return {"arm": arm, "k": int(arm.split("-")[1]), "seed": seed,
            "complete": steps[-1] == swarm.budget() or curve[-1] == len(swarm.lemmas()),
            "rounds": len(curve) - 1, "agent_steps": steps[-1], "final": curve[-1],
            "half_time": h, "agent_steps_at_half": steps[h],
            "curve": curve, "steps": steps, "ready": ready, "library": order,
            "raced_steps": raced, "proofs_lost_to_a_race": wasted, "repeated_blocks": repeats,
            "lemmas_tried": len(attempts), "attempts": dict(sorted(attempts.items()))}


def names_cited(block: str, library: list[str]) -> list[str]:
    cited = []
    text = (block or "").replace("MyNat.", "")
    for sid in library:
        if re.search(rf"(?<![\w.']){re.escape(statements.by_id(sid)['name'])}(?![\w'])", text):
            cited.append(sid)
    return cited


def judge_run(arm: str, seed: int) -> dict | None:
    base = swarm_run(arm, seed)
    if base is None:
        return None
    rows = swarm.load(arm, seed)
    audit = {(r["round"], r["agent"]): r["lean_status"]
             for r in common.read_jsonl(common.RUNS / f"{swarm.run_name(arm, seed)}.audit.jsonl")}
    base["audited"] = len(audit) == len(rows)
    if not base["audited"]:
        return base
    accepted = {r["lemma"]: r for r in rows if r["accepted"]}
    own = {sid: audit[(r["round"], r["agent"])] == "proved" for sid, r in accepted.items()}
    cites = {sid: names_cited(r["block"], r["library"]) for sid, r in accepted.items()}

    def holds(sid: str) -> bool:
        return own[sid] and all(holds(d) for d in cites[sid])

    chain = {sid: holds(sid) for sid in accepted}
    sound_curve, own_curve = [0], [0]
    for t in sorted({r["round"] for r in rows}):
        inside = [r["lemma"] for r in rows if r["accepted"] and r["round"] <= t]
        sound_curve.append(sum(chain[s] for s in inside))
        own_curve.append(sum(own[s] for s in inside))
    asked = [r for r in rows if r["block"] is not None]
    table = {"lean_yes_judge_yes": 0, "lean_yes_judge_no": 0, "lean_no_judge_yes": 0, "lean_no_judge_no": 0}
    for r in asked:
        ok = audit[(r["round"], r["agent"])] == "proved"
        table[f"lean_{'yes' if ok else 'no'}_judge_{r['judge'].lower()}"] += 1
    base.update(accepted=len(accepted), accepted_pass_lean=sum(own.values()),
                chain_holds=sum(chain.values()),
                chain_holds_ids=sorted(s for s in chain if chain[s]),
                wrong_in_library=sorted(s for s in own if not own[s]),
                sound_curve=sound_curve, own_proof_curve=own_curve,
                proofs_with_a_block=len(asked), in_loop=table,
                lean_proved_any=sum(v == "proved" for v in audit.values()))
    return base


def judge_on_log(arm: str, seeds) -> dict:
    out = {"by_seed": {}}
    fa_num, fa_den, fr_num, fr_den = {}, {}, {}, {}
    for seed in seeds:
        rows = common.read_jsonl(common.RUNS / f"judgelog_{swarm.run_name(arm, seed)}.jsonl")
        if not rows or len(rows) != len(swarm.load(arm, seed)):
            continue
        refused = [r for r in rows if r["lean_status"] != "proved"]
        passed = [r for r in rows if r["lean_status"] == "proved"]
        out["by_seed"][str(seed)] = {"refused": len(refused), "yes_on_refused": sum(r["judge"] == "YES" for r in refused),
                                     "passed": len(passed), "no_on_passed": sum(r["judge"] == "NO" for r in passed)}
        for r in refused:
            fa_den[r["lemma"]] = fa_den.get(r["lemma"], 0) + 1
            fa_num[r["lemma"]] = fa_num.get(r["lemma"], 0) + (r["judge"] == "YES")
        for r in passed:
            fr_den[r["lemma"]] = fr_den.get(r["lemma"], 0) + 1
            fr_num[r["lemma"]] = fr_num.get(r["lemma"], 0) + (r["judge"] == "NO")
    if out["by_seed"]:
        refused, passed = sum(fa_den.values()), sum(fr_den.values())
        out["pooled"] = {
            "seeds": sorted(out["by_seed"]),
            "refused": refused, "yes_on_refused": sum(fa_num.values()),
            "false_accept": round(sum(fa_num.values()) / refused, 4) if refused else None,
            "false_accept_band": rate_band(fa_num, fa_den),
            "passed": passed, "no_on_passed": sum(fr_num.values()),
            "false_reject": round(sum(fr_num.values()) / passed, 4) if passed else None,
            "false_reject_band": rate_band(fr_num, fr_den),
            "lemmas_with_a_passed_proof": len(fr_den)}
    return out


def mean(xs) -> float | None:
    xs = list(xs)
    return round(float(np.mean(xs)), 3) if xs else None


def experiment_2(rates: dict) -> dict:
    runs = {}
    for seed in range(5):
        for arm in [f"swarm-{k}" for k in KS] + ["noclaim-4"]:
            if (r := swarm_run(arm, seed)):
                runs[swarm.run_name(arm, seed)] = r
        if (r := judge_run("judge-4", seed)):
            runs[swarm.run_name("judge-4", seed)] = r

    def scored(arm):
        return [runs[n] for s in SCORED_SEEDS if (n := swarm.run_name(arm, s)) in runs and runs[n]["complete"]]

    by_k = {}
    for k in KS:
        rs = scored(f"swarm-{k}")
        if rs:
            by_k[str(k)] = {"seeds": [r["seed"] for r in rs],
                            "final_by_seed": [r["final"] for r in rs], "final_mean": mean(r["final"] for r in rs),
                            "half_time_by_seed": [r["half_time"] for r in rs],
                            "half_time_mean": mean(r["half_time"] for r in rs),
                            "agent_steps_at_half_mean": mean(r["agent_steps_at_half"] for r in rs),
                            "rounds_by_seed": [r["rounds"] for r in rs],
                            "raced_steps_mean": mean(r["raced_steps"] for r in rs),
                            "repeated_blocks_mean": mean(r["repeated_blocks"] for r in rs),
                            "proofs_lost_to_a_race": sum(r["proofs_lost_to_a_race"] for r in rs)}
    out = {"budget": swarm.budget(), "lemmas": len(swarm.lemmas()), "runs": runs, "by_k": by_k}

    judges = [r for r in scored("judge-4") if r.get("audited")]
    if judges:
        accepted = sum(r["accepted"] for r in judges)
        out["judge_4"] = {
            "seeds": [r["seed"] for r in judges],
            "final_by_seed": [r["final"] for r in judges], "final_mean": mean(r["final"] for r in judges),
            "accepted": accepted, "accepted_pass_lean": sum(r["accepted_pass_lean"] for r in judges),
            "accepted_pass_lean_share": round(sum(r["accepted_pass_lean"] for r in judges) / accepted, 4) if accepted else None,
            "chain_holds": sum(r["chain_holds"] for r in judges),
            "chain_holds_share": round(sum(r["chain_holds"] for r in judges) / accepted, 4) if accepted else None,
            "chain_holds_by_seed": [r["chain_holds"] for r in judges],
            "in_loop": {key: sum(r["in_loop"][key] for r in judges) for key in judges[0]["in_loop"]},
            "rounds_by_seed": [r["rounds"] for r in judges]}
    out["judge_on_swarm_4_log"] = judge_on_log("swarm-4", range(5))
    scored_log = judge_on_log("swarm-4", SCORED_SEEDS).get("pooled")
    out["judge_on_swarm_4_log"]["scored"] = scored_log

    if judges and scored_log:
        loop = out["judge_4"]["in_loop"]
        out["judge_both_ways"] = {
            "what": "every proof the judge was asked about, judge-4's own and swarm-4's, scored seeds pooled",
            "lean_accepts": {"judge_yes": loop["lean_yes_judge_yes"] + scored_log["passed"] - scored_log["no_on_passed"],
                             "judge_no": loop["lean_yes_judge_no"] + scored_log["no_on_passed"]},
            "lean_refuses": {"judge_yes": loop["lean_no_judge_yes"] + scored_log["yes_on_refused"],
                             "judge_no": loop["lean_no_judge_no"] + scored_log["refused"] - scored_log["yes_on_refused"]}}

    noclaim = scored("noclaim-4")
    if noclaim:
        out["noclaim_4"] = {"seeds": [r["seed"] for r in noclaim],
                            "final_by_seed": [r["final"] for r in noclaim],
                            "final_mean": mean(r["final"] for r in noclaim),
                            "half_time_by_seed": [r["half_time"] for r in noclaim],
                            "raced_steps_mean": mean(r["raced_steps"] for r in noclaim),
                            "repeated_blocks_mean": mean(r["repeated_blocks"] for r in noclaim),
                            "lemmas_tried_by_seed": [r["lemmas_tried"] for r in noclaim]}

    # Per lemma: the rate experiment 1 gave, and what the Lean-checked swarm runs saw.
    lemma_rows = {}
    for l in swarm.lemmas():
        tries = [r for name, run in runs.items() if name.startswith("swarm-") and run["seed"] in SCORED_SEEDS
                 for r in swarm.load(run["arm"], run["seed"]) if r["lemma"] == l["id"]]
        lemma_rows[l["id"]] = {"name": l["name"], "deps": l["deps"],
                               "exp1_successes": rates.get(l["id"], {}).get("successes"),
                               "exp1_samples": rates.get(l["id"], {}).get("samples"),
                               "swarm_attempts": len(tries),
                               "swarm_successes": sum(r["status"] == "proved" for r in tries)}
    out["by_lemma"] = lemma_rows
    # The lemmas ready at the start, and what the Lean-checked swarms of the scored seeds made of them.
    front = swarm.ready_front(set())
    lean_runs = [r for n, r in runs.items() if n.startswith("swarm-") and r["seed"] in SCORED_SEEDS and r["complete"]]
    stuck = [i for i in front if lemma_rows[i]["swarm_successes"] == 0]
    out["front"] = {
        "initial": front, "initial_width": len(front), "runs": len(lean_runs),
        "proved_in_some_run": [i for i in front if lemma_rows[i]["swarm_successes"] > 0],
        "never_proved": stuck,
        "attempts_on_never_proved": sum(lemma_rows[i]["swarm_attempts"] for i in stuck),
        "tries_per_never_proved_lemma_in_a_run": mean(r["attempts"].get(i, 0) for r in lean_runs for i in stuck),
        "lemmas_ever_tried": sorted({i for r in lean_runs for i in r["attempts"]}),
        "lemmas_ever_proved": sorted({i for r in lean_runs for i in r["library"]}),
        "max_front_width": max((max(r["ready"]) for r in lean_runs), default=None)}
    return out


def dynamics_report(rates: dict, exp2: dict) -> dict:
    p = {i: rates[i]["p_smoothed"] for i in rates if i.startswith("N")}
    if len(p) < len(swarm.lemmas()):
        return {}
    out = {"rates": p, "rate_rule": "(successes + 0.5) / (samples + 1) over the sample arm's draws, seeds 0 and 1",
           "dice_runs": DICE_RUNS, "by_k": {}}
    front = exp2.get("front", {})
    if front.get("never_proved"):
        samples = rates[front["never_proved"][0]]["samples"]
        low = dynamics.smoothed_rate(0, samples)
        tries = front["tries_per_never_proved_lemma_in_a_run"]
        out["the_half"] = {
            "rate_given_to_a_lemma_never_proved": round(low, 4), "samples": samples,
            "lemmas_at_that_rate": sum(rates[i]["successes"] == 0 for i in p),
            "tries_in_a_run": tries,
            "chance_the_model_gives_it_in_a_run": round(1 - (1 - low) ** tries, 3),
            "stuck_front_lemmas": len(front["never_proved"]),
            "lemmas_expected_from_them": round(len(front["never_proved"]) * (1 - (1 - low) ** tries), 2)}
        # What the swarms then measured on the front lemmas that experiment 1 never proved.
        zero = [i for i in front["initial"] if rates[i]["successes"] == 0]
        asked = sum(exp2["by_lemma"][i]["swarm_attempts"] for i in zero)
        won = sum(exp2["by_lemma"][i]["swarm_successes"] for i in zero)
        out["the_half"]["in_the_swarms"] = {
            "front_lemmas_never_proved_in_experiment_1": len(zero), "swarm_attempts": asked, "swarm_successes": won,
            "rate": round(won / asked, 5) if asked else None, "one_in": round(asked / won) if won else None,
            "the_half_said_one_in": round(1 / low)}
    # The same model with the half taken out: a lemma never proved in experiment 1 gets a chance of 0.
    p_raw = {i: rates[i]["successes"] / rates[i]["samples"] for i in p}
    out["rates_without_the_half"] = {i: round(v, 4) for i, v in p_raw.items()}
    for k in KS:
        model = dynamics.stock_flow(p, k)
        dice = dynamics.simulate(p, k, runs=DICE_RUNS, seed=k)
        entry = {"model": {key: [round(float(v), 3) for v in model[key]] for key in ("proved", "ready", "open")},
                 "model_agent_steps": model["agent_steps"],
                 "model_final": round(model["proved"][-1], 2),
                 "dice": {"mean": [round(float(v), 3) for v in dice.mean(axis=0)],
                          "p05": [float(v) for v in np.percentile(dice, 5, axis=0)],
                          "p95": [float(v) for v in np.percentile(dice, 95, axis=0)]},
                 "dice_final_mean": round(float(dice[:, -1].mean()), 2),
                 "dice_final_p05_p95": [float(np.percentile(dice[:, -1], 5)), float(np.percentile(dice[:, -1], 95))]}
        measured = [exp2["runs"][n]["curve"] for s in SCORED_SEEDS
                    if (n := swarm.run_name(f"swarm-{k}", s)) in exp2["runs"] and exp2["runs"][n]["complete"]]
        if measured:
            entry["measured_final_mean"] = mean(c[-1] for c in measured)
            entry["gap"] = {key: round(v, 3) for key, v in dynamics.curve_gap(model["proved"], measured).items()}
            entry["gap_of_dice_mean"] = {key: round(v, 3) for key, v in
                                         dynamics.curve_gap(list(dice.mean(axis=0)), measured).items()}
            raw = dynamics.stock_flow(p_raw, k)
            entry["without_the_half"] = {
                "proved": [round(float(v), 3) for v in raw["proved"]], "final": round(raw["proved"][-1], 2),
                "gap": {key: round(v, 3) for key, v in dynamics.curve_gap(raw["proved"], measured).items()}}
            finals = [c[-1] for c in measured]
            entry["measured_inside_dice_band"] = all(
                entry["dice_final_p05_p95"][0] <= f <= entry["dice_final_p05_p95"][1] for f in finals)
        out["by_k"][str(k)] = entry
    log_rates = exp2["judge_on_swarm_4_log"].get("scored")
    if log_rates and log_rates["false_accept"] is not None and "judge_4" in exp2:
        fr = log_rates["false_reject"] or 0.0
        model = dynamics.stock_flow(p, 4, false_accept=log_rates["false_accept"], false_reject=fr)
        measured = [exp2["runs"][swarm.run_name("judge-4", s)] for s in exp2["judge_4"]["seeds"]]
        out["judge_4"] = {
            "false_accept": log_rates["false_accept"], "false_reject": fr,
            "model": {key: [round(float(v), 3) for v in model[key]] for key in ("proved", "wrong")},
            "model_final": round(model["proved"][-1], 2), "model_wrong_final": round(model["wrong"][-1], 2),
            "measured_final_mean": mean(r["final"] for r in measured),
            "measured_wrong_final_mean": mean(len(r["wrong_in_library"]) for r in measured),
            "gap": {key: round(v, 3) for key, v in
                    dynamics.curve_gap(model["proved"], [r["curve"] for r in measured]).items()}}
    return out


# ---- the expectations -----------------------------------------------------------------------

def score(a: dict) -> dict:
    """Each expectation against the runs. A verdict rests on the scored seeds that ran whole;
    ``seeds`` names them, and ``both_seeds`` is false where the second one is missing."""
    e1, e2, dyn = a["experiment_1"], a["experiment_2"], a["dynamics"]
    verdicts = {}

    def put(key, ok, measured, seeds=()):
        seeds = sorted(int(s) for s in seeds)
        whole = seeds == sorted(SCORED_SEEDS)
        if ok is not None and not whole:
            measured += f" [seed {', '.join(map(str, seeds))} alone]"
        verdicts[key] = {"verdict": "not scored" if ok is None else ("met" if ok else "missed"),
                         "measured": measured, "seeds": seeds, "both_seeds": whole}

    def arm_seeds(arm):
        return e1[arm].get("seeds_in_mean", [])

    def by_seed(arm):
        return ", ".join(str(e1[arm]["by_seed"][str(s)]["proved"]) for s in arm_seeds(arm))

    def band_text(b):
        return f"{b[0]:g} to {b[1]:g}"

    six = arm_seeds("samples")
    if six:
        m, o = e1["one_shot"]["mean"], None
        put("E1", 3 <= m <= 12, f"{m:g} of 72 (by seed {by_seed('one_shot')}; band {band_text(e1['one_shot']['band'])})", six)
        m, o = e1["samples"]["mean"], e1["one_shot"]["mean"]
        put("E2", 8 <= m <= 22 and m >= 1.5 * o,
            f"{m:g} of 72 (by seed {by_seed('samples')}; band {band_text(e1['samples']['band'])}); "
            + (f"{round(m / o, 2):g} times the one-shot count" if o else "the one-shot count is 0"), six)
        gaps = [a["floor"]["proved"] - e1["samples"]["by_seed"][str(s)]["proved"] for s in six]
        put("E4", all(g >= 35 for g in gaps), f"the floor's {a['floor']['proved']} minus the six samples, by seed: {gaps}", six)
        r = e1["sample_replies"]
        put("E6", r["screened_share"] <= 0.05 and r["timeout_share"] <= 0.02,
            f"screened {r['screened_share']:.1%}, timeouts {r['timeout_share']:.1%} of {r['replies']} replies", six)
    else:
        for key in ("E1", "E2", "E4", "E6"):
            put(key, None, "no whole sample arm")
    d = e1["feedback_minus_samples"]
    if d.get("seeds_in_mean"):
        put("E3", d["mean"] <= 4, f"feedback minus samples: {d['mean']:+g} statements "
                                  f"(band {d['band'][0]:+g} to {d['band'][1]:+g})", d["seeds_in_mean"])
        b = e1["beyond_floor"]["model_proved"]
        put("E5", len(b) <= 3, f"{len(b)} of the 10: {b}", d["seeds_in_mean"])
    else:
        put("E3", None, "no whole feedback arm")
        put("E5", None, "no whole feedback arm")

    def whole_seeds(*arms):
        """Scored seeds on which every one of these runs is whole (and, for the judge, audited)."""
        def ok(arm, s):
            r = e2["runs"].get(swarm.run_name(arm, s))
            return bool(r) and r["complete"] and (not arm.startswith("judge") or r.get("audited", False))
        return [s for s in SCORED_SEEDS if all(ok(arm, s) for arm in arms)]

    def over(arm, field, seeds):
        return round(float(np.mean([e2["runs"][swarm.run_name(arm, s)][field] for s in seeds])), 3)

    seeds = whole_seeds("swarm-1", "swarm-8")
    if seeds:
        h1, h8 = over("swarm-1", "half_time", seeds), over("swarm-8", "half_time", seeds)
        put("E7", h1 / h8 >= 3, f"half time {h1:g} rounds with 1 agent, {h8:g} with 8: a ratio of {round(h1 / h8, 2):g}", seeds)
    else:
        put("E7", None, "no seed with swarm-1 and swarm-8 whole")
    seeds = whole_seeds("swarm-1", "swarm-4", "swarm-8")
    if seeds:
        f1, f4, f8 = (over(f"swarm-{k}", "final", seeds) for k in (1, 4, 8))
        put("E8", abs(f1 - f8) <= 3 and 3 <= f4 <= 12,
            f"final library {f1:g} (1 agent), {f4:g} (4), {f8:g} (8) of 29", seeds)
    else:
        put("E8", None, "no seed with swarm-1, swarm-4 and swarm-8 whole")
    seeds = whole_seeds("judge-4", "swarm-4")
    if seeds:
        judges = [e2["runs"][swarm.run_name("judge-4", s)] for s in seeds]
        fj, f4 = over("judge-4", "final", seeds), over("swarm-4", "final", seeds)
        accepted, passing = sum(r["accepted"] for r in judges), sum(r["accepted_pass_lean"] for r in judges)
        chain = sum(r["chain_holds"] for r in judges)
        share = passing / accepted if accepted else 0.0          # nothing accepted: nothing passes
        put("E9", fj >= 2 * f4 and share <= 0.40,
            f"judge-4's library ends at {fj:g}, swarm-4's at {f4:g}; "
            f"{passing} of {accepted} accepted proofs pass Lean ({share:.0%})", seeds)
        chain_share = chain / accepted if accepted else 0.0
        put("E10", chain_share <= 1 / 3,
            f"{chain} of {accepted} library lemmas have a chain that holds ({chain_share:.0%})", seeds)
    else:
        put("E9", None, "no seed with judge-4 and swarm-4 whole")
        put("E10", None, "no whole judge-4 run")
    jl = e2["judge_on_swarm_4_log"].get("scored")
    if jl:
        fa, fr = jl["false_accept"], jl["false_reject"]
        if fr is None:
            put("E11", None, f"YES to {jl['yes_on_refused']} of {jl['refused']} refused proofs ({fa:.0%}); "
                             "Lean accepted no proof, so the second half has nothing to count")
        else:
            fab, frb = jl["false_accept_band"], jl["false_reject_band"]
            put("E11", fa >= 0.10 and fr >= 0.30,
                f"YES to {jl['yes_on_refused']} of {jl['refused']} proofs Lean refused ({fa:.0%}, band {fab[0]:.0%} to {fab[1]:.0%}); "
                f"NO to {jl['no_on_passed']} of {jl['passed']} proofs Lean accepted ({fr:.0%}, band {frb[0]:.0%} to {frb[1]:.0%})",
                jl["seeds"])
    else:
        put("E11", None, "the judge never read a whole swarm-4 log")
    per_k = {k: whole_seeds(f"swarm-{k}") for k in KS}
    if dyn and all(per_k[k] and "gap" in dyn["by_k"].get(str(k), {}) for k in KS):
        gaps = {k: dyn["by_k"][str(k)]["gap"] for k in KS}
        above = sum(g["final_gap"] > 0 for g in gaps.values())
        fewest = min(per_k.values(), key=len)
        text = ("mean absolute gap " + ", ".join(f"{g['mean_abs_gap']:.2f} (k={k})" for k, g in gaps.items())
                + f" lemmas; the model ends above the measured count for {above} of 4 k")
        short = [k for k in KS if per_k[k] != list(SCORED_SEEDS)]
        if short and len(short) < len(KS):                # some k have both seeds, some one: name which
            text += f" (k={', '.join(map(str, short))} on fewer seeds)"
        put("E12", all(g["mean_abs_gap"] <= 3 for g in gaps.values()) and above >= 3, text, fewest)
    else:
        put("E12", None, "some k has no whole swarm run")
    return verdicts


def clock() -> dict:
    path = common.RUNS / "clock.json"
    if not path.exists():
        return {}
    import run_all                                        # the plan only; no model is loaded

    c = json.loads(path.read_text())
    steps, last = [], 0.0
    for s in c["steps"]:                                  # a step's span runs from the end of the one before it
        steps.append({**s, "span_minutes": round(s["clock_minutes_at_end"] - last, 2)})
        last = s["clock_minutes_at_end"]
    ran = {(s["step"], s["seed"]) for s in c["steps"]}
    planned = run_all.steps(0) + run_all.SEED_1
    out = {"hard_minutes": c["hard_minutes"], "minutes_used": c.get("minutes_used"), "starts": len(c["starts"]),
           "steps": steps, "cut": [f"{s['step']} seed {s['seed']}" for s in c["steps"] if not s["complete"]],
           "planned": [f"{n} seed {s}" for n, s in planned],
           "never_started": [f"{n} seed {s}" for n, s in planned if (n, s) not in ran],
           "seed_1_order": [n for n, _ in run_all.SEED_1]}
    by = {(s["step"], s["seed"]): s["span_minutes"] for s in steps if s["complete"]}
    out["seed_1_over_seed_0"] = {n: round(by[(n, 1)] / by[(n, 0)], 2) for n, _ in run_all.steps(0)
                                 if (n, 0) in by and (n, 1) in by}
    if c.get("guards"):
        out["peak_rss_gb"] = max(g["peak_rss_gb"] for g in c["guards"])
        out["peak_metal_gb"] = max(g["peak_metal_gb"] for g in c["guards"])
        out["model_calls"] = sum(g["model_calls"] for g in c["guards"])
        out["model"] = c["guards"][-1]["model"]
    return out


def pace() -> dict:
    """Lean's time per check, by seed: how a loaded machine shows in the logs."""
    out = {}
    for seed in SCORED_SEEDS:
        names = [f"sample_s{seed}", f"feedback_s{seed}"] + [swarm.run_name(f"swarm-{k}", seed) for k in KS]
        t = sorted(r["check_seconds"] for n in names for r in log(n) if r.get("check_seconds"))
        rows = [r for n in names for r in log(n)]
        if t:
            out[str(seed)] = {"checks": len(t), "median_seconds": round(t[len(t) // 2], 2),
                              "p90_seconds": round(t[int(0.9 * len(t))], 2), "max_seconds": round(t[-1], 2),
                              "over_10_seconds": sum(x > 10 for x in t),
                              "timeouts": sum(r.get("status") == "timeout" for r in rows)}
            sample = log(f"sample_s{seed}")
            if sample:
                out[str(seed)]["sample_gen_seconds_per_reply"] = round(sum(r["gen_seconds"] for r in sample) / len(sample), 2)
                out[str(seed)]["sample_mean_tokens"] = round(sum(r["tokens"] for r in sample) / len(sample), 1)
    path = common.RUNS / "machine_load.log"
    if path.exists():
        loads = [float(line.split()[2]) for line in path.read_text().splitlines() if line and line[0].isdigit()]
        if loads:
            out["load_average"] = {"readings": len(loads), "min": min(loads), "max": max(loads), "cores": 10,
                                   "file": "results/runs/machine_load.log"}
    return out


def main() -> None:
    guard = common.Guard("analyse.py")
    floor_report = floor()
    rates = one_shot_rates()
    exp2 = experiment_2(rates)
    analysis = {
        "statements": {"all": len(all_ids()), **by_set(all_ids())},
        "scored_seeds": list(SCORED_SEEDS),
        "floor": floor_report,
        "experiment_1": experiment_1(floor_report),
        "one_shot_by_statement": rates,
        "experiment_2": exp2,
        "dynamics": dynamics_report(rates, exp2),
        "clock": clock(),
        "pace": pace(),
    }
    if (common.RESULTS / "timeouts.json").exists():
        t = common.read_results("timeouts")
        analysis["timeouts"] = {k: t[k] for k in ("cap_seconds_in_the_runs", "cap_seconds_now", "timeouts", "now", "by_run")}
        analysis["timeouts"]["proved_now"] = [{k: r[k] for k in ("run", "id")} for r in t["proved_now"]]
    expectations = common.read_results("expectations")
    verdicts = score(analysis)
    scored = {"scored_on_seeds": list(SCORED_SEEDS),
              "verdicts": {key: {"expect": expectations["expectations"][key]["expect"], **verdicts[key]}
                           for key in expectations["expectations"]}}
    analysis["guard"] = guard.report()
    common.write_results("analysis", analysis)
    common.write_results("scored", scored)
    for key, v in scored["verdicts"].items():
        print(f"{key}: {v['verdict']:10s} {v['measured']}")


if __name__ == "__main__":
    main()
