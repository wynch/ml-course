"""Write the explorable's data block from the results files.

Every measured number on ``explorables/36-proofs-a-machine-can-check.html``
comes from the one JSON block this script writes between two marker
comments. Nothing is run again: the block is read from ``results/*.json``,
two run logs, two Lean files and the blueprint in ``data/set_n.json``.

    uv run python src/export_explorable.py
"""

from __future__ import annotations

import json

import common
import kernel
import statements

PAGE = common.MODULE.parents[1] / "explorables" / "36-proofs-a-machine-can-check.html"
START, END = "<!-- data:start -->", "<!-- data:end -->"
OPEN, CLOSE = '<script type="application/json" id="data">', "</script>"

KS = (1, 2, 4, 8)
SEARCH_GOAL = "(A → B) → (B → C) → A → C"       # the 8-step proof the first slide draws
EXCHANGE = ("feedback_s0", "N01")                 # the feedback exchange the README tells


# ---- section 1: the kernel ------------------------------------------------------------------

TERMS = (kernel.Var, kernel.Lam, kernel.App, kernel.Pair, kernel.Fst, kernel.Snd,
         kernel.Inl, kernel.Inr, kernel.Case, kernel.Absurd)
NAMES = {c.__name__: c for c in TERMS + (kernel.Atom, kernel.Imp, kernel.And, kernel.Or, kernel.Bot)}


def proof_tree(context: dict, term) -> dict:
    """One node per rule step, with what the kernel says that step proves.

    A step the kernel refuses carries its message under "error"; the steps
    above it are "blocked", since the kernel stops at the first bad step.
    """
    node = {"rule": type(term).__name__}
    kids = []
    if isinstance(term, kernel.Var):
        node["name"] = term.name
    elif isinstance(term, kernel.Lam):
        node["name"], node["prop"] = term.name, str(term.prop)
        kids = [proof_tree({**context, term.name: term.prop}, term.body)]
    elif isinstance(term, kernel.Case):
        either = kernel.check(context, term.scrutinee)
        kids = [proof_tree(context, term.scrutinee),
                proof_tree({**context, term.left_name: either.left}, term.left),
                proof_tree({**context, term.right_name: either.right}, term.right)]
    else:
        kids = [proof_tree(context, part) for part in vars(term).values() if isinstance(part, TERMS)]
    if any("error" in k or k.get("blocked") for k in kids):
        node["blocked"] = True
    else:
        try:
            node["proves"] = str(kernel.check(context, term))
        except kernel.ProofError as error:
            node["error"] = str(error)
    node["kids"] = kids
    return node


def kernel_block() -> dict:
    k = common.read_results("kernel")
    goals = [{"goal": g["goal"], "found": g["found"], "steps": g["proof_steps"],
              "tried": g["candidates_tried"], "search_s": g["search_seconds"],
              "check_s": g.get("check_seconds")}
             for g in k["goals"]]
    found = next(g for g in k["goals"] if g["goal"] == SEARCH_GOAL)
    term = eval(found["proof"], {"__builtins__": {}}, NAMES)     # our own script's repr of the proof
    assert kernel.size(term) == found["proof_steps"]
    A, B = kernel.A, kernel.B
    # kernel.py's own wrong step: f wants a proof of A and is handed a proof of B
    bad = kernel.Lam("f", kernel.Imp(A, B), kernel.Lam("b", B, kernel.App(kernel.Var("f"), kernel.Var("b"))))
    return {"goals": goals, "cap_s": k["time_cap_seconds"], "shown": SEARCH_GOAL,
            "tree": proof_tree({}, term), "bad_tree": proof_tree({}, bad)}


# ---- section 2: Lean by hand ----------------------------------------------------------------

def goal_states_block() -> dict:
    g = common.read_results("goal_states")
    source = (common.LEAN / g["file"]).read_text().splitlines()
    step_at = {s["line"]: i for i, s in enumerate(g["steps"])}
    lines = [{"text": text, "step": step_at[n]}
             for n, text in enumerate(source, start=1)
             if n >= g["steps"][0]["line"] and text.strip() and text.strip() != "trace_state"]
    assert [l["step"] for l in lines] == list(range(len(g["steps"])))
    return {"file": g["file"], "lines": lines,
            "steps": [{"tactic": s["tactic"], "state": s["state"]} for s in g["steps"]]}


def trust_block() -> list[dict]:
    """The three worthless proofs of 06_trust.lean, each with what Lean said about it."""
    name = "06_trust.lean"
    source = (common.LEAN / name).read_text().splitlines()
    said = {m["line"]: m for m in common.read_results("lean_ladder")["files"][name]["messages"]}

    def at(prefix: str) -> int:
        """Line number (from 1) of the one line that starts with ``prefix``."""
        hits = [n for n, text in enumerate(source, start=1) if text.startswith(prefix)]
        assert len(hits) == 1, prefix
        return hits[0]

    def answer(n: int) -> dict:
        return {"severity": said[n]["severity"], "text": said[n]["text"], "source": said[n]["source"]}

    out = []
    for key, first, last, extra in (("sorry", "theorem fermat", "#print axioms fermat", ["theorem fermat"]),
                                    ("axiom", "axiom anything", "#print axioms one_eq_two", []),
                                    ("statement", '-- "However much', "#print axioms never_in_debt",
                                     ["#eval (2 : Nat) - 5"])):
        code = "\n".join(source[at(first) - 1:at(last) - 1]).strip()
        out.append({"key": key, "code": code, "lean": [answer(at(p)) for p in extra] + [answer(at(last))]})
    return out


# ---- section 3: the arms --------------------------------------------------------------------

def arms_block(a: dict) -> dict:
    e1 = a["experiment_1"]

    def arm(key: str) -> dict:
        d = e1[key]
        seeds = [str(s) for s in d["seeds_in_mean"]]
        return {"mean": d["mean"], "band": d["band"],
                "by_seed": [d["by_seed"][s]["proved"] for s in seeds]}

    f = a["floor"]
    diff = e1["feedback_minus_samples"]
    return {"counts": a["statements"],
            "floor": {"proved": f["proved"], "P": f["by_set"]["P"], "N": f["by_set"]["N"],
                      "grind_alone": f["grind_alone"],
                      "one_liners": len(common.read_results("expectations")["floor_list"])},
            "one_shot": arm("one_shot"), "samples": arm("samples"), "feedback": arm("feedback"),
            "samples_per_statement": e1["samples_per_statement"],
            "feedback_minus_samples": {"mean": diff["mean"], "band": diff["band"]}}


def habits_block(a: dict) -> dict:
    e1 = a["experiment_1"]
    r, h = e1["sample_replies"], e1["sample_habits"]
    return {"replies": r["replies"], "accepted": r["status"]["proved"],
            "iff_statements": h["statements_with_iff"], "replies_on_iff": h["replies_on_iff"],
            "intro_refused_on_iff": h["intro_refused_on_iff"],
            "iff_proved_by_samples": h["iff_statements_proved"],
            "iff_proved_by_floor": h["iff_statements_proved_by_floor"],
            "lean3_marks": h["lean3_marks"],
            "later_tries": e1["feedback_later_tries"]["replies"],
            "later_tries_repeated": e1["feedback_later_tries"]["same_block_as_before"]}


def exchange_block() -> dict:
    run, sid = EXCHANGE
    rows = [r for r in common.read_jsonl(common.RUNS / f"{run}.jsonl") if r["statement"] == sid]
    rows.sort(key=lambda r: r["k"])
    assert rows[-1]["status"] == "proved"
    return {"statement": statements.by_id(sid)["statement"],
            "tries": [{"block": r["block"].strip(), "status": r["status"], "message": r["message"]}
                      for r in rows]}


# ---- section 4: the swarm -------------------------------------------------------------------

def blueprint_block() -> list[dict]:
    lemmas = statements.set_n()
    ids = {l["name"]: l["id"] for l in lemmas}
    return [{"id": l["id"], "name": l["name"], "statement": l["statement"],
             "deps": [ids[d] for d in l["deps"]]} for l in lemmas]


def swarm_block(a: dict) -> dict:
    e2 = a["experiment_2"]
    seeds = a["scored_seeds"]
    runs = {}
    for k in KS:
        for s in seeds:
            r = e2["runs"][f"swarm-{k}_s{s}"]
            assert r["complete"]
            runs[f"swarm-{k}_s{s}"] = {key: r[key] for key in ("final", "curve", "steps")}
    by_k = {str(k): {key: e2["by_k"][str(k)][key] for key in
                     ("final_by_seed", "final_mean", "half_time_mean")} for k in KS}
    front = e2["front"]
    return {"budget": e2["budget"], "seeds": seeds, "runs": runs, "by_k": by_k,
            "front": {key: front[key] for key in
                      ("initial", "never_proved", "attempts_on_never_proved", "lemmas_ever_tried")}}


def judge_block(a: dict) -> dict:
    e2 = a["experiment_2"]
    j, log = e2["judge_4"], e2["judge_on_swarm_4_log"]["scored"]
    let_in, right = {}, {}
    for s in j["seeds"]:
        rows = {(r["round"], r["agent"]): r for r in common.read_jsonl(common.RUNS / f"judge-4_s{s}.jsonl")}
        for audit in common.read_jsonl(common.RUNS / f"judge-4_s{s}.audit.jsonl"):
            key = (audit["lemma"], rows[(audit["round"], audit["agent"])]["block"].strip())
            if audit["accepted"]:
                let_in[key] = let_in.get(key, 0) + 1
            if audit["lean_status"] == "proved":
                right[key] = right.get(key, 0) + 1

    def proofs(counts: dict) -> list[dict]:
        return [{"lemma": sid, "statement": statements.by_id(sid)["statement"], "block": block, "n": n}
                for (sid, block), n in sorted(counts.items())]

    return {"proofs": sum(j["in_loop"].values()), "accepted": j["accepted"],
            "chain_holds": j["chain_holds"], "let_in": proofs(let_in), "right": proofs(right),
            "on_log": {key: log[key] for key in ("refused", "yes_on_refused", "false_accept",
                                                 "false_accept_band", "passed", "no_on_passed",
                                                 "false_reject")},
            "both_ways": {"lean_accepts": e2["judge_both_ways"]["lean_accepts"],
                          "lean_refuses": e2["judge_both_ways"]["lean_refuses"]}}


def dynamics_block(a: dict) -> dict:
    d = a["dynamics"]
    by_k = {}
    for k in KS:
        e = d["by_k"][str(k)]
        by_k[str(k)] = {"proved": e["model"]["proved"], "steps": e["model_agent_steps"],
                        "p05": e["dice"]["p05"], "p95": e["dice"]["p95"],
                        "final": e["model_final"], "dice_final_band": e["dice_final_p05_p95"],
                        "gap_final": e["gap"]["final_gap"]}
    half = d["the_half"]
    return {"rates": d["rates"], "by_k": by_k,
            "the_half": {"samples": half["samples"], "one_in": half["in_the_swarms"]["one_in"],
                         "the_half_said_one_in": half["in_the_swarms"]["the_half_said_one_in"]}}


def build() -> dict:
    a = common.read_results("analysis")
    scored = common.read_results("scored")["verdicts"]
    arms = arms_block(a)
    swarm_ = swarm_block(a)
    kern = kernel_block()
    shown = next(g for g in kern["goals"] if g["goal"] == kern["shown"])
    return {
        "model": a["clock"]["model"]["model"].split("/")[-1].split("@")[0],
        "kernel": kern,
        "goal_states": goal_states_block(),
        "trust": trust_block(),
        "arms": arms,
        "habits": habits_block(a),
        "exchange": exchange_block(),
        "blueprint": blueprint_block(),
        "swarm": swarm_,
        "judge": judge_block(a),
        "dynamics": dynamics_block(a),
        "expectations": {"met": sum(v["verdict"] == "met" for v in scored.values()), "all": len(scored)},
        # What each <lk-predict> on the page reveals.
        "predict": {"search": shown["tried"], "floor": arms["floor"]["proved"],
                    "best_arm": max(arms[key]["mean"] for key in ("one_shot", "samples", "feedback")),
                    "swarm_8": swarm_["by_k"]["8"]["final_mean"]},
    }


def block(data: dict) -> str:
    """The marker comments with the data between them, as it stands in the page."""
    # "<" as <: nothing in the data can then close the <script> element early.
    blob = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("<", "\\u003c")
    return f"{START}\n{OPEN}{blob}{CLOSE}\n{END}"


def inline(html: str, data: dict) -> str:
    """``html`` with its data block replaced."""
    if html.count(START) != 1 or html.count(END) != 1:
        raise SystemExit("data markers not found once each")
    head, rest = html.split(START)
    _, tail = rest.split(END)
    return head + block(data) + tail


def main() -> None:
    data = build()
    PAGE.write_text(inline(PAGE.read_text(), data))
    print(f"wrote {len(block(data)) / 1024:.0f} KB of data into {PAGE.name}")


if __name__ == "__main__":
    main()
