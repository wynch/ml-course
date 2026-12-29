"""Every block the runs logged as a timeout, given to Lean again with time to spare.

The checker stops Lean after 20 seconds of wall clock. Seed 0 never came
near that: its slowest check took 5 seconds. While seed 1 ran, other jobs held
every processor of the machine, Lean took up to the full 20 seconds on
files it answers in one, and some replies were logged as ``timeout`` that
were not slow proofs at all. The run logs stay as they are. This script
builds each such file again, as the run built it, and lets Lean take up to
180 seconds; what Lean says goes to results/timeouts.json. No model.

    uv run python src/recheck.py
"""

from __future__ import annotations

import common
import lean_check
import prompt
import statements

CAP_NOW = 180.0


def timed_out() -> list[dict]:
    """One job per logged timeout: where it was, the reply, the library its file was built on."""
    jobs = []
    for path in sorted(common.RUNS.glob("*.jsonl")):
        name = path.name.removesuffix(".jsonl")
        if name.startswith(("pilot", "probe", "floor", "judgelog")):
            continue
        rows = common.read_jsonl(path)
        if name.endswith(".audit"):                       # the judge's runs: Lean spoke in the audit only
            replies = {(r["round"], r["agent"]): r for r in common.read_jsonl(common.RUNS / f"{name[:-6]}.jsonl")}
            for r in rows:
                if r["lean_status"] == "timeout":
                    run = replies[(r["round"], r["agent"])]
                    jobs.append({"run": name, "where": {"round": r["round"], "agent": r["agent"]},
                                 "id": r["lemma"], "reply": run["reply"], "library": run["library"]})
            continue
        for r in rows:
            if r.get("status") != "timeout":
                continue
            if "lemma" in r:
                jobs.append({"run": name, "where": {"round": r["round"], "agent": r["agent"]},
                             "id": r["lemma"], "reply": r["reply"], "library": r["library"]})
            else:
                jobs.append({"run": name, "where": {"k": r["k"]}, "id": r["statement"],
                             "reply": r["reply"], "library": None})
    return jobs


def main() -> None:
    guard = common.Guard("recheck.py")
    rows, by_run = [], {}
    for job in timed_out():
        block = prompt.extract(job["reply"])
        result = lean_check.check(statements.problem(statements.by_id(job["id"]), job["library"]), block,
                                  timeout=CAP_NOW)
        rows.append({"run": job["run"], **job["where"], "id": job["id"], "block": lean_check.clean(block),
                     "logged": "timeout", "now": result["status"], "seconds_now": result["seconds"],
                     "message_now": (result["message"] or "")[:200]})
        entry = by_run.setdefault(job["run"], {"timeouts": 0, "now": {}})
        entry["timeouts"] += 1
        entry["now"][result["status"]] = entry["now"].get(result["status"], 0) + 1
        print(job["run"], job["id"], job["where"], "->", result["status"], f"{result['seconds']:.1f} s", flush=True)
    now: dict[str, int] = {}
    for r in rows:
        now[r["now"]] = now.get(r["now"], 0) + 1
    common.write_results("timeouts", {
        "cap_seconds_in_the_runs": lean_check.TIMEOUT_S, "cap_seconds_now": CAP_NOW,
        "timeouts": len(rows), "now": now, "proved_now": [r for r in rows if r["now"] == "proved"],
        "by_run": by_run, "rows": rows, "guard": guard.report()})
    print(f"{len(rows)} logged timeouts; with {CAP_NOW:.0f} s: {now}")


if __name__ == "__main__":
    main()
