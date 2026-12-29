"""Compile the Lean files of section 2 and record what Lean answers.

Writes results/lean_ladder.json (every message of every file in lean/, and
of the two exercise files) and results/goal_states.json (the goal state
after each tactic of the induction proof in lean/03_goal_states.lean). The
README prints these; the explorable replays the second.

    uv run python src/lean_ladder.py
"""

from __future__ import annotations

import common
import lean_check


def compile_file(path) -> dict:
    result = lean_check.compile_source(path.read_text())
    lines = path.read_text().split("\n")
    return {"file": path.name, "exit": result["exit"], "seconds": result["seconds"],
            "messages": [{"line": m["pos"]["line"], "severity": m["severity"], "text": m["data"],
                          "source": lines[m["pos"]["line"] - 1].strip() if 0 < m["pos"]["line"] <= len(lines) else ""}
                         for m in result["messages"]]}


def goal_states(report: dict, path) -> dict:
    """Pair each tactic line of the proof with the state Lean printed after it."""
    lines = path.read_text().split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("theorem"))
    printed = {m["line"]: m["text"] for m in report["messages"] if m["severity"] == "information"}
    steps = []
    for i in range(start, len(lines)):
        text = lines[i].strip()
        if not text or text == "trace_state":
            continue
        following = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if following == "trace_state":
            state = printed[i + 2]                      # messages count lines from 1
        elif text.endswith("with"):
            state = None                                # the cases follow, one goal each
        else:
            state = "no goals"                          # this tactic closed its case
        steps.append({"line": i + 1, "tactic": None if i == start else text,
                      "statement": text if i == start else None, "state": state})
    return {"file": path.name, "what": "the goal state after each tactic, as printed by trace_state; "
            "'no goals' where the tactic closed its case; null where the cases follow one by one",
            "lean": lean_check.lean_version(), "steps": steps}


def main() -> None:
    if not lean_check.AVAILABLE:
        raise SystemExit(lean_check.WHY_NOT)
    files = sorted(common.LEAN.glob("*.lean"))
    files += [common.MODULE / "exercises" / "exercise_b_proofs.lean",
              common.MODULE / "solutions" / "solution_b_proofs.lean"]
    reports = {}
    for path in files:
        if not path.exists():
            continue
        reports[path.name] = compile_file(path)
        kinds = [m["severity"] for m in reports[path.name]["messages"]]
        print(f"{path.name}: exit {reports[path.name]['exit']}, {kinds.count('error')} errors, "
              f"{kinds.count('warning')} warnings, {kinds.count('information')} answers")
    common.write_results("lean_ladder", {"lean": lean_check.lean_version(), "files": reports})
    trace = common.LEAN / "03_goal_states.lean"
    common.write_results("goal_states", goal_states(reports[trace.name], trace))


if __name__ == "__main__":
    main()
