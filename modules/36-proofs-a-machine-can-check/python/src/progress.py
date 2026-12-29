"""Print a table from the run logs, at any time, with no model.

    uv run python src/progress.py
"""

from __future__ import annotations

import json
import time

import common
import statements
import swarm


def exp1_table() -> None:
    n = len(statements.everything())
    floor = common.read_jsonl(common.RUNS / "floor.jsonl")
    print(f"{'run':16s} {'attempts':>8s} {'statements':>10s} {'proved':>7s} {'one-shot':>9s} {'minutes':>8s}")
    if floor:
        proved = {r["statement"] for r in floor if r["status"] == "proved"}
        print(f"{'floor':16s} {len(floor):8d} {len({r['statement'] for r in floor}):10d} {len(proved):7d}")
    for path in sorted(common.RUNS.glob("sample_s*.jsonl")) + sorted(common.RUNS.glob("feedback_s*.jsonl")):
        rows = common.read_jsonl(path)
        if not rows:
            continue
        seen = {r["statement"] for r in rows}
        proved = {r["statement"] for r in rows if r["status"] == "proved"}
        first = sum(1 for r in rows if r["k"] == 0 and r["status"] == "proved")
        minutes = (max(r["wall"] for r in rows) - min(r["wall"] for r in rows)) / 60
        print(f"{path.stem:16s} {len(rows):8d} {len(seen):7d}/{n:<2d} {len(proved):7d} {first:9d} {minutes:8.1f}")


def swarm_table() -> None:
    total = len(swarm.lemmas())
    print(f"\n{'run':16s} {'rounds':>6s} {'steps':>6s} {'in library':>10s} {'Lean-proved':>11s} {'minutes':>8s}")
    for path in sorted(common.RUNS.glob("*-*_s*.jsonl")):
        if path.stem.startswith("judgelog") or ".audit" in path.name:
            continue
        rows = common.read_jsonl(path)
        if not rows:
            continue
        library = {r["lemma"] for r in rows if r["accepted"]}
        lean = sum(1 for r in rows if r["accepted"] and r["status"] == "proved")
        audit = common.read_jsonl(path.with_suffix("").with_suffix(".audit.jsonl")) if "judge" in path.stem else []
        if audit:
            lean = sum(1 for r in audit if r["accepted"] and r["lean_status"] == "proved")
        minutes = (max(r["wall"] for r in rows) - min(r["wall"] for r in rows)) / 60
        print(f"{path.stem:16s} {max(r['round'] for r in rows) + 1:6d} {len(rows):6d} "
              f"{len(library):7d}/{total:<2d} {lean if (audit or 'judge' not in path.stem) else '?':>11} {minutes:8.1f}")
    for path in sorted(common.RUNS.glob("judgelog_*.jsonl")):
        rows = common.read_jsonl(path)
        ok = [r for r in rows if r["lean_status"] == "proved"]
        bad = [r for r in rows if r["lean_status"] != "proved"]
        fa = sum(r["judge"] == "YES" for r in bad)
        fr = sum(r["judge"] == "NO" for r in ok)
        print(f"{path.stem}: judge said YES to {fa} of {len(bad)} proofs Lean refused, "
              f"NO to {fr} of {len(ok)} proofs Lean accepted")


def main() -> None:
    exp1_table()
    swarm_table()
    clock = common.RUNS / "clock.json"
    if clock.exists():
        c = json.loads(clock.read_text())
        print(f"\nclock: {(time.time() - c['start_wall']) / 60:.1f} min since the first start, "
              f"hard stop at {c['hard_minutes']} min; steps done: "
              + ", ".join(f"{s['step']} s{s['seed']}{'' if s['complete'] else ' (cut)'}" for s in c["steps"]))


if __name__ == "__main__":
    main()
