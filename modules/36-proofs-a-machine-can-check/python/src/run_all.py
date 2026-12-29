"""The official runs, under one clock and one lock.

Seed 0 ran in the order the predictions named: the sample arm, the feedback
arm, swarm-1, swarm-4, the judge on swarm-4's log, judge-4 and its audit,
swarm-2, swarm-8. Seed 1 ran in the order of SEED_1 below, which says why.
Then extras if time is left: noclaim-4 on both seeds, then a third seed.
The clock starts at the first call and is kept in results/runs/clock.json,
so a restart does not get new time. At the hard stop the script finishes
the round in hand and exits; every log is usable as it stands. A launch
that is killed writes no memory reading: only one that ends by itself does.

    caffeinate -i uv run python src/run_all.py
"""

from __future__ import annotations

import argparse
import json
import time

import common
import prove
import swarm

HARD_MINUTES = 118.0        # stop here; the owner's cap is 120
SEEDS = (0, 1)
CLOCK = common.RUNS / "clock.json"


def steps(seed: int) -> list[tuple]:
    return [("sample", seed), ("feedback", seed), ("swarm-1", seed), ("swarm-4", seed),
            ("judgelog swarm-4", seed), ("judge-4", seed), ("swarm-2", seed), ("swarm-8", seed)]


# Seed 1 did not get the machine seed 0 had: from minute 46 other jobs held every processor
# (load average 30 to 45 on 10 cores) and its sample arm was taking twice as long as seed
# 0's, so at that pace the planned order could not end inside the cap. At minute 60, during that sample arm
# and before any other seed-1 result existed, the rest of seed 1 was put in this order: the
# runs that six expectations wait on first, then the feedback arm, which costs the most and
# was the least likely to change a verdict (E3 fails only if feedback beats samples by 7 or
# more in seed 1; in seed 0 it was 2). The feedback arm starts only if it would fit.
SEED_1 = [(name, 1) for name in ("sample", "swarm-4", "judgelog swarm-4", "judge-4", "swarm-8",
                                 "swarm-1", "swarm-2", "feedback")]
FIT_FIRST = [("feedback", 1)]


# With time to spare: noclaim-4 on the two seeds, then a third seed. (The first launch held
# only the noclaim runs; the third seed was added while the planned seeds ran, for the time
# they would leave. The predictions are scored on seeds 0 and 1.) An extra run starts only
# if the same run on seed 0 would fit in the time left. noclaim-4 has no such timing, so it
# starts while any time is left and may be cut.
EXTRAS = [("noclaim-4", 0), ("noclaim-4", 1)] + steps(2) + [("noclaim-4", 2)]


def run_step(model, name: str, seed: int, deadline: float) -> bool:
    if name == "sample":
        return prove.run_sample(model, seed, deadline=deadline)
    if name == "feedback":
        return prove.run_feedback(model, seed, deadline=deadline)
    if name.startswith("judgelog"):
        return swarm.judge_log(model, name.split()[1], seed, deadline=deadline)
    done = swarm.run_swarm(model, name, seed, deadline=deadline)
    if done and name.startswith("judge"):
        swarm.audit(name, seed)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=HARD_MINUTES)
    args = ap.parse_args()
    import model as model_module

    with common.gpu_lock("module 36 official runs: experiments 1 and 2, two seeds"):
        if CLOCK.exists():
            clock = json.loads(CLOCK.read_text())
        else:
            clock = {"start_wall": time.time(), "hard_minutes": args.minutes, "starts": [], "steps": []}
        clock["starts"].append(round(time.time(), 1))
        deadline = clock["start_wall"] + clock["hard_minutes"] * 60
        CLOCK.parent.mkdir(parents=True, exist_ok=True)
        CLOCK.write_text(json.dumps(clock, indent=1) + "\n")
        guard = common.Guard("run_all.py")
        model = model_module.Model()
        plan = steps(0) + SEED_1 + EXTRAS
        finished = {(s["step"], s["seed"]) for s in clock["steps"] if s["complete"]}
        took = {s["step"]: s["minutes"] for s in clock["steps"] if s["seed"] == 0 and s["complete"]}
        for name, seed in plan:
            if (name, seed) in finished:
                continue
            if time.time() > deadline:
                break
            if (name, seed) in EXTRAS + FIT_FIRST and time.time() + took.get(name, 0) * 60 > deadline:
                print(f"[clock] {name} seed {seed}: not started, {took.get(name)} min would not fit", flush=True)
                break
            t0 = time.time()
            complete = run_step(model, name, seed, deadline)
            clock["steps"].append({"step": name, "seed": seed, "complete": complete,
                                   "minutes": round((time.time() - t0) / 60, 2),
                                   "clock_minutes_at_end": round((time.time() - clock["start_wall"]) / 60, 2)})
            CLOCK.write_text(json.dumps(clock, indent=1) + "\n")
            print(f"[clock] {name} seed {seed}: {'done' if complete else 'CUT'} at "
                  f"{clock['steps'][-1]['clock_minutes_at_end']} min", flush=True)
            if not complete:
                break
        report = guard.report()
        report.update(model=model.settings, model_calls=model.calls, model_seconds=round(model.seconds, 1))
        clock.setdefault("guards", []).append(report)
        clock["end_wall"] = round(time.time(), 1)
        clock["minutes_used"] = round((time.time() - clock["start_wall"]) / 60, 2)
        CLOCK.write_text(json.dumps(clock, indent=1) + "\n")
        print(f"[clock] {clock['minutes_used']} of {clock['hard_minutes']} minutes used")


if __name__ == "__main__":
    main()
