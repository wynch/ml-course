"""Experiment 1: one statement at a time, a model against the checker.

Arms, on the same 72 statements:

  floor      no model: a fixed list of one-line proofs, tried in order
  sample     N independent samples of one prompt; the first is the one-shot
             arm, and the statement counts as proved if Lean accepts any
  feedback   up to N tries in a row; each prompt after the first holds the
             last try and Lean's first error; stops at the first proof

A blueprint lemma may cite every earlier lemma of its game, as a player
could. Every attempt is appended to results/runs/<arm>[_s<seed>].jsonl at
once, and a run picks up from its log.

    uv run python src/prove.py floor
    uv run python src/prove.py pilot
"""

from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor

import common
import lean_check
import prompt
import statements

# Samples per statement, and tries per statement. The brief asked for 8; the pilot's timings
# put two seeds of the full plan over 100 minutes, so both arms were cut to 6 before the
# expectations were written (results/expectations.json, "budget").
N_TRIES = 6
WORKERS = 4                # Lean checks side by side
CHUNK = 6                  # statements per model batch in the feedback arm
PILOT_SEED = 99
PILOT_EVERY = 7            # the pilot takes statements 0, 7, 14, ...: ten of the 72

FLOOR = [                  # fixed before any model run; tried in this order
    "rfl",
    "decide",
    "simp",
    "omega",
    "grind",
    "simp_all",
    "intros; simp_all",
    # blueprint lemmas only: {facts} is the nine rewriting facts and every earlier lemma,
    # {v} the last variable the statement binds
    "simp [{facts}]",
    "grind [{facts}]",
    "induction {v} <;> simp_all [{facts}]",
    "induction {v} <;> grind [{facts}]",
]


def last_variable(statement: dict) -> str | None:
    groups = re.findall(r"\(([^:()]+):", statement["binders"])
    return groups[-1].split()[-1] if groups else None


def floor_tries(statement: dict) -> list[str]:
    out = []
    for template in FLOOR:
        if "{" in template:
            if not statements.is_n(statement):
                continue
            v = last_variable(statement)
            if "{v}" in template and v is None:
                continue
            facts = prompt.GIVEN_FACTS + [statements.by_id(i)["name"] for i in statements.earlier(statement)]
            template = template.replace("{v}", v or "").replace("{facts}", ", ".join(facts))
        out.append(template)
    return out


def check_reply(statement: dict, reply: str, library: list[str] | None = None) -> dict:
    """Extract the tactic block from a reply and check it. Adds "block": what was compiled."""
    block = prompt.extract(reply)
    if block is None:
        return {"status": "error", "message": "no tactic block in the reply", "axioms": None,
                "error_line": None, "seconds": 0.0, "peak_rss_mb": 0, "block": None}
    result = lean_check.check(statements.problem(statement, library), block)
    result["block"] = lean_check.clean(block)
    return result


def check_many(jobs: list[tuple]) -> list[dict]:
    """check_reply over (statement, reply, library) jobs, WORKERS at a time, in order."""
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(lambda job: check_reply(*job), jobs))


def attempt_row(base: dict, text: str, reply: dict | None, result: dict) -> dict:
    row = dict(base)
    row.update(prompt_id=prompt.prompt_id(text) if text else None,
               reply=reply["text"] if reply else None, block=result.get("block"),
               status=result["status"], message=result["message"], error_line=result["error_line"],
               axioms=result["axioms"], tokens=reply["tokens"] if reply else None,
               cut=reply["cut"] if reply else None,
               gen_seconds=reply["gen_seconds"] if reply else None,
               check_seconds=result["seconds"], wall=round(time.time(), 1))
    return row


def out_of_time(deadline: float | None) -> bool:
    return deadline is not None and time.time() > deadline


# ---- the arms -------------------------------------------------------------------------------

def run_floor() -> None:
    log = common.RUNS / "floor.jsonl"
    done = {(r["statement"], r["k"]) for r in common.read_jsonl(log)}
    jobs = [(s, k, text) for s in statements.everything() for k, text in enumerate(floor_tries(s))
            if (s["id"], k) not in done]

    def one(job):
        s, k, text = job
        return lean_check.check(statements.problem(s), text)

    with ThreadPoolExecutor(WORKERS) as pool:
        for (s, k, text), result in zip(jobs, pool.map(one, jobs)):
            result["block"] = text
            common.append_jsonl(log, attempt_row({"exp": "floor", "statement": s["id"], "k": k}, "", None, result))
    rows = common.read_jsonl(log)
    proved = {r["statement"] for r in rows if r["status"] == "proved"}
    print(f"floor: {len(proved)} of {len(statements.everything())} proved, {len(rows)} attempts")


def run_sample(model, seed: int, which: list[dict] | None = None, n: int = N_TRIES,
               name: str | None = None, deadline: float | None = None) -> bool:
    """n samples per statement. Returns True when every statement is done."""
    name = name or f"sample_s{seed}"
    log = common.RUNS / f"{name}.jsonl"
    done = {r["statement"] for r in common.read_jsonl(log)}
    which = statements.everything() if which is None else which
    pending = None                      # Lean checks one statement while the model writes the next

    def flush() -> None:
        if pending is None:
            return
        s, text, replies, future = pending
        results = future.result()
        for k, (reply, result) in enumerate(zip(replies, results)):
            common.append_jsonl(log, attempt_row({"exp": name.split("_")[0], "seed": seed,
                                                  "statement": s["id"], "k": k}, text, reply, result))
        print(f"{name} {s['id']} " + " ".join(r["status"][:4] for r in results), flush=True)

    with ThreadPoolExecutor(1) as background:
        for s in which:
            if s["id"] in done:
                continue
            if out_of_time(deadline):
                flush()
                return False
            text = prompt.prove(s)
            replies = model.generate([text] * n, seed=seed * 100_000 + 1000 + statements.everything().index(s))
            flush()
            pending = (s, text, replies, background.submit(check_many, [(s, r["text"], None) for r in replies]))
        flush()
    return True


def run_feedback(model, seed: int, n: int = N_TRIES, deadline: float | None = None,
                 which: list[dict] | None = None, name: str | None = None) -> bool:
    """Up to n tries per statement, each after the first shown the last try and Lean's answer."""
    name = name or f"feedback_s{seed}"
    log = common.RUNS / f"{name}.jsonl"
    rows = common.read_jsonl(log)
    history: dict[str, list[dict]] = {}
    for r in rows:
        history.setdefault(r["statement"], []).append(r)
    everything = statements.everything() if which is None else which
    pending = None

    def flush() -> None:
        if pending is None:
            return
        k, chunk, texts, replies, future = pending
        results = future.result()
        for s, text, reply, result in zip(chunk, texts, replies, results):
            row = attempt_row({"exp": "feedback", "seed": seed, "statement": s["id"], "k": k},
                              text, reply, result)
            common.append_jsonl(log, row)
            history.setdefault(s["id"], []).append(row)
        print(f"{name} try {k} " + " ".join(f"{s['id']}:{r['status'][:4]}" for s, r in zip(chunk, results)),
              flush=True)

    with ThreadPoolExecutor(1) as background:
        for k in range(n):
            flush()                         # a try needs every answer to the try before it
            pending = None
            todo = [s for s in everything
                    if len(history.get(s["id"], [])) == k
                    and not any(r["status"] == "proved" for r in history.get(s["id"], []))]
            for start in range(0, len(todo), CHUNK):
                if out_of_time(deadline):
                    flush()
                    return False
                chunk = todo[start:start + CHUNK]
                texts = []
                for s in chunk:
                    if k == 0:
                        texts.append(prompt.prove(s))
                    else:
                        last = history[s["id"]][-1]
                        texts.append(prompt.retry(s, last["block"], prompt.feedback_text(last)))
                replies = model.generate(texts, seed=seed * 100_000 + 50_000 + k * 1000 + start)
                flush()
                pending = (k, chunk, texts, replies,
                           background.submit(check_many, [(s, r["text"], None) for s, r in zip(chunk, replies)]))
        flush()
    return True


def pilot_statements() -> list[dict]:
    return statements.everything()[::PILOT_EVERY][:10]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["floor", "pilot", "probe"])
    args = ap.parse_args()
    guard = common.Guard(f"prove.py {args.arm}")
    if args.arm == "floor":
        run_floor()
        guard.report()
        return
    import model as model_module

    if args.arm == "probe":
        # After the pilot: time batches of eight on two pilot statements, to plan the budget.
        with common.gpu_lock("module 36 timing probe: two pilot statements, eight samples each"):
            model = model_module.Model()
            two = [statements.by_id("P08"), statements.by_id("N14")]
            t0 = time.perf_counter()
            run_sample(model, PILOT_SEED, which=two, n=N_TRIES, name="probe")
            rows = common.read_jsonl(common.RUNS / "probe.jsonl")
            pilot = common.read_results("pilot")
            pilot["probe"] = {
                "what": "eight samples each of P08 and N14, after the prompt gained its Lean 3 line and the cap fell to 256 tokens",
                "seconds_for_two_batches_and_checks": round(time.perf_counter() - t0, 1),
                "gen_seconds_per_call": round(sum(r["gen_seconds"] for r in rows) / len(rows), 3),
                "check_seconds_per_call": round(sum(r["check_seconds"] for r in rows) / len(rows), 3),
                "mean_tokens": round(sum(r["tokens"] for r in rows) / len(rows), 1),
                "cut_at_cap": sum(bool(r["cut"]) for r in rows), "samples": len(rows),
                "proved": sum(r["status"] == "proved" for r in rows), "guard": guard.report()}
            common.write_results("pilot", pilot)
        return
    with common.gpu_lock("module 36 pilot: ten statements, one shot"):
        t_load = time.perf_counter()
        model = model_module.Model()
        t_first = time.time()
        print(f"model loaded in {time.perf_counter() - t_load:.1f} s; first model call at {time.strftime('%H:%M:%S')}")
        run_sample(model, PILOT_SEED, which=pilot_statements(), n=1, name="pilot")
        rows = common.read_jsonl(common.RUNS / "pilot.jsonl")
        report = guard.report()
        report.update(first_model_call_wall=round(t_first, 1), reading_wall=round(time.time(), 1),
                      seconds_first_call_to_reading=round(time.time() - t_first, 1),
                      proved=sum(r["status"] == "proved" for r in rows), statements=len(rows),
                      gen_seconds_per_call=round(sum(r["gen_seconds"] for r in rows) / len(rows), 3),
                      check_seconds_per_call=round(sum(r["check_seconds"] for r in rows) / len(rows), 3),
                      mean_tokens=round(sum(r["tokens"] for r in rows) / len(rows), 1),
                      model=model.settings)
        common.write_results("pilot", report)
        for r in rows:
            print(r["statement"], r["status"], r["tokens"], "tokens", (r["message"] or "")[:80].replace("\n", " "))


if __name__ == "__main__":
    main()
