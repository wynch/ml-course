"""Experiment 2: several agents fill in a blueprint; Lean, or a judge, decides what enters.

The blueprint is the 29 lemmas of set N and the graph of which lemma our
reference proof of each cites. A lemma is *ready* when every lemma it
depends on is in the library. Each round:

1. the claim board gives each of the k agents one ready lemma: fewest
   attempts so far first, distinct lemmas while there are enough, and the
   surplus agents double up (they race);
2. every agent gets the same library snapshot, the statements proved so
   far, and writes one proof: one model sample, no error feedback;
3. Lean checks each proof against that library; accepted lemmas join the
   library after the round.

A run ends when every lemma is in the library or after BUDGET agent-steps.

Arms: ``swarm-k`` as above; ``judge-k``, where the model itself answers YES
or NO to "is this proof correct?" and a YES puts the lemma in the library,
with Lean never asked (it audits afterwards); ``noclaim-k``, where each
agent picks a ready lemma at random, blind to the others.

Each round is appended to results/runs/<arm>_s<seed>.jsonl at once.
"""

from __future__ import annotations

import json
import time

import numpy as np

import common
import lean_check
import prompt
import prove
import statements

BUDGET_FACTOR = 4          # agent-steps per run = BUDGET_FACTOR x the number of lemmas


def lemmas() -> list[dict]:
    return statements.set_n()


def budget() -> int:
    return BUDGET_FACTOR * len(lemmas())


def ready_front(library: set[str]) -> list[str]:
    """Ids of the lemmas not in the library whose dependencies all are, in blueprint order."""
    by_name = {l["name"]: l["id"] for l in lemmas()}
    return [l["id"] for l in lemmas()
            if l["id"] not in library and all(by_name[d] in library for d in l["deps"])]


def claim(ready: list[str], attempts: dict[str, int], k: int) -> list[str]:
    """The claim board: one ready lemma per agent, fewest attempts first, wrapping when k > ready."""
    order = sorted(ready, key=lambda sid: (attempts.get(sid, 0), sid))
    return [order[j % len(order)] for j in range(k)]


def run_name(arm: str, seed: int) -> str:
    return f"{arm}_s{seed}"


def load(arm: str, seed: int) -> list[dict]:
    return common.read_jsonl(common.RUNS / f"{run_name(arm, seed)}.jsonl")


def library_order(ids) -> list[str]:
    order = [l["id"] for l in lemmas()]
    return sorted(ids, key=order.index)


def run_swarm(model, arm: str, seed: int, deadline: float | None = None) -> bool:
    """One run of ``swarm-k``, ``judge-k`` or ``noclaim-k``. Returns True when it is complete."""
    kind, k = arm.split("-")
    k = int(k)
    log = common.RUNS / f"{run_name(arm, seed)}.jsonl"
    rows = common.read_jsonl(log)
    library: set[str] = {r["lemma"] for r in rows if r["accepted"]}
    attempts: dict[str, int] = {}
    for r in rows:
        attempts[r["lemma"]] = attempts.get(r["lemma"], 0) + 1
    used = len(rows)
    round_no = max((r["round"] for r in rows), default=-1) + 1
    total = budget()
    while used < total and len(library) < len(lemmas()):
        if prove.out_of_time(deadline):
            return False
        ready = ready_front(library)
        agents = min(k, total - used)
        if kind == "noclaim":
            rng = np.random.default_rng([seed, round_no, 36])
            picks = [ready[int(rng.integers(len(ready)))] for _ in range(agents)]
        else:
            picks = claim(ready, attempts, agents)
        snapshot = library_order(library)
        texts = [prompt.prove(statements.by_id(sid), snapshot) for sid in picks]
        replies = model.generate(texts, seed=seed * 100_000 + 70_000 + k * 1000 + round_no
                                 + (500 if kind == "judge" else 0) + (250 if kind == "noclaim" else 0))
        base = {"exp": "swarm", "arm": arm, "k": k, "seed": seed, "round": round_no,
                "library": snapshot, "ready": len(ready)}
        out = []
        taken: set[str] = set()
        if kind == "judge":
            blocks = [prompt.extract(r["text"]) for r in replies]
            asked = [i for i, b in enumerate(blocks) if b is not None]
            judge_texts = [prompt.judge(statements.by_id(picks[i]), blocks[i], snapshot) for i in asked]
            verdicts = model.generate(judge_texts, seed=seed * 100_000 + 90_000 + round_no,
                                      sampling=prompt.JUDGE_SAMPLING) if asked else []
            said = {i: v for i, v in zip(asked, verdicts)}
            for agent, (sid, text, reply, block) in enumerate(zip(picks, texts, replies, blocks)):
                verdict = prompt.parse_judge(said[agent]["text"]) if agent in said else "NO"
                accepted = verdict == "YES" and sid not in taken
                taken |= {sid} if accepted else set()
                out.append({**base, "agent": agent, "lemma": sid, "prompt_id": prompt.prompt_id(text),
                            "reply": reply["text"], "block": block, "tokens": reply["tokens"],
                            "cut": reply["cut"], "gen_seconds": reply["gen_seconds"],
                            "judge": verdict, "judge_reply": said[agent]["text"] if agent in said else None,
                            "judge_seconds": said[agent]["gen_seconds"] if agent in said else 0.0,
                            "status": None, "message": None, "accepted": accepted,
                            "lean_in_loop": False, "wall": round(time.time(), 1)})
        else:
            results = prove.check_many([(statements.by_id(sid), r["text"], snapshot)
                                        for sid, r in zip(picks, replies)])
            for agent, (sid, text, reply, result) in enumerate(zip(picks, texts, replies, results)):
                accepted = result["status"] == "proved" and sid not in taken
                taken |= {sid} if accepted else set()
                row = prove.attempt_row({**base, "agent": agent, "lemma": sid}, text, reply, result)
                row.update(accepted=accepted, lean_in_loop=True)
                out.append(row)
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a") as f:                      # a whole round at once
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
        for sid in picks:
            attempts[sid] = attempts.get(sid, 0) + 1
        library |= taken
        used += agents
        print(f"{run_name(arm, seed)} round {round_no:3d} ready {len(ready):2d} "
              + " ".join(f"{statements.by_id(s)['name']}:{'+' if r['accepted'] else '.'}" for s, r in zip(picks, out))
              + f"  | {len(library)}/{len(lemmas())} after {used} steps", flush=True)
        round_no += 1
    return True


def audit(arm: str, seed: int) -> bool:
    """Lean's verdict on every attempt of a judge run, each against the library its agent saw.

    A library lemma enters the file as a proved fact, so this asks one
    thing of each proof: does it hold if everything it was told is true?
    Written to <run>.audit.jsonl; the run itself never read it.
    """
    rows = load(arm, seed)
    path = common.RUNS / f"{run_name(arm, seed)}.audit.jsonl"
    done = {(r["round"], r["agent"]) for r in common.read_jsonl(path)}
    todo = [r for r in rows if (r["round"], r["agent"]) not in done]
    results = prove.check_many([(statements.by_id(r["lemma"]), r["reply"], r["library"]) for r in todo])
    for r, result in zip(todo, results):
        common.append_jsonl(path, {"arm": arm, "seed": seed, "round": r["round"], "agent": r["agent"],
                                   "lemma": r["lemma"], "judge": r["judge"], "accepted": r["accepted"],
                                   "lean_status": result["status"], "lean_message": result["message"],
                                   "check_seconds": result["seconds"]})
    return True


def judge_log(model, arm: str, seed: int, deadline: float | None = None) -> bool:
    """Ask the judge about every attempt of a Lean-checked run, where Lean's verdict is known.

    No new proof is sampled. Written to judgelog_<run>.jsonl.
    """
    rows = load(arm, seed)
    path = common.RUNS / f"judgelog_{run_name(arm, seed)}.jsonl"
    done = {(r["round"], r["agent"]) for r in common.read_jsonl(path)}
    todo = [r for r in rows if (r["round"], r["agent"]) not in done]
    for start in range(0, len(todo), prove.CHUNK):
        if prove.out_of_time(deadline):
            return False
        chunk = todo[start:start + prove.CHUNK]
        blocks = [prompt.extract(r["reply"]) for r in chunk]
        asked = [i for i, b in enumerate(blocks) if b is not None]
        texts = [prompt.judge(statements.by_id(chunk[i]["lemma"]), blocks[i], chunk[i]["library"]) for i in asked]
        verdicts = model.generate(texts, seed=seed * 100_000 + 95_000 + start,
                                  sampling=prompt.JUDGE_SAMPLING) if asked else []
        said = {i: v for i, v in zip(asked, verdicts)}
        for i, r in enumerate(chunk):
            common.append_jsonl(path, {
                "arm": arm, "seed": seed, "round": r["round"], "agent": r["agent"], "lemma": r["lemma"],
                "lean_status": r["status"],
                "judge": prompt.parse_judge(said[i]["text"]) if i in said else "NO",
                "judge_reply": said[i]["text"] if i in said else None,
                "judge_seconds": said[i]["gen_seconds"] if i in said else 0.0})
    return True
